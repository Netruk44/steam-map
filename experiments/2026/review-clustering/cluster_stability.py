#!/usr/bin/env python3
"""Measure proposal agreement across restarts, independent fits and review subsets."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import uuid

import numpy as np
from scipy.spatial.distance import pdist, squareform

import clustering
import pool
from run import positive_int, sha256_file, utc_now, write_json, write_manifest


def adjusted_rand(left, right):
    left, right = np.asarray(left), np.asarray(right)
    if left.ndim != 1 or right.shape != left.shape or not len(left):
        raise ValueError("ARI requires matching nonempty label arrays")
    if len(left) < 2:
        return 1.
    _, a = np.unique(left, return_inverse=True)
    _, b = np.unique(right, return_inverse=True)
    width = int(b.max()) + 1
    cells = np.bincount(a*width+b, minlength=(int(a.max())+1)*width).reshape(-1, width)
    choose2 = lambda values: float(np.sum(values*(values-1)/2))
    row, col, both = choose2(cells.sum(axis=1)), choose2(cells.sum(axis=0)), choose2(cells)
    expected = row*col/(len(left)*(len(left)-1)/2)
    denominator = .5*(row+col)-expected
    return float((both-expected)/denominator) if abs(denominator)>1e-14 else 1.


def recovery(reference, predicted, shared_indices):
    """Independent best Jaccard match per original cluster on shared review IDs."""
    shared = reference[shared_indices]
    result = []
    for label in range(int(reference.max())+1):
        original_count = int(np.count_nonzero(reference == label))
        original = shared == label
        if not original.any():
            result.append({"cluster": label, "original_count": original_count, "shared_count": 0,
                           "represented": False, "best_jaccard": None, "recall": None, "matched_cluster": None})
            continue
        options = []
        for other in np.unique(predicted):
            candidate = predicted == other
            intersection = int(np.count_nonzero(original & candidate))
            union = int(np.count_nonzero(original | candidate))
            options.append((intersection/union, intersection/int(original.sum()), int(other)))
        jaccard, recall, matched = max(options, key=lambda item: item[0])
        result.append({"cluster": label, "original_count": original_count, "shared_count": int(original.sum()),
                       "represented": True, "best_jaccard": jaccard, "recall": recall, "matched_cluster": matched})
    return result


def seed_for(seed, appid, k, kind, repeat):
    return int.from_bytes(hashlib.sha256(json.dumps([seed, appid, k, kind, repeat]).encode()).digest()[:4], "big")


def summarize(values):
    values = [value for value in values if value is not None]
    return {"count": len(values), "min": float(min(values)), "median": float(np.median(values)), "mean": float(np.mean(values))} if values else None


def build_stability(args):
    root = args.input.expanduser().resolve(strict=True)
    source = json.loads((root/"manifest.json").read_text())
    if source.get("status") != "complete" or source["configuration"].get("backend") != "spherical-kmeans":
        raise ValueError("Expected a complete spherical-kmeans run")
    frozen = json.loads((root/"cohort.json").read_text())
    if sha256_file(root/"cohort.json") != source["cohort"]["file_sha256"]:
        raise ValueError("Frozen cohort checksum mismatch")
    if [game['appid'] for game in source['games']] != [game['appid'] for game in frozen['games']]:
        raise ValueError("Stability source and frozen game membership differ")
    extraction = (args.extraction or Path(source["input"]["run_directory"])).expanduser().resolve(strict=True)
    original, original_cohort = pool.load_inputs(extraction)
    original_records = {game["appid"]: game for game in original["games"]}
    original_refs = {game["appid"]: game for game in original_cohort["games"]}
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:8]
    output = args.output.expanduser().resolve() if args.output else root/"stability"/run_id
    output.mkdir(parents=True, exist_ok=False); (output/"assignments").mkdir()
    manifest = {"format_version": 1, "kind": "cluster_stability", "status": "running", "started_at": utc_now(),
                "input": {"directory": str(root), "manifest_sha256": sha256_file(root/"manifest.json"),
                          "extraction": str(extraction), "cohort_sha256": sha256_file(root/"cohort.json")},
                "configuration": {"refits": args.refits, "subsamples": args.subsamples, "fraction": args.fraction,
                                  "restarts": args.restarts, "seed": args.seed, "max_iterations": args.max_iterations,
                                  "reference": "Saved proposed partition, not retained/fallback labels",
                                  "precision": "Reconstruct original float64 review means from frozen float32 chunks",
                                  "cluster_matching": "Independent best Jaccard match on shared review IDs; absent groups flagged, not scored zero"},
                "implementation_sha256": {name: sha256_file(Path(__file__).parent/name) for name in ("cluster_stability.py", "clustering.py")},
                "games": []}
    write_manifest(output, manifest)
    try:
        for record, reference in zip(source["games"], frozen["games"]):
            appid = record["appid"]
            if reference != original_refs[appid]:
                raise ValueError(f"App {appid}: frozen source membership differs")
            chunks, offsets = pool.load_cache(extraction, original_records[appid], reference)
            reviews = clustering.review_vectors(chunks, offsets)
            gram = 1-np.clip(squareform(pdist(reviews, metric="cosine")), 0, 2)
            for key, cut in record["cuts"].items():
                k = int(key)
                if not cut.get("proposal_available", True):
                    manifest["games"].append({"appid": appid, "k": k, "status": "no_reference_proposal"})
                    continue
                path = pool.input_path(root, cut["file"])
                if sha256_file(path) != cut["file_sha256"]: raise ValueError("Cluster cache checksum mismatch")
                with np.load(path, allow_pickle=False) as cache:
                    labels, restart_labels, restart_seeds = cache["proposed_labels"], cache["restart_labels"], cache["restart_seeds"]
                replay, replay_info, _ = clustering.spherical_kmeans(reviews, k, source["configuration"]["seeds"], source["configuration"]["max_iterations"], gram)
                if replay is None or adjusted_rand(labels, replay) < 1-1e-12:
                    raise ValueError(f"App {appid}, k={k}: exact reference replay did not recover the saved partition")
                trials = []
                def save_trial(kind, repeat, indices, predicted, optimization, seed):
                    item = {"kind": kind, "repeat": repeat, "seed": int(seed), "shared_review_count": len(indices),
                            "converged_starts": optimization.get("converged_starts"), "optimization": optimization}
                    if predicted is None:
                        item["status"] = "no_converged_restart"
                    else:
                        filename = f"assignments/{appid}-k{k}-{kind}-{repeat}.npz"
                        np.savez(output/filename, review_ids=np.asarray(reference["review_ids"], dtype=np.int64)[indices], labels=predicted, reference_labels=labels[indices])
                        item.update({"status": "complete", "ari": adjusted_rand(labels[indices], predicted),
                                     "clusters": recovery(labels, predicted, indices), "file": filename,
                                     "file_sha256": sha256_file(output/filename)})
                    trials.append(item)
                full_indices = np.arange(len(labels))
                for index, (predicted, seed) in enumerate(zip(restart_labels, restart_seeds)):
                    save_trial("initial_restart", index, full_indices, predicted, {}, int(seed))
                for kind, number in (("refit", args.refits), ("subsample", args.subsamples)):
                    for repeat in range(number):
                        seed = seed_for(args.seed, appid, k, kind, repeat)
                        size = max(k, int(np.floor(args.fraction*len(reviews))))
                        indices = np.sort(np.random.default_rng(seed).choice(len(reviews), size=size, replace=False)) if kind=="subsample" else full_indices
                        start = seed_for(args.seed, appid, k, kind+"-fit", repeat)
                        predicted, info, _ = clustering.spherical_kmeans(reviews[indices], k, range(start,start+args.restarts), args.max_iterations, gram[np.ix_(indices,indices)])
                        save_trial(kind, repeat, indices, predicted, info, seed)
                summary = {}
                for kind in ("initial_restart", "refit", "subsample"):
                    matching = [trial for trial in trials if trial["kind"]==kind]
                    valid = [trial for trial in matching if trial["status"]=="complete"]
                    summary[kind] = {"completed": len(valid), "failed": len(matching)-len(valid),
                                     "ari": summarize([trial["ari"] for trial in valid]),
                                     "clusters": [{"cluster": label, "count": int(np.count_nonzero(labels==label)),
                                        "jaccard": summarize([trial["clusters"][label]["best_jaccard"] for trial in valid]),
                                        "absent": sum(not trial["clusters"][label]["represented"] for trial in valid)} for label in range(int(labels.max())+1)]}
                manifest["games"].append({"appid": appid, "k": k, "status": "complete", "reference_counts": np.bincount(labels).tolist(),
                                           "reference_replay_ari": 1., "reference_selected_seed": replay_info["selected_seed"],
                                           "summary": summary, "trials": trials})
            write_manifest(output, manifest)
            print(f"Measured repeat-fit/subsample recovery for app {appid}", flush=True)
        write_json(output/"stability.json", {"configuration": manifest["configuration"], "games": manifest["games"]})
        manifest["files"] = {"stability.json": sha256_file(output/"stability.json")}
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest["status"]="failed"; manifest["error"]=f"{type(exc).__name__}: {exc}"; raise
    finally:
        manifest["finished_at"]=utc_now(); write_manifest(output,manifest)
    return output


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--extraction",type=Path)
    parser.add_argument("--refits",type=positive_int,default=3)
    parser.add_argument("--subsamples",type=positive_int,default=5)
    parser.add_argument("--fraction",type=float,default=.8)
    parser.add_argument("--restarts",type=positive_int,default=10)
    parser.add_argument("--max-iterations",type=positive_int,default=200)
    parser.add_argument("--seed",type=int,default=1000)
    args=parser.parse_args(argv)
    if not 0<args.fraction<1 or args.seed<0: parser.error("Use 0 < fraction < 1 and a nonnegative seed")
    try: output=build_stability(args)
    except (OSError,ValueError,KeyError) as exc:
        print(f"Stability analysis failed: {exc}",file=sys.stderr);return 1
    print(f"Stability saved to {output}");return 0


if __name__=="__main__":sys.exit(main())
