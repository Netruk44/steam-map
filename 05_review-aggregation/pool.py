#!/usr/bin/env python3
"""Cache chunk-mean and equal-review-mean vectors from a completed extraction."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil
import sys
import uuid
import zipfile

import numpy as np

import cohort
import pooling
from run import ROOT, sha256_file, utc_now, write_manifest


METHODS = {
    "chunk_mean": "normalize(mean(all review chunks)); equal weight per chunk",
    "equal_review_mean": "normalize(mean(normalize(mean(chunks per review)))); equal weight per review",
}


def input_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError(f"Input path must stay inside the extraction directory: {relative}")
    return path


def load_inputs(root: Path) -> tuple:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1 or manifest.get("status") != "complete":
        raise ValueError("Pooling requires a complete version-1 extraction manifest")
    if manifest.get('kind') == 'review_page_analysis':
        raise ValueError('Grouped pages are not independent reviews; use the page-aware analysis outputs')
    if sha256_file(root / "cohort.json") != manifest["cohort"]["file_sha256"]:
        raise ValueError("Frozen cohort checksum differs from extraction manifest")
    frozen = cohort.read_frozen(root / "cohort.json", manifest["configuration"]["include_descriptions"])
    records = manifest["games"]
    appids = [game["appid"] for game in frozen["games"]]
    if ([record["appid"] for record in records] != appids
            or manifest["configuration"]["selected_appids"] != appids
            or manifest["configuration"]["selection"] != frozen["selection"]):
        raise ValueError("Extraction manifest and frozen cohort membership differ")
    for record, game in zip(records, frozen["games"]):
        if (record["review_count"] != len(game["review_ids"])
                or record["input_embeddings_sha256"] != game["input_embeddings_sha256"]
                or record["dimensions"] != manifest["dimensions"]):
            raise ValueError(f"App {record['appid']}: extraction metadata differs from frozen inputs")
    return manifest, frozen


def load_cache(root: Path, record: dict, frozen: dict) -> tuple:
    path = input_path(root, record["file"])
    if sha256_file(path) != record["file_sha256"]:
        raise ValueError("Embedding cache checksum differs from extraction manifest")
    with np.load(path, allow_pickle=False) as cache:
        appid, review_ids = cache["appid"], cache["review_ids"]
        chunks, offsets = cache["review_chunks"], cache["review_chunk_offsets"]
    if appid.shape != () or appid.dtype != np.int64 or int(appid) != record["appid"]:
        raise ValueError("Cached app ID differs from extraction manifest")
    if (review_ids.ndim != 1 or review_ids.dtype != np.int64
            or review_ids.tolist() != frozen["review_ids"]):
        raise ValueError("Cached review IDs differ from frozen cohort")
    pooling.validate_chunks(chunks, offsets)
    if (chunks.shape != (record["review_chunk_count"], record["dimensions"])
            or len(offsets) != len(review_ids) + 1):
        raise ValueError("Cached shape or review boundaries differ from extraction manifest")
    return chunks, offsets


def build_baselines(input_directory: Path, output_directory: Path = None) -> Path:
    root = input_directory.expanduser().resolve(strict=True)
    source, frozen = load_inputs(root)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    output = output_directory.expanduser().resolve() if output_directory else root / "baselines" / run_id
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "format_version": 1, "kind": "pooling_baselines", "status": "running", "started_at": utc_now(),
        "input": {"run_directory": str(root), "manifest_sha256": sha256_file(root / "manifest.json"),
                  "cohort_sha256": sha256_file(root / "cohort.json")},
        "configuration": {"accumulation_dtype": "float64", "output_dtype": "float32",
                          "input_precision": "Previously extracted float32 chunks",
                          "ordering": "Frozen cohort appid order; identical across methods",
                          "zero_mean_policy": "Fail entire run; never drop a game or substitute a vector",
                          "seed": None},
        "embedding_provenance": source.get("embedding_provenance"),
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "implementation_sha256": {name: sha256_file(ROOT / name)
                                               for name in ("pool.py", "pooling.py", "cohort.py", "run.py")}},
        "methods": {name: {"formula": formula} for name, formula in METHODS.items()},
        "games": [],
    }
    write_manifest(output, manifest)
    try:
        rows = len(source["games"])
        vectors = {name: np.empty((rows, source["dimensions"]), dtype=np.float32) for name in METHODS}
        memberships = cohort.group_memberships(frozen["selection"])
        for index, (record, game) in enumerate(zip(source["games"], frozen["games"])):
            appid = record["appid"]
            try:
                chunks, offsets = load_cache(root, record, game)
                vectors["chunk_mean"][index] = pooling.chunk_mean(chunks)
                vectors["equal_review_mean"][index] = pooling.equal_review_mean(chunks, offsets)
            except (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile) as exc:
                raise ValueError(f"App {appid}: {exc}") from exc
            left = vectors["chunk_mean"][index].astype(np.float64)
            right = vectors["equal_review_mean"][index].astype(np.float64)
            manifest["games"].append({
                "appid": appid, "groups": memberships[appid],
                "review_count": record["review_count"], "review_chunk_count": record["review_chunk_count"],
                "multi_chunk_review_count": int(np.count_nonzero(np.diff(offsets) > 1)),
                "input_cache": record["file"], "input_cache_sha256": record["file_sha256"],
                "input_embeddings_sha256": record["input_embeddings_sha256"],
                "baseline_cosine": float(np.clip(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)), -1, 1)),
            })
            del chunks, offsets
            if (index + 1) % 100 == 0 or index + 1 == rows:
                write_manifest(output, manifest)
                print(f"Pooled {index + 1}/{rows} games", flush=True)

        # Copy the frozen review references so the baseline artifacts remain self-contained.
        shutil.copyfile(root / "cohort.json", output / "cohort.json")
        appids = np.asarray([game["appid"] for game in manifest["games"]], dtype=np.int64)
        counts = np.asarray([game["review_count"] for game in manifest["games"]], dtype=np.int64)
        chunk_counts = np.asarray([game["review_chunk_count"] for game in manifest["games"]], dtype=np.int64)
        for name, matrix in vectors.items():
            filename = f"{name}.npz"
            np.savez(output / filename, appids=appids, vectors=matrix,
                     review_counts=counts, review_chunk_counts=chunk_counts)
            manifest["methods"][name].update({"file": filename, "file_sha256": sha256_file(output / filename)})
        manifest["cohort"] = {"file": "cohort.json", "file_sha256": sha256_file(output / "cohort.json")}
        similarities = [game["baseline_cosine"] for game in manifest["games"]]
        manifest["summary"] = {
            "game_count": rows, "dimensions": source["dimensions"], "review_count": int(counts.sum()),
            "review_chunk_count": int(chunk_counts.sum()),
            "games_with_multi_chunk_reviews": sum(game["multi_chunk_review_count"] > 0 for game in manifest["games"]),
            "baseline_cosine_min": min(similarities), "baseline_cosine_median": float(np.median(similarities)),
        }
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        manifest["finished_at"] = utc_now()
        write_manifest(output, manifest)
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Completed extraction run directory")
    parser.add_argument("--output", type=Path, help="New directory (default: <input>/baselines/<UTC timestamp>-<id>)")
    args = parser.parse_args(argv)
    try:
        output = build_baselines(args.input, args.output)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Pooling failed: {exc}", file=sys.stderr)
        return 1
    print(f"Baselines saved to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
