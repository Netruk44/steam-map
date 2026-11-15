#!/usr/bin/env python3
"""Measure mixture-weighting changes over every query in a frozen candidate cohort."""

import argparse
import csv
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import platform
import uuid

import numpy as np

import cohort
import neighbors
import report
from run import ROOT, sha256_file, utc_now, write_json, write_manifest


def top_neighbors(appids, vectors, k=20):
    """Exact cosine, self excluded, app-ID tie breaks; retain only top k rows."""
    values = neighbors.unit_vectors(vectors)
    if (appids.dtype != np.int64 or appids.shape != (len(values),)
            or np.any(appids <= 0) or np.any(np.diff(appids) <= 0)):
        raise ValueError("Expected sorted unique positive int64 app IDs")
    size = min(k, len(appids) - 1)
    result = np.empty((len(appids), size), dtype=np.int64)
    for index, query in enumerate(values):
        scores = neighbors.cosine_scores(values, query)
        order = np.lexsort((appids, -scores))
        result[index] = appids[order[order != index][:size]]
    return result


def summarize(rows):
    """Empty scopes have no fabricated overlap or change rate."""
    result = {"game_count": len(rows), "changed_vector_count": sum(row["vector_changed"] for row in rows),
              "mean_cosine_to_reference": float(np.mean([row["cosine_to_reference"] for row in rows])) if rows else None}
    for k in (10, 20):
        changes = [row["neighborhoods"][str(k)] for row in rows]
        added = [len(change["added"]) for change in changes]
        result[str(k)] = {
            "membership_changed": sum(count > 0 for count in added),
            "membership_or_rank_changed": sum(change["ordered_list_changed"] for change in changes),
            "at_least_two_added": sum(count >= 2 for count in added),
            "max_added": max(added) if added else None,
            "mean_added": float(np.mean(added)) if added else None,
            "mean_overlap": float(np.mean([change["overlap_fraction"] for change in changes])) if changes else None,
        }
    return result


def compare_method(appids, reference, current, reference_top, current_top, cuts, memberships):
    reference, current = neighbors.unit_vectors(reference), neighbors.unit_vectors(current)
    if reference.shape != current.shape:
        raise ValueError("Mixture impact requires the reference embedding dimensions")
    result = []
    for index, appid in enumerate(appids.tolist()):
        cut = cuts[appid]
        delta = float(np.max(np.abs(current[index] - reference[index])))
        if cut["cluster_count"] == 1 and delta > 1e-7:
            raise ValueError(f"App {appid}: fallback vector differs from ordinary mean")
        row = {"appid": appid, "groups": memberships[appid], "retained_cluster_count": cut["cluster_count"],
               "fallback_reason": cut["fallback_reason"], "max_abs_vector_delta": delta,
               "vector_changed": delta > 1e-7,
               "cosine_to_reference": float(np.clip(np.sum(reference[index] * current[index]), -1, 1)),
               "neighborhoods": {}}
        for k in (10, 20):
            before, after = reference_top[index, :k].tolist(), current_top[index, :k].tolist()
            left, right = set(before), set(after)
            row["neighborhoods"][str(k)] = {
                "effective_k": len(before), "overlap_fraction": len(left & right) / len(before) if before else 1.,
                "added": [other for other in after if other not in left],
                "removed": [other for other in before if other not in right],
                "ordered_list_changed": before != after,
            }
        result.append(row)
    return result


def scope_summaries(rows, group_names):
    scopes = {"all": rows,
              "retained_subdivisions": [row for row in rows if row["retained_cluster_count"] > 1],
              "mean_fallback": [row for row in rows if row["retained_cluster_count"] == 1]}
    for group in group_names:
        members = [row for row in rows if group in row["groups"]]
        scopes[f"group:{group}"] = members
        scopes[f"group:{group}:retained_subdivisions"] = [row for row in members if row["retained_cluster_count"] > 1]
        scopes[f"group:{group}:mean_fallback"] = [row for row in members if row["retained_cluster_count"] == 1]
    return {name: summarize(members) for name, members in scopes.items()}


def render_html(payload, neighbor_link=None):
    escape = html.escape
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
             '<title>Spherical mixture weighting · cohort impact</title><style>body{font:15px/1.5 system-ui,sans-serif;max-width:1300px;margin:35px auto;padding:0 20px;color:#173638;background:#f6f8f7}table{border-collapse:collapse;width:100%;background:white}td,th{padding:9px 12px;border-bottom:1px solid #dce4e1;text-align:right}td:first-child,th:first-child{text-align:left}th{font-size:12px}a{color:#076d69}.scroll{overflow:auto}h1{font-size:28px}h2{margin-top:30px}code{font-size:12px}</style>',
             '<h1>Spherical mixture weighting</h1>',
             f'<p>Exact cosine neighborhoods for all {payload["candidate_count"]:,} frozen games, compared with <code>{escape(payload["reference"])}</code>. '
             'Alpha 1 is the arithmetic control, 0.75 the primary experiment, and 0.5 the sensitivity check. '
             'All candidate vectors change together. These measurements describe movement; usefulness requires reviewing the neighbors.</p>']
    if neighbor_link:
        parts.append(f'<p><a href="{escape(neighbor_link, quote=True)}">Open the anchor neighborhood and review-evidence report</a></p>')
    parts.append('<p>“Retained subdivisions” counts queries with more than one retained cluster, including alpha 1 controls. '
                 'Retention uses the saved review-count, minimum-cluster-size and silhouette gates. '
                 'They do not establish semantic quality. Fallback query vectors keep the ordinary mean; their neighbors can still move when other candidate vectors change. '
                 'Sparse/anchor groups can overlap other groups.</p>')
    for k in (10, 20):
        parts.append(f'<h2>Top {k} neighborhoods</h2><div class="scroll"><table><thead><tr><th>Method / query scope</th><th>Queries</th><th>Changed membership</th><th>2+ additions</th><th>Most additions</th><th>Mean additions</th><th>Mean overlap</th></tr></thead><tbody>')
        for name, method in payload["methods"].items():
            for scope in ("all", "retained_subdivisions", "mean_fallback", "group:anchors"):
                if scope not in method["scopes"]:
                    continue
                summary = method["scopes"][scope]
                change = summary[str(k)]
                def number(value, percent=False):
                    return '—' if value is None else f'{value:.1%}' if percent else f'{value:.3f}'
                parts.append(f'<tr><td><code>{escape(name)}</code><br>{escape(scope.replace("_", " "))}</td>'
                             f'<td>{summary["game_count"]}</td><td>{change["membership_changed"]}</td><td>{change["at_least_two_added"]}</td>'
                             f'<td>{change["max_added"] if change["max_added"] is not None else "—"}</td>'
                             f'<td>{number(change["mean_added"])}</td><td>{number(change["mean_overlap"], True)}</td></tr>')
        parts.append('</tbody></table></div>')
    parts.append('<p><a href="metrics.json">Full metrics and per-game changes (JSON)</a> · <a href="game-impact.csv">Per-game CSV</a> · <a href="manifest.json">Run manifest</a></p></html>')
    return ''.join(parts)


def build_impact(args):
    if args.reference != 'equal_review_mean':
        raise ValueError('Mixture arithmetic and fallback checks require equal_review_mean')
    methods, frozen, inputs = report.load_methods(args.input)
    if args.reference not in methods:
        raise ValueError(f"Unknown reference: {args.reference}")
    mixtures = {name: method for name, method in methods.items() if method.get("cluster_evidence")}
    if not mixtures:
        raise ValueError("At least one local mixture method is required")
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    output = args.output.expanduser().resolve() if args.output else Path(inputs[-1]["directory"]) / "impact" / run_id
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"format_version": 1, "kind": "mixture_cohort_impact", "status": "running", "started_at": utc_now(),
                "inputs": inputs, "configuration": {"reference": args.reference, "ks": [10, 20],
                    "ranking": "Exact float64 cosine; self excluded; ties by ascending app ID; all candidates use the same method",
                    "vector_change_atol": 1e-7, "scope": "All frozen queries; no evidence database or new clustering"},
                "software": {"python": platform.python_version(), "numpy": np.__version__,
                    "implementation_sha256": {name: sha256_file(ROOT / name) for name in ("mixture_impact.py", "report.py", "neighbors.py")}}}
    write_manifest(output, manifest)
    try:
        memberships = cohort.group_memberships(frozen["selection"])
        groups = [group["name"] for group in frozen["selection"]["groups"]]
        reference = methods[args.reference]
        appids = reference["appids"]
        reference_top = top_neighbors(appids, reference["vectors"])
        payload = {"format_version": 1, "reference": args.reference, "candidate_count": len(appids), "methods": {}}
        checked = {}
        metadata = {}
        configurations = {}
        for record in inputs:
            source = json.loads((Path(record["directory"]) / "manifest.json").read_text())
            metadata.update(source["methods"])
            configurations.update({name: source["configuration"] for name in source["methods"]})
        for name, method in mixtures.items():
            cuts = {game["appid"]: report.cluster_evidence(method, game["appid"], game["review_ids"], checked) for game in frozen["games"]}
            current_top = top_neighbors(appids, method["vectors"])
            rows = compare_method(appids, reference["vectors"], method["vectors"], reference_top, current_top, cuts, memberships)
            alpha = metadata[name]["alpha"]
            error = max(row["max_abs_vector_delta"] for row in rows)
            if alpha == 1 and error > 1e-7:
                raise ValueError(f"{name}: alpha=1 differs from the equal-review control")
            payload["methods"][name] = {"alpha": alpha, "requested_clusters": metadata[name]["requested_clusters"],
                "retention": {key: configurations[name][key] for key in ("min_reviews", "min_cluster_size", "min_silhouette")},
                "max_abs_vector_delta": error, "scopes": scope_summaries(rows, groups), "games": rows}
            print(f"Measured {name}: {len(rows)} query neighborhoods", flush=True)
        write_json(output / "metrics.json", payload)
        with (output / "game-impact.csv").open('w', newline='', encoding='utf-8') as file:
            fields = ["method", "appid", "groups", "retained_cluster_count", "fallback_reason", "vector_changed", "cosine_to_reference",
                      "k", "effective_k", "overlap_fraction", "added", "removed", "ordered_list_changed"]
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for name, method in payload["methods"].items():
                for row in method["games"]:
                    base = {key: row[key] for key in fields if key in row}
                    base["groups"] = json.dumps(row["groups"])
                    for k, change in row["neighborhoods"].items():
                        writer.writerow({"method": name, **base, "k": k, **change,
                                         "added": json.dumps(change["added"]), "removed": json.dumps(change["removed"])})
        neighbor_link = None
        if args.neighbor_report:
            neighbor = args.neighbor_report.expanduser().resolve(strict=True)
            manifest["neighbor_report"] = {"file": str(neighbor), "file_sha256": sha256_file(neighbor)}
            neighbor_link = Path(os.path.relpath(neighbor, output)).as_posix()
        (output / "index.html").write_text(render_html(payload, neighbor_link), encoding='utf-8')
        manifest["summary"] = {name: method["scopes"] for name, method in payload["methods"].items()}
        manifest["files"] = {name: sha256_file(output / name) for name in ("metrics.json", "game-impact.csv", "index.html")}
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest["status"], manifest["error"] = "failed", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        manifest["finished_at"] = utc_now()
        write_manifest(output, manifest)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, action='append', required=True, help='Completed vector run; repeat for baseline and mixture runs')
    parser.add_argument('--reference', default='equal_review_mean')
    parser.add_argument('--output', type=Path, help='New output directory')
    parser.add_argument('--neighbor-report', type=Path, help='Existing exported neighborhood HTML to link from the summary')
    args = parser.parse_args(argv)
    if args.reference != 'equal_review_mean':
        parser.error('Mixture arithmetic and fallback checks require --reference equal_review_mean')
    return args


if __name__ == '__main__':
    print(build_impact(parse_args()))
