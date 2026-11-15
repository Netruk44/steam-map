import contextlib
import csv
import io
import json
from pathlib import Path
import pickle
import shutil
import sqlite3
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import neighbors
import pool
import report
import run


class NeighborTests(unittest.TestCase):
    def test_exact_cosine_normalizes_vectors_excludes_self_and_breaks_ties_by_id(self):
        ids = np.asarray([10, 20, 30, 40], dtype=np.int64)
        vectors = np.asarray([[2, 0], [1, 1], [2, 2], [-1, 0]])
        rows = neighbors.exact_neighbors(ids, vectors, [10])[10]
        self.assertEqual([row["appid"] for row in rows], [20, 30, 40])
        self.assertEqual([row["rank"] for row in rows], [1, 2, 3])
        self.assertAlmostEqual(rows[0]["cosine"], 2**-0.5)
        self.assertAlmostEqual(rows[-1]["cosine"], -1)

    def test_comparison_tracks_entry_exit_and_full_rank_changes(self):
        def ranking(ids):
            return [{"appid": appid, "rank": i + 1, "cosine": 1 / (i + 1)} for i, appid in enumerate(ids)]
        comparison = neighbors.compare_rankings(ranking([20, 30, 40]), ranking([40, 20, 30]), 2)
        self.assertEqual(comparison["added"], [40])
        self.assertEqual(comparison["removed"], [30])
        self.assertEqual(comparison["overlap_fraction"], 0.5)
        self.assertEqual(comparison["rows"][0]["rank_change"], 2)
        self.assertEqual(comparison["removed_rows"][0]["rank"], 3)
        self.assertEqual(neighbors.compare_rankings(ranking([20]), ranking([20]), 20)["effective_k"], 1)

    def test_invalid_vectors_cohorts_and_anchors_fail(self):
        ids = np.asarray([10, 20], dtype=np.int64)
        for values in ([[0, 0], [1, 0]], [[float("nan"), 0], [1, 0]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                neighbors.exact_neighbors(ids, np.asarray(values), [10])
        with self.assertRaisesRegex(ValueError, "outside"):
            neighbors.exact_neighbors(ids, np.eye(2), [999])
        with self.assertRaisesRegex(ValueError, "sorted unique"):
            neighbors.exact_neighbors(ids[::-1], np.eye(2), [10])

    def test_representatives_use_per_review_means_and_handle_zero_means(self):
        chunks = np.asarray([[1, 0], [1, 0], [0, 1], [1, 0], [-1, 0]], dtype=np.float32)
        offsets = np.asarray([0, 2, 3, 5], dtype=np.int64)
        found = report.representatives(chunks, offsets, [101, 102, 103], np.asarray([1., 0]), 3)
        self.assertEqual([row["review_id"] for row in found], [101, 102])
        self.assertEqual(found[0]["representativeness_cosine"], 1)


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.db = self.root / "input.db"
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            conn.executescript("""
                CREATE TABLE review_embeddings (recommendationid INTEGER PRIMARY KEY, embedding BLOB, appid INTEGER);
                CREATE TABLE appreviews (recommendationid INTEGER PRIMARY KEY, appid INTEGER, review TEXT, datajson TEXT);
                CREATE TABLE appdetails (appid INTEGER PRIMARY KEY, datajson TEXT);
            """)
            for appid, chunks in [(10, [[1, 0], [1, 0]]), (20, [[0.9, 0.1]]), (30, [[0.1, 0.9]]), (40, [[0, 1]])]:
                review_id = appid * 10
                conn.execute("INSERT INTO review_embeddings VALUES (?, ?, ?)", (review_id, pickle.dumps(chunks), appid))
                conn.execute("INSERT INTO appreviews VALUES (?, ?, ?, ?)", (review_id, appid, 'Evidence </script><script>alert(1)</script> & details', '{"voted_up": true}'))
                conn.execute("INSERT INTO appdetails VALUES (?, ?)", (appid, json.dumps({"name": f"Title {appid}"})))
            conn.commit()
        self.extraction = self.root / "extraction"
        self.baselines = self.root / "baselines"
        with contextlib.redirect_stdout(io.StringIO()):
            run.extract(run.parse_args(["--db", str(self.db), "--output", str(self.extraction), "--appid", "10", "--appid", "20", "--appid", "30", "--appid", "40"]))
            pool.build_baselines(self.extraction, self.baselines)

    def build(self, name="report", *extra):
        output = self.root / name
        args = report.parse_args(["--input", str(self.baselines), "--output", str(output), *extra])
        with contextlib.redirect_stdout(io.StringIO()):
            report.build_report(args)
        return output, json.loads((output / "manifest.json").read_text()), json.loads((output / "neighbors.json").read_text())

    def test_end_to_end_report_has_matching_candidates_evidence_and_safe_html(self):
        before = self.db.read_bytes()
        output, manifest, data = self.build()
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(data["anchors"], [10, 20, 30, 40])
        self.assertEqual(data["candidate_count"], 4)
        self.assertEqual(manifest["summary"]["missing_review_texts"], 0)
        self.assertEqual(self.db.read_bytes(), before)
        for anchor in data["anchors"]:
            for method in data["methods"]:
                rows = data["comparisons"][str(anchor)][method["label"]]["20"]["rows"]
                self.assertEqual(len(rows), 3)
                self.assertNotIn(anchor, [row["appid"] for row in rows])
                for row in rows:
                    evidence = data["games"][str(row["appid"])]["evidence"][method["label"]]
                    self.assertTrue(evidence["reviews"])
        html = (output / "index.html").read_text()
        self.assertNotIn("__REPORT_DATA__", html)
        self.assertNotIn("Evidence </script>", html)
        self.assertIn("\\u003c/script>", html)
        self.assertIn("Reveal method names", html)
        self.assertIn('id="change-filter"', html)
        self.assertIn('id="method"', html)
        self.assertIn('<details class="judgment" id="judgments">', html)
        self.assertEqual(data["reference"], next(item["label"] for item in data["methods"] if item["name"] == "equal_review_mean"))
        for name, digest in manifest["files"].items():
            self.assertEqual(run.sha256_file(output / name), digest)
        with (output / "neighbors.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 4 * 3 * 2)
        self.assertIn("status_top_10", rows[0])
        _, _, repeated = self.build("repeat")
        self.assertEqual(data, repeated)
        with self.assertRaises(FileExistsError):
            self.build()

    def test_explicit_anchor_and_missing_text_are_reported(self):
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            conn.execute("DELETE FROM appreviews WHERE recommendationid = 200")
            conn.commit()
        _, manifest, data = self.build("missing", "--appid", "10", "--excerpt-chars", "8")
        self.assertEqual(data["anchors"], [10])
        self.assertEqual(manifest["summary"]["missing_review_texts"], 1)
        self.assertFalse(data["games"]["20"]["reviews"]["200"]["available"])
        self.assertTrue(data["games"]["10"]["reviews"]["100"]["truncated"])

    def test_unknown_anchors_and_groups_fail(self):
        with self.assertRaisesRegex(ValueError, "frozen candidate"):
            self.build("unknown", "--appid", "999")
        with self.assertRaisesRegex(ValueError, "No anchors"):
            self.build("group", "--anchor-group", "missing")

    def test_vector_integrity_and_candidate_membership_are_enforced(self):
        vector_file = self.baselines / "equal_review_mean.npz"
        with vector_file.open("ab") as file:
            file.write(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.build("checksum")
        with np.load(vector_file) as cache:
            arrays = {key: cache[key] for key in cache.files}
        arrays["appids"] = arrays["appids"][::-1]
        np.savez(vector_file, **arrays)
        path = self.baselines / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["methods"]["equal_review_mean"]["file_sha256"] = run.sha256_file(vector_file)
        run.write_json(path, manifest)
        with self.assertRaisesRegex(ValueError, "app IDs"):
            self.build("membership")

    def test_additional_aggregator_and_different_width_evidence_fallback(self):
        extra = self.root / "extra"
        shutil.copytree(self.baselines, extra)
        filename = extra / "new_method.npz"
        np.savez(filename, appids=np.asarray([10, 20, 30, 40], dtype=np.int64),
                 vectors=np.asarray([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.float32),
                 review_counts=np.ones(4, dtype=np.int64))
        path = extra / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["methods"] = {"new_method": {"file": filename.name, "file_sha256": run.sha256_file(filename)}}
        run.write_json(path, manifest)
        _, _, data = self.build("third", "--input", str(extra))
        self.assertEqual(len(data["methods"]), 3)
        label = next(item["label"] for item in data["methods"] if item["name"] == "new_method")
        self.assertEqual(data["games"]["10"]["evidence"][label]["basis"], "shared_chunk_mean_embedding")

    def test_combining_methods_rejects_duplicate_names_and_different_frozen_reviews(self):
        extra = self.root / "other"
        shutil.copytree(self.baselines, extra)
        with self.assertRaisesRegex(ValueError, "Duplicate method"):
            self.build("duplicate", "--input", str(extra))
        cohort_path = extra / "cohort.json"
        frozen = json.loads(cohort_path.read_text())
        frozen["games"][0]["review_ids"] = [101]
        run.write_json(cohort_path, frozen)
        path = extra / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["cohort"]["file_sha256"] = run.sha256_file(cohort_path)
        run.write_json(path, manifest)
        with self.assertRaisesRegex(ValueError, "same frozen games, reviews"):
            self.build("mismatched", "--input", str(extra))

    def test_cluster_evidence_membership_texts_and_integrity(self):
        extra = self.root / "cluster_run"
        shutil.copytree(self.baselines, extra)
        manifest_path = extra / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        record = dict(manifest["methods"]["equal_review_mean"])
        record["cluster_evidence"] = {"requested_clusters": 2}
        manifest["methods"] = {"local_example": record}
        for game in manifest["games"]:
            appid = game["appid"]
            filename = f"cluster-{appid}.npz"
            np.savez(extra/filename, review_ids=np.asarray([appid*10], dtype=np.int64),
                     labels=np.asarray([0], dtype=np.int64), counts=np.asarray([1], dtype=np.int64))
            game["cuts"] = {"2": {"file": filename, "file_sha256": run.sha256_file(extra/filename),
                "cluster_count": 1, "silhouette": None, "fallback_reason": "sparse_reviews",
                "clusters": [{"cluster": 0, "count": 1, "share": 1., "dispersion": 0.,
                              "representative_review_ids": [appid*10]}]}}
        run.write_json(manifest_path, manifest)
        _, _, data = self.build("clusters", "--input", str(extra), "--initial-method", "local_example")
        label = next(item["label"] for item in data["methods"] if item["name"] == "local_example")
        self.assertEqual(data["initial_method"], label)
        self.assertEqual(data["games"]["10"]["clusters"][label]["clusters"][0]["representative_review_ids"], [100])
        with (extra/"cluster-10.npz").open("ab") as file:
            file.write(b"changed")
        with self.assertRaisesRegex(ValueError, "cluster evidence checksum"):
            self.build("bad_clusters", "--input", str(extra))


if __name__ == "__main__":
    unittest.main()
