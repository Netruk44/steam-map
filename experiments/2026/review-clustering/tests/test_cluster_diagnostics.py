import contextlib
import csv
import io
import json
from pathlib import Path
import pickle
import sqlite3
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cluster
import cluster_diagnostics as diagnostic
import run


class DiagnosticTests(unittest.TestCase):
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
            for appid, minority in [(10, 2), (20, 4), (30, 0)]:
                values = [[1., 0]]*(10-minority) + [[0., 1]]*minority if appid != 30 else [[1., 0]]
                for index, value in enumerate(values):
                    review_id = appid*10+index
                    conn.execute("INSERT INTO review_embeddings VALUES (?, ?, ?)", (review_id, pickle.dumps([value]), appid))
                    conn.execute("INSERT INTO appreviews VALUES (?, ?, ?, ?)", (review_id, appid, '=Evidence </script><script>alert(1)</script>', '{"voted_up": true}'))
                conn.execute("INSERT INTO appdetails VALUES (?, ?)", (appid, json.dumps({"name": f"Title {appid}"})))
            conn.commit()
        self.extraction = self.root / "extraction"
        self.clusters = self.root / "cluster_run"
        with contextlib.redirect_stdout(io.StringIO()):
            run.extract(run.parse_args(["--db", str(self.db), "--output", str(self.extraction), "--appid", "10", "--appid", "20", "--appid", "30"]))
            cluster.build_clusters(cluster.parse_args(["--input", str(self.extraction), "--output", str(self.clusters),
                                                      "--clusters", "2", "4", "--min-reviews", "5", "--min-cluster-size", "3"]))

    def build(self, name="diagnostics", *options):
        output = self.root / name
        args = diagnostic.parse_args(["--input", str(self.clusters), "--output", str(output), "--all-small", "3", *options])
        with contextlib.redirect_stdout(io.StringIO()):
            diagnostic.build_diagnostics(args)
        return output, json.loads((output / "manifest.json").read_text()), json.loads((output / "clusters.json").read_text())

    def test_rejected_proposals_have_real_membership_and_evidence_before_fallback(self):
        before = run.sha256_file(self.clusters / "manifest.json")
        db_before = self.db.read_bytes()
        output, manifest, data = self.build()
        self.assertEqual(manifest["status"], "complete")
        game = next(game for game in data["games"] if game["appid"] == 10)
        cut = game["cuts"]["2"]
        self.assertTrue(cut["attempted"])
        self.assertEqual(cut["fallback_reason"], "small_cluster")
        self.assertEqual([item["count"] for item in cut["proposed"]], [8, 2])
        self.assertEqual([item["count"] for item in cut["retained"]], [10])
        tiny = cut["proposed"][1]
        self.assertTrue(tiny["below_minimum"])
        self.assertEqual(tiny["review_ids"], [108, 109])
        self.assertEqual({item["review_id"] for item in tiny["examples"]}, {108, 109})
        for item in tiny["examples"]:
            self.assertIn("all_members", item["roles"])
            self.assertTrue(game["reviews"][str(item["review_id"])]["available"])
        for game in data["games"]:
            for cut in game["cuts"].values():
                for partition in ("proposed", "retained"):
                    for item in cut[partition]:
                        self.assertEqual(item["count"], len(item["review_ids"]))
                        self.assertTrue({example["review_id"] for example in item["examples"]} <= set(item["review_ids"]))
        self.assertEqual(before, run.sha256_file(self.clusters / "manifest.json"))
        self.assertEqual(db_before, self.db.read_bytes())
        self.assertEqual(manifest["summary"]["by_requested_clusters"]["2"]["retained_splits"], 1)
        self.assertEqual(manifest["summary"]["missing_review_texts"], 0)
        for filename, digest in manifest["files"].items():
            self.assertEqual(run.sha256_file(output / filename), digest)

    def test_sparse_and_insufficient_cases_are_not_invented_proposals(self):
        _, _, data = self.build()
        sparse = next(game for game in data["games"] if game["appid"] == 30)
        self.assertFalse(sparse["cuts"]["2"]["attempted"])
        self.assertEqual(sparse["cuts"]["2"]["proposed"], [])
        large = next(game for game in data["games"] if game["appid"] == 10)
        self.assertFalse(large["cuts"]["4"]["attempted"])
        self.assertEqual(large["cuts"]["4"]["fallback_reason"], "insufficient_reviews_for_cut")

    def test_sampling_is_reproducible_and_csv_html_are_safe(self):
        output, _, data = self.build()
        _, _, repeated = self.build("repeated")
        self.assertEqual(data, repeated)
        game = data["games"][0]
        roles = {role for example in game["cuts"]["2"]["proposed"][0]["examples"] for role in example["roles"]}
        self.assertTrue({"central", "boundary", "random"} <= roles)
        with (output/"review-evidence.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertTrue(all(row["excerpt"].startswith("'=") for row in rows))
        html = (output/"index.html").read_text()
        self.assertNotIn("__DIAGNOSTIC_DATA__", html)
        self.assertNotIn("Evidence </script>", html)
        self.assertIn("\\u003c/script>", html)
        browser_data = json.loads(html.split('<script id="diagnostic-data" type="application/json">')[1].split('</script>')[0])
        self.assertNotIn("review_ids", browser_data["games"][0]["cuts"]["2"]["retained"][0])
        self.assertIn("review_ids", data["games"][0]["cuts"]["2"]["retained"][0])
        with self.assertRaises(FileExistsError):
            self.build()

    def test_scopes_missing_text_and_invalid_cuts(self):
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            conn.execute("DELETE FROM appreviews WHERE recommendationid=109")
            conn.commit()
        _, manifest, data = self.build("scope", "--appid", "10", "--clusters", "2")
        self.assertEqual([game["appid"] for game in data["games"]], [10])
        self.assertEqual(data["cluster_counts"], [2])
        self.assertEqual(manifest["summary"]["missing_review_texts"], 1)
        self.assertFalse(data["games"][0]["reviews"]["109"]["available"])
        with self.assertRaisesRegex(ValueError, "must exist"):
            self.build("invalid_k", "--clusters", "16")
        with self.assertRaisesRegex(ValueError, "Unknown cohort group"):
            self.build("invalid_group", "--group", "missing")

    def test_cache_integrity_failures_leave_failed_manifest(self):
        with (self.clusters/"clusters/10-k2.npz").open("ab") as file:
            file.write(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.build()
        manifest = json.loads((self.root/"diagnostics/manifest.json").read_text())
        self.assertEqual(manifest["status"], "failed")


if __name__ == "__main__":
    unittest.main()
