import contextlib
import io
import json
from pathlib import Path
import pickle
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cohort
import run
import sqlite_helpers


class CohortTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.db = self.root / "input.db"
        with contextlib.closing(sqlite3.connect(self.db)) as conn:
            conn.executescript("""
                CREATE TABLE review_embeddings (
                    recommendationid INTEGER PRIMARY KEY, embedding BLOB, appid INTEGER
                );
                CREATE INDEX review_embeddings_appid_index ON review_embeddings(appid);
                CREATE TABLE description_embeddings (appid INTEGER PRIMARY KEY, embedding BLOB);
            """)
            # App N has exactly N embedded reviews, each with two chunks.
            blob = pickle.dumps([[1, 2], [3, 4]])
            conn.executemany("INSERT INTO review_embeddings VALUES (?, ?, ?)",
                             ((appid * 1000 + review + 1, blob, appid)
                              for appid in range(1, 61) for review in range(appid)))
            conn.executemany("INSERT INTO description_embeddings VALUES (?, ?)",
                             ((appid, blob) for appid in range(1, 60)))
            conn.commit()

    def sample(self, groups, seed=42, descriptions=False):
        with contextlib.closing(sqlite_helpers.create_connection(self.db)) as conn:
            return cohort.sample_groups(conn, groups, seed, descriptions)

    def extract(self, name, *options):
        output = self.root / name
        args = run.parse_args(["--db", str(self.db), "--output", str(output), *options])
        with contextlib.redirect_stdout(io.StringIO()):
            run.extract(args)
        return output, json.loads((output / "manifest.json").read_text())

    def test_count_bounds_are_inclusive_and_count_reviews_not_chunks(self):
        result = self.sample([{"name": "boundary", "sample": 3, "min_reviews": 49, "max_reviews": 51}])
        self.assertEqual(result["groups"][0]["appids"], [49, 50, 51])
        self.assertEqual(result["groups"][0]["eligible_count"], 3)

    def test_sampling_is_seeded_and_without_replacement(self):
        specs = [{"name": "main", "sample": 8}]
        first = self.sample(specs)
        self.assertEqual(first, self.sample(specs))
        self.assertNotEqual(first["groups"][0]["appids"], self.sample(specs, seed=43)["groups"][0]["appids"])
        self.assertEqual(len(set(first["groups"][0]["appids"])), 8)

    def test_group_randomness_is_independent_of_order_and_other_groups(self):
        main = {"name": "main", "sample": 4, "min_reviews": 51}
        sparse = {"name": "sparse", "sample": 5, "max_reviews": 49}
        baseline = self.sample([main])["groups"][0]
        combined = self.sample([sparse, main])
        self.assertEqual(baseline, combined["groups"][1])
        self.assertEqual(baseline, self.sample([main, sparse])["groups"][0])

    def test_description_requirement_filters_random_candidates(self):
        group = {"name": "last", "sample": 1, "min_reviews": 59}
        selected = self.sample([group], descriptions=True)["groups"][0]
        self.assertEqual(selected["appids"], [59])
        self.assertEqual(selected["eligible_count"], 1)

    def test_shortage_and_invalid_groups_fail(self):
        for specs, message in [
            ([{"name": "main", "sample": 11, "min_reviews": 51}], "only 9 eligible"),
            ([{"name": "empty", "sample": 1, "min_reviews": 100}], "only 0 eligible"),
            ([{"name": "bad", "sample": 1, "min_reviews": 10, "max_reviews": 9}], "max_reviews"),
            ([{"name": "both", "sample": 1, "appids": [1]}], "either sample"),
            ([{"name": "duplicate", "appids": [1]}, {"name": "duplicate", "appids": [2]}], "unique"),
            ([{"name": "missing", "appids": [999]}], "lack required embeddings"),
            ([{"name": "missing_description", "appids": [60]}], "lack required embeddings"),
            ([{"name": "filtered", "appids": [1], "min_reviews": 3}], "only to sampled"),
        ]:
            with self.subTest(specs=specs), self.assertRaisesRegex(ValueError, message):
                self.sample(specs, descriptions=True)

    def test_appid_files_and_relative_config_paths(self):
        (self.root / "anchors.txt").write_text("# familiar titles\n10, 20\n10 # duplicate\n")
        path = self.root / "config.json"
        path.write_text(json.dumps({"groups": [{"name": "anchors", "appids": [30], "appids_file": "anchors.txt"}]}))
        specs = cohort.read_groups(path)
        self.assertEqual(self.sample(specs)["groups"][0]["appids"], [10, 20, 30])
        (self.root / "ids.json").write_text("[20, 10, 20]")
        self.assertEqual(cohort.read_appids(self.root / "ids.json"), [10, 20])
        path.write_text('{"groups": [{"name": "typo", "samples": 10}]}')
        with self.assertRaisesRegex(ValueError, "Unknown group settings"):
            cohort.read_groups(path)

    def test_combined_groups_extract_union_and_preserve_overlap_labels(self):
        path = self.root / "config.json"
        path.write_text(json.dumps({"groups": [
            {"name": "main", "sample": 2, "min_reviews": 59},
            {"name": "sparse", "sample": 2, "max_reviews": 2},
        ]}))
        anchors = self.root / "anchors.txt"
        anchors.write_text("59\n1\n")
        output, manifest = self.extract("combined", "--cohort-config", str(path), "--appid-file", str(anchors))
        self.assertEqual(manifest["configuration"]["selected_appids"], [1, 2, 59, 60])
        groups = {group["name"]: group["appids"] for group in manifest["configuration"]["selection"]["groups"]}
        self.assertEqual(groups, {"main": [59, 60], "sparse": [1, 2], "anchors": [1, 59]})
        self.assertEqual(manifest["games"][0]["groups"], ["sparse", "anchors"])
        self.assertEqual(manifest["games"][2]["groups"], ["main", "anchors"])
        self.assertEqual(len(list((output / "embeddings").glob("*.npz"))), 4)
        frozen = cohort.read_frozen(output / "cohort.json", False)
        self.assertEqual(frozen["games"][0]["review_ids"], [1001])
        self.assertEqual(run.sha256_file(output / "cohort.json"), manifest["cohort"]["file_sha256"])

    def test_simple_cli_can_add_anchors_outside_the_sample_filter(self):
        _, manifest = self.extract("simple", "--sample", "2", "--min-reviews", "59", "--seed", "7", "--appid", "1")
        self.assertEqual(manifest["configuration"]["selected_appids"], [1, 59, 60])
        self.assertEqual(manifest["configuration"]["seed"], 7)

    def test_frozen_cohort_replays_without_resampling(self):
        output, first = self.extract("first", "--sample", "3", "--max-reviews", "5")
        with mock.patch.object(cohort, "sample_groups", side_effect=AssertionError("must not resample")):
            _, second = self.extract("second", "--cohort", str(output / "cohort.json"))
        self.assertEqual(first["configuration"]["selected_appids"], second["configuration"]["selected_appids"])
        self.assertEqual([g["input_embeddings_sha256"] for g in first["games"]],
                         [g["input_embeddings_sha256"] for g in second["games"]])

    def test_frozen_cohort_rejects_changed_review_membership_and_contents(self):
        output, _ = self.extract("original", "--appid", "1")
        for name, sql, params in [
            ("contents", "UPDATE review_embeddings SET embedding = ? WHERE recommendationid = 1001", (pickle.dumps([[5, 6]]),)),
            ("membership", "INSERT INTO review_embeddings VALUES (?, ?, ?)", (1002, pickle.dumps([[1, 2]]), 1)),
        ]:
            with self.subTest(name=name):
                with contextlib.closing(sqlite3.connect(self.db)) as conn:
                    conn.execute("UPDATE review_embeddings SET embedding = ? WHERE recommendationid = 1001",
                                 (pickle.dumps([[1, 2], [3, 4]]),))
                    conn.execute(sql, params)
                    conn.commit()
                with self.assertRaisesRegex(ValueError, "differ from frozen cohort"):
                    self.extract(name, "--cohort", str(output / "cohort.json"))
                failed = json.loads((self.root / name / "manifest.json").read_text())
                self.assertEqual(failed["status"], "failed")
                self.assertFalse((self.root / name / "cohort.json").exists())

    def test_frozen_validation_and_description_policy(self):
        output, _ = self.extract("frozen", "--appid", "1")
        with self.assertRaisesRegex(ValueError, "same --include-descriptions"):
            cohort.read_frozen(output / "cohort.json", True)
        frozen = json.loads((output / "cohort.json").read_text())
        frozen["games"][0]["review_ids"] = []
        path = self.root / "invalid.json"
        path.write_text(json.dumps(frozen))
        with self.assertRaisesRegex(ValueError, "review IDs"):
            cohort.read_frozen(path, False)

    def test_cli_rejects_ambiguous_or_invalid_selection(self):
        for options in [
            ["--min-reviews", "5"], ["--sample", "1", "--min-reviews", "5", "--max-reviews", "4"],
            ["--sample", "0"], ["--seed", "-1"], ["--limit", "2", "--appid", "1"],
            ["--cohort", "frozen.json", "--appid-file", "ids.txt"],
            ["--cohort-config", "pilot.json", "--sample", "10"],
        ]:
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run.parse_args(["--db", str(self.db), *options])


if __name__ == "__main__":
    unittest.main()
