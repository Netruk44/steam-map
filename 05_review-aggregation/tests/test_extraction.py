import contextlib
import hashlib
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
import run
import sqlite_helpers


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        # Also exercise SQLite URI escaping.
        self.db = self.root / "embeddings #1?.db"
        self.writer = sqlite3.connect(self.db)
        self.addCleanup(self.writer.close)
        self.writer.executescript("""
            CREATE TABLE review_embeddings (
                recommendationid INTEGER PRIMARY KEY, embedding BLOB NOT NULL,
                appid INTEGER NOT NULL
            );
            CREATE INDEX review_embeddings_appid_index ON review_embeddings(appid);
            CREATE TABLE description_embeddings (appid INTEGER PRIMARY KEY, embedding BLOB NOT NULL);
        """)
        self.put_review(20, 200, [[0, 1]])
        self.put_review(10, 102, [[3, 4], [5, 6]])
        self.put_review(10, 101, [[1, 2]])
        self.writer.execute("INSERT INTO description_embeddings VALUES (?, ?)",
                            (10, pickle.dumps([[7, 8]])))
        self.writer.commit()

    def put_review(self, appid, review_id, chunks):
        self.writer.execute("INSERT OR REPLACE INTO review_embeddings VALUES (?, ?, ?)",
                            (review_id, pickle.dumps(chunks), appid))
        self.writer.commit()

    def connect(self, **kwargs):
        conn = sqlite_helpers.create_connection(self.db, **kwargs)
        self.addCleanup(conn.close)
        return conn

    def extract(self, name="run", *options):
        output = self.root / name
        args = run.parse_args(["--db", str(self.db), "--output", str(output), *options])
        with contextlib.redirect_stdout(io.StringIO()):
            run.extract(args)
        return output

    def test_read_only_connection_does_not_change_source(self):
        before = hashlib.sha256(self.db.read_bytes()).hexdigest()
        conn = self.connect()
        self.assertEqual(conn.execute("PRAGMA query_only").fetchone()[0], 1)
        with self.assertRaises(sqlite3.OperationalError):
            conn.execute("DELETE FROM review_embeddings")
        sqlite_helpers.load_game(conn, 10)
        conn.close()
        self.assertEqual(hashlib.sha256(self.db.read_bytes()).hexdigest(), before)
        self.assertFalse(Path(str(self.db) + "-wal").exists())

    def test_missing_database_is_not_created(self):
        missing = self.root / "missing.db"
        with self.assertRaises(FileNotFoundError):
            sqlite_helpers.create_connection(missing)
        self.assertFalse(missing.exists())

    def test_selection_is_sorted_bounded_and_deduplicated(self):
        conn = self.connect()
        self.assertEqual(sqlite_helpers.select_appids(conn, None, 1), [10])
        self.assertEqual(sqlite_helpers.select_appids(conn, [20, 10, 20], 5), [10, 20])
        with self.assertRaisesRegex(ValueError, "999.*no review embeddings"):
            sqlite_helpers.select_appids(conn, [999], 5)

    def test_chunks_keep_review_boundaries_and_values(self):
        game = sqlite_helpers.load_game(self.connect(), 10, include_descriptions=True)
        np.testing.assert_array_equal(game.review_ids, [101, 102])
        np.testing.assert_array_equal(game.review_chunk_offsets, [0, 1, 3])
        np.testing.assert_array_equal(game.review_chunks, [[1, 2], [3, 4], [5, 6]])
        np.testing.assert_array_equal(game.description_chunks, [[7, 8]])
        self.assertEqual(game.review_chunks.dtype, np.float32)
        self.assertEqual(game.description_chunks.dtype, np.float32)
        self.assertEqual(game.review_ids.dtype, np.int64)

    def test_invalid_embeddings_are_rejected_with_review_context(self):
        for chunks in ([], [1, 2], [[]], [[float("nan"), 1]], [[float("inf"), 1]],
                       [[1, 2], [3]], [[1, 2, 3]]):
            with self.subTest(chunks=chunks):
                self.put_review(10, 102, chunks)
                with contextlib.closing(self.connect()) as conn:
                    with self.assertRaisesRegex(ValueError, "App 10, review 102"):
                        sqlite_helpers.load_game(conn, 10, dimensions=2)

    def test_corrupt_pickle_is_rejected(self):
        self.writer.execute("UPDATE review_embeddings SET embedding = ? WHERE recommendationid = 101",
                            (b"not a pickle",))
        self.writer.commit()
        with self.assertRaisesRegex(ValueError, "review 101: cannot decode"):
            sqlite_helpers.load_game(self.connect(), 10)

    def test_description_is_optional_but_validated_when_requested(self):
        with contextlib.closing(self.connect()) as conn:
            self.assertIsNone(sqlite_helpers.load_game(conn, 20).description_chunks)
            with self.assertRaisesRegex(ValueError, "App 20 has no description"):
                sqlite_helpers.load_game(conn, 20, include_descriptions=True)
        self.writer.execute("UPDATE description_embeddings SET embedding = ?", (pickle.dumps([[1, 2, 3]]),))
        self.writer.commit()
        with self.assertRaisesRegex(ValueError, "description: expected 2 dimensions"):
            sqlite_helpers.load_game(self.connect(), 10, include_descriptions=True)

    def test_immutable_option_and_sidecar_rejection(self):
        conn = self.connect(immutable=True)
        self.assertEqual(len(sqlite_helpers.load_game(conn, 10).review_ids), 2)
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(self.db) + suffix)
            sidecar.touch()
            with self.assertRaisesRegex(ValueError, "WAL/SHM"):
                sqlite_helpers.create_connection(self.db, immutable=True)
            sidecar.unlink()

    def test_schema_validation(self):
        self.writer.execute("DROP TABLE description_embeddings")
        self.writer.commit()
        conn = self.connect()
        sqlite_helpers.validate_schema(conn, False)
        with self.assertRaisesRegex(ValueError, "description_embeddings"):
            sqlite_helpers.validate_schema(conn, True)

    def test_run_manifest_and_cache_round_trip(self):
        output = self.extract("first", "--appid", "10", "--include-descriptions")
        manifest = json.loads((output / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(manifest["configuration"]["selected_appids"], [10])
        self.assertEqual(manifest["embedding_provenance"]["model"], None)
        self.assertFalse(manifest["source"]["files_changed_during_run"])
        record = manifest["games"][0]
        self.assertEqual((record["review_count"], record["review_chunk_count"], manifest["dimensions"]), (2, 3, 2))
        self.assertEqual(run.sha256_file(output / record["file"]), record["file_sha256"])
        with np.load(output / record["file"], allow_pickle=False) as cache:
            self.assertEqual(int(cache["appid"]), 10)
            np.testing.assert_array_equal(cache["review_ids"], [101, 102])
            np.testing.assert_array_equal(cache["review_chunks"][cache["review_chunk_offsets"][1]:], [[3, 4], [5, 6]])
            self.assertEqual(cache["description_chunks"].dtype, np.float32)
        second = self.extract("second", "--appid", "10", "--include-descriptions")
        other = json.loads((second / "manifest.json").read_text())
        self.assertEqual(record["input_embeddings_sha256"], other["games"][0]["input_embeddings_sha256"])
        with self.assertRaises(FileExistsError):
            self.extract("first")

    def test_mismatched_game_dimensions_leave_failed_manifest(self):
        self.put_review(20, 200, [[1, 2, 3]])
        with self.assertRaisesRegex(ValueError, "App 20, review 200: expected 2 dimensions"):
            self.extract("failed", "--limit", "2")
        manifest = json.loads((self.root / "failed" / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual([game["appid"] for game in manifest["games"]], [10])
        self.assertIn("expected 2 dimensions", manifest["error"])


if __name__ == "__main__":
    unittest.main()
