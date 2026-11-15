import ast
import contextlib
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
import pool
import pooling
import run


def legacy_pool_review_embeddings():
    """Execute the actual map function without importing PCA/UMAP or running a map."""
    path = Path(__file__).resolve().parents[2] / "12_plotly-map" / "make_data_json.py"
    module = ast.parse(path.read_text(encoding="utf-8"))
    function = next(node for node in module.body
                    if isinstance(node, ast.FunctionDef) and node.name == "pool_review_embeddings")
    namespace = {"np": np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[function.name]


class PoolingMathTests(unittest.TestCase):
    def test_multi_chunk_reviews_receive_different_weights(self):
        chunks = np.asarray([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
        offsets = np.asarray([0, 2, 3], dtype=np.int64)
        np.testing.assert_allclose(pooling.chunk_mean(chunks), np.asarray([2, 1]) / np.sqrt(5), atol=1e-7)
        np.testing.assert_allclose(pooling.equal_review_mean(chunks, offsets), np.asarray([1, 1]) / np.sqrt(2), atol=1e-7)

    def test_review_means_are_normalized_before_averaging(self):
        chunks = np.asarray([[2, 0], [0, 1]], dtype=np.float32)
        offsets = np.asarray([0, 1, 2], dtype=np.int64)
        np.testing.assert_allclose(pooling.equal_review_mean(chunks, offsets), [2**-0.5] * 2, atol=1e-7)
        self.assertFalse(np.allclose(pooling.chunk_mean(chunks), pooling.equal_review_mean(chunks, offsets)))

    def test_single_chunk_unit_reviews_agree_and_one_review_is_supported(self):
        chunks = np.eye(3, dtype=np.float32)
        np.testing.assert_allclose(pooling.chunk_mean(chunks), pooling.equal_review_mean(chunks, np.arange(4, dtype=np.int64)), atol=1e-7)
        np.testing.assert_allclose(pooling.chunk_mean(chunks), pooling.equal_review_mean(chunks, np.asarray([0, 3], dtype=np.int64)), atol=1e-7)

    def test_chunk_mean_matches_actual_map_function(self):
        rng = np.random.default_rng(42)
        reviews = {101: rng.normal(size=(1, 16)), 102: rng.normal(size=(4, 16)), 103: rng.normal(size=(2, 16))}
        chunks = np.concatenate(list(reviews.values())).astype(np.float32)
        # Includes the float32 conversion difference from the original float64 inputs.
        expected = legacy_pool_review_embeddings()(reviews)
        np.testing.assert_allclose(pooling.chunk_mean(chunks), expected, rtol=1e-6, atol=1e-7)

    def test_zero_review_mean_and_zero_game_mean_fail_explicitly(self):
        chunks = np.asarray([[1, 0], [-1, 0]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Chunk mean.*zero"):
            pooling.chunk_mean(chunks)
        with self.assertRaisesRegex(ValueError, "Equal-review mean.*zero"):
            pooling.equal_review_mean(chunks, np.asarray([0, 1, 2], dtype=np.int64))
        chunks = np.asarray([[1, 0], [-1, 0], [0, 1]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Review index 0.*zero"):
            pooling.equal_review_mean(chunks, np.asarray([0, 2, 3], dtype=np.int64))

    def test_invalid_chunk_arrays_and_review_boundaries_fail(self):
        chunks = np.eye(2, dtype=np.float32)
        for offsets in ([1, 2], [0, 1], [0, 0, 2], [0, 3, 2], [0], []):
            with self.subTest(offsets=offsets), self.assertRaisesRegex(ValueError, "offsets"):
                pooling.validate_chunks(chunks, np.asarray(offsets, dtype=np.int64))
        for invalid in (np.eye(2), np.empty((0, 2), dtype=np.float32), np.asarray([[np.nan, 1]], dtype=np.float32)):
            with self.subTest(chunks=invalid), self.assertRaises(ValueError):
                pooling.validate_chunks(invalid, np.asarray([0, len(invalid)], dtype=np.int64))


class BaselineCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        db = self.root / "input.db"
        with contextlib.closing(sqlite3.connect(db)) as conn:
            conn.execute("CREATE TABLE review_embeddings (recommendationid INTEGER PRIMARY KEY, embedding BLOB, appid INTEGER)")
            conn.executemany("INSERT INTO review_embeddings VALUES (?, ?, ?)", [
                (101, pickle.dumps([[1, 0], [1, 0]]), 10),
                (102, pickle.dumps([[0, 1]]), 10),
                (201, pickle.dumps([[0, 2]]), 20),
            ])
            conn.commit()
        self.input = self.root / "extraction"
        with contextlib.redirect_stdout(io.StringIO()):
            run.extract(run.parse_args(["--db", str(db), "--output", str(self.input), "--appid", "10", "--appid", "20"]))
        # Pooling must be possible with the extracted inputs alone.
        db.unlink()

    def build(self, name="baselines"):
        output = self.root / name
        with contextlib.redirect_stdout(io.StringIO()):
            pool.build_baselines(self.input, output)
        return output, json.loads((output / "manifest.json").read_text())

    def rewrite_cache(self, **changes):
        manifest_path = self.input / "manifest.json"
        source = json.loads(manifest_path.read_text())
        cache_path = self.input / source["games"][0]["file"]
        with np.load(cache_path, allow_pickle=False) as cache:
            arrays = {key: cache[key] for key in cache.files}
        arrays.update(changes)
        np.savez(cache_path, **arrays)
        source["games"][0]["file_sha256"] = run.sha256_file(cache_path)
        run.write_json(manifest_path, source)

    def test_artifacts_preserve_order_counts_and_frozen_source_references(self):
        before = run.sha256_file(self.input / "manifest.json")
        output, manifest = self.build()
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(manifest["summary"]["game_count"], 2)
        self.assertEqual(manifest["summary"]["games_with_multi_chunk_reviews"], 1)
        self.assertEqual((self.input / "cohort.json").read_bytes(), (output / "cohort.json").read_bytes())
        self.assertEqual(before, run.sha256_file(self.input / "manifest.json"))
        for name in pool.METHODS:
            record = manifest["methods"][name]
            self.assertEqual(record["file_sha256"], run.sha256_file(output / record["file"]))
            with np.load(output / record["file"], allow_pickle=False) as cached:
                np.testing.assert_array_equal(cached["appids"], [10, 20])
                np.testing.assert_array_equal(cached["review_counts"], [2, 1])
                np.testing.assert_array_equal(cached["review_chunk_counts"], [3, 1])
                self.assertEqual(cached["vectors"].shape, (2, 2))
                self.assertEqual(cached["vectors"].dtype, np.float32)
                np.testing.assert_allclose(np.linalg.norm(cached["vectors"], axis=1), 1, atol=1e-7)
        self.assertEqual(manifest["games"][0]["groups"], ["anchors"])
        _, second = self.build("repeat")
        self.assertEqual(manifest["summary"], second["summary"])
        for name in pool.METHODS:
            with np.load(output / f"{name}.npz") as left, np.load(self.root / "repeat" / f"{name}.npz") as right:
                np.testing.assert_array_equal(left["vectors"], right["vectors"])
        with self.assertRaises(FileExistsError):
            self.build()

    def test_incomplete_input_and_cohort_checksum_mismatch_fail_before_output(self):
        manifest_path = self.input / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["status"] = "failed"
        run.write_json(manifest_path, manifest)
        with self.assertRaisesRegex(ValueError, "complete"):
            self.build()
        manifest["status"] = "complete"
        run.write_json(manifest_path, manifest)
        with (self.input / "cohort.json").open("a") as file:
            file.write(" ")
        with self.assertRaisesRegex(ValueError, "cohort checksum"):
            self.build()
        self.assertFalse((self.root / "baselines").exists())

    def test_cache_checksum_mismatch_leaves_failed_manifest(self):
        with (self.input / "embeddings" / "10.npz").open("ab") as file:
            file.write(b"modified")
        with self.assertRaisesRegex(ValueError, "App 10.*checksum"):
            self.build()
        manifest = json.loads((self.root / "baselines" / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "failed")
        self.assertNotIn("file", manifest["methods"]["chunk_mean"])

    def test_mismatched_review_ids_and_invalid_offsets_are_not_silently_pooled(self):
        for name, changes, message in [
            ("ids", {"review_ids": np.asarray([101, 999], dtype=np.int64)}, "review IDs"),
            ("offsets", {"review_ids": np.asarray([101, 102], dtype=np.int64),
                         "review_chunk_offsets": np.asarray([0, 0, 3], dtype=np.int64)}, "offsets"),
        ]:
            with self.subTest(name=name):
                self.rewrite_cache(**changes)
                with self.assertRaisesRegex(ValueError, f"App 10.*{message}"):
                    self.build(name)

    def test_zero_review_mean_fails_run_without_dropping_game(self):
        self.rewrite_cache(review_chunks=np.asarray([[1, 0], [-1, 0], [0, 1]], dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "App 10.*zero"):
            self.build()
        manifest = json.loads((self.root / "baselines" / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["games"], [])


if __name__ == "__main__":
    unittest.main()
