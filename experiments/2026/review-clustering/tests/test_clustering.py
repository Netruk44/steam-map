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
import cluster
import clustering
import mixture_impact
import neighbors
import pool
import run


class ClusteringMathTests(unittest.TestCase):
    def test_alpha1_identity_uses_raw_centroids(self):
        reviews = np.asarray([[1., 0], [0, 1], [-1, 0]])
        means, counts, dispersion, summaries = clustering.cluster_statistics(reviews, np.asarray([0, 0, 1]), [1, 2, 3])
        np.testing.assert_allclose(means, [[0.5, 0.5], [-1, 0]])
        np.testing.assert_allclose(clustering.mixture(means, counts, 1), [0, 1], atol=1e-7)
        np.testing.assert_allclose(dispersion, [0.5, 0])
        self.assertEqual(summaries[0]["count"], 2)
        wrong = clustering.mixture(neighbors.unit_vectors(means), counts, 1)
        self.assertFalse(np.allclose(wrong, [0, 1]))

    def test_tempering_gives_smaller_cluster_more_relative_weight(self):
        means, counts = np.eye(2), np.asarray([9, 1], dtype=np.int64)
        np.testing.assert_allclose(clustering.mixture(means, counts, 0.5), np.asarray([3, 1])/np.sqrt(10), atol=1e-7)
        np.testing.assert_allclose(clustering.mixture(means, counts, 0), [2**-0.5]*2, atol=1e-7)
        self.assertGreater(clustering.mixture(means, counts, 0.75)[1], clustering.mixture(means, counts, 1)[1])

    def test_clustering_is_deterministic_and_preserves_duplicate_review_counts(self):
        reviews = np.asarray([[1., 0]]*6 + [[0., 1]]*2)
        first, tree = clustering.cluster_grid(reviews, [2], min_reviews=2, min_cluster_size=2)
        second, other_tree = clustering.cluster_grid(reviews, [2], min_reviews=2, min_cluster_size=2)
        np.testing.assert_array_equal(first[2]["labels"], second[2]["labels"])
        np.testing.assert_array_equal(tree, other_tree)
        self.assertIsNone(first[2]["fallback_reason"])
        np.testing.assert_array_equal(np.bincount(first[2]["labels"]), [6, 2])
        self.assertEqual(first[2]["silhouette"], 1)

    def test_sparse_insufficient_small_weak_and_coincident_fallbacks(self):
        data = np.asarray([[1., 0]]*6 + [[0., 1]]*2)
        cases = [
            (data, 2, {"min_reviews": 50}, "sparse_reviews"),
            (data, 8, {"min_reviews": 2, "min_cluster_size": 2}, "insufficient_reviews_for_cut"),
            (data[:-1], 2, {"min_reviews": 2, "min_cluster_size": 2}, "small_cluster"),
            (np.asarray([[1., 0]]*8), 2, {"min_reviews": 2}, "coincident_reviews"),
            (neighbors.unit_vectors(np.asarray([[1., 0], [1., 0.1], [0.1, 1.], [0, 1.]])), 2,
             {"min_reviews": 2, "min_cluster_size": 2, "min_silhouette": 1}, "weak_separation"),
        ]
        for reviews, k, options, reason in cases:
            with self.subTest(reason=reason):
                cuts, _ = clustering.cluster_grid(reviews, [k], **options)
                self.assertEqual(cuts[k]["fallback_reason"], reason)
                np.testing.assert_array_equal(cuts[k]["labels"], np.zeros(len(reviews)))

    def test_review_chunk_normalization_and_zero_rejection(self):
        chunks = np.asarray([[1, 0], [0, 1], [0, 3]], dtype=np.float32)
        reviews = clustering.review_vectors(chunks, np.asarray([0, 2, 3], dtype=np.int64))
        np.testing.assert_allclose(reviews, [[2**-0.5, 2**-0.5], [0, 1]])
        with self.assertRaisesRegex(ValueError, "zero"):
            clustering.review_vectors(np.asarray([[1, 0], [-1, 0]], dtype=np.float32), np.asarray([0, 2], dtype=np.int64))


class ClusterCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        db = self.root / "input.db"
        with contextlib.closing(sqlite3.connect(db)) as conn:
            conn.execute("CREATE TABLE review_embeddings (recommendationid INTEGER PRIMARY KEY, embedding BLOB, appid INTEGER)")
            for index, vector in enumerate([[1., 0]]*5 + [[0.9, 0.1]]*5 + [[0., 1.]]*2):
                conn.execute("INSERT INTO review_embeddings VALUES (?, ?, ?)", (100+index, pickle.dumps([vector]), 10))
            conn.execute("INSERT INTO review_embeddings VALUES (200, ?, 20)", (pickle.dumps([[0., 1.]]),))
            conn.commit()
        self.extraction, self.baseline = self.root / "extraction", self.root / "baseline"
        with contextlib.redirect_stdout(io.StringIO()):
            run.extract(run.parse_args(["--db", str(db), "--output", str(self.extraction), "--appid", "10", "--appid", "20"]))
            pool.build_baselines(self.extraction, self.baseline)
        db.unlink()  # Clustering must require only the cached extraction.

    def build(self, name="clusters"):
        output = self.root / name
        args = cluster.parse_args(["--input", str(self.extraction), "--baseline", str(self.baseline),
                                   "--output", str(output), "--clusters", "2", "4", "--min-reviews", "5", "--min-cluster-size", "2"])
        with contextlib.redirect_stdout(io.StringIO()):
            cluster.build_clusters(args)
        return output, json.loads((output / "manifest.json").read_text())

    def test_cached_memberships_counts_means_and_alpha1_match_baseline(self):
        output, manifest = self.build()
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(len(manifest["methods"]), 8)
        np.testing.assert_equal((output/"cohort.json").read_bytes(), (self.extraction/"cohort.json").read_bytes())
        self.assertEqual(manifest["games"][0]["cuts"]["2"]["cluster_count"], 2)
        self.assertEqual(manifest["games"][1]["cuts"]["2"]["fallback_reason"], "sparse_reviews")
        with np.load(self.baseline / "equal_review_mean.npz") as baseline:
            for k in (2, 4):
                with np.load(output / f"vectors/{clustering.method_name(k, 1, 'average-linkage')}.npz", allow_pickle=False) as cache:
                    np.testing.assert_array_equal(cache["appids"], baseline["appids"])
                    np.testing.assert_allclose(cache["vectors"], baseline["vectors"], atol=1e-7)
            with np.load(output / f"vectors/{clustering.method_name(2, .5, 'average-linkage')}.npz") as cache:
                self.assertGreater(cache["vectors"][0][1], baseline["vectors"][0][1])
                np.testing.assert_allclose(cache["vectors"][1], baseline["vectors"][1], atol=1e-7)
        cut = manifest["games"][0]["cuts"]["2"]
        with np.load(output/cut["file"], allow_pickle=False) as cache:
            self.assertEqual(cache["means"].dtype, np.float64)
            np.testing.assert_array_equal(cache["counts"], np.bincount(cache["labels"]))
            self.assertEqual(cache["counts"].sum(), 12)
            self.assertLess(np.linalg.norm(cache["means"][0]), 1)
        for game in manifest["games"]:
            self.assertEqual(game["review_file_sha256"], run.sha256_file(output/game["review_file"]))
            for cut in game["cuts"].values():
                self.assertEqual(cut["file_sha256"], run.sha256_file(output/cut["file"]))
        with self.assertRaises(FileExistsError):
            self.build()

    def test_tampered_source_cache_leaves_failed_manifest(self):
        with (self.extraction/"embeddings/10.npz").open("ab") as file:
            file.write(b"changed")
        with self.assertRaisesRegex(ValueError, "App 10.*checksum"):
            self.build()
        manifest = json.loads((self.root/"clusters/manifest.json").read_text())
        self.assertEqual(manifest["status"], "failed")

    def test_mixture_impact_uses_caches_and_preserves_control_and_fallback(self):
        clusters, _ = self.build()
        output = self.root / 'impact'
        args = mixture_impact.parse_args(['--input', str(self.baseline), '--input', str(clusters), '--output', str(output)])
        with contextlib.redirect_stdout(io.StringIO()):
            mixture_impact.build_impact(args)
        manifest = json.loads((output / 'manifest.json').read_text())
        payload = json.loads((output / 'metrics.json').read_text())
        self.assertEqual(manifest['status'], 'complete')
        self.assertEqual(payload['candidate_count'], 2)
        method = payload['methods'][clustering.method_name(2, .5, 'average-linkage')]
        self.assertEqual(method['scopes']['retained_subdivisions']['game_count'], 1)
        self.assertEqual(method['scopes']['mean_fallback']['changed_vector_count'], 0)
        self.assertEqual(method['scopes']['all']['10']['mean_overlap'], 1)
        self.assertEqual(method['retention']['min_reviews'], 5)
        for entry in payload['methods'].values():
            if entry['alpha'] == 1:
                self.assertEqual(entry['scopes']['all']['changed_vector_count'], 0)
                self.assertEqual(entry['scopes']['all']['20']['membership_or_rank_changed'], 0)
        for filename, digest in manifest['files'].items():
            self.assertEqual(run.sha256_file(output / filename), digest)
        with self.assertRaises(FileExistsError):
            mixture_impact.build_impact(args)

    def test_invalid_parameters_are_rejected(self):
        for options in (["--alphas", "nan"], ["--alphas", "-0.5"], ["--clusters", "1"], ["--min-silhouette", "2"]):
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cluster.parse_args(["--input", str(self.extraction), *options])


if __name__ == "__main__":
    unittest.main()
