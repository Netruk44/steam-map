import argparse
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
import geometry_analysis as analysis
import run


class GeometryTests(unittest.TestCase):
    def test_shared_direction_can_coexist_with_centered_variation(self):
        theta = np.arange(8)*2*np.pi/8
        x = np.column_stack([np.full(8, np.sqrt(.99)), .1*np.cos(theta), .1*np.sin(theta)])
        metrics, arrays = analysis.geometry(x)
        self.assertAlmostEqual(metrics["shared_mean_energy_fraction"], .99)
        self.assertGreater(metrics["pairwise_cosine"]["median"], .98)
        self.assertAlmostEqual(metrics["centered_pca"]["participation_ratio"], 2)
        self.assertEqual(metrics["centered_pca"]["numerical_rank"], 2)
        self.assertEqual(metrics["centered_pca"]["components_for_variance"]["90"], 2)
        self.assertAlmostEqual(arrays["explained_variance"].sum(), 1)

    def test_collapsed_embeddings_are_detected_without_inventing_variance(self):
        metrics, arrays = analysis.geometry(np.ones((5, 3)))
        self.assertEqual(metrics["unique_vectors"], 1)
        self.assertEqual(metrics["centered_pca"]["numerical_rank"], 0)
        self.assertEqual(metrics["centered_pca"]["participation_ratio"], 0)
        self.assertAlmostEqual(metrics["pairwise_cosine"]["median"], 1)
        residual = analysis.residual_diagnostic(arrays["vectors"], np.zeros(5, dtype=np.int64), arrays["distances"])
        self.assertFalse(residual["available"])

    def test_separation_and_correlations_are_well_defined(self):
        metrics, arrays = analysis.geometry(np.asarray([[1., 0]]*3+[[0., 1]]*2))
        result = analysis.separation(arrays["distances"], np.asarray([0,0,0,1,1]))
        self.assertEqual(result["mean_silhouette"], 1)
        self.assertEqual(result["between_group_cosine"]["mean"], 0)
        self.assertIsNone(analysis.correlation([1,1,1], [2,3,4]))
        self.assertEqual(analysis.correlation([1,2,3], [3,2,1]), -1)
        self.assertEqual(analysis.format_number(None), "undefined")

    def test_unit_scaling_does_not_change_cosine_metrics(self):
        x = np.asarray([[1.,0,0], [.9,.1,0], [0,1,0], [0,.9,.1]])
        left, _ = analysis.geometry(x)
        right, _ = analysis.geometry(x*np.asarray([3,2,7,5])[:,None])
        self.assertAlmostEqual(left["pairwise_cosine"]["mean"], right["pairwise_cosine"]["mean"])
        self.assertAlmostEqual(left["centered_pca"]["participation_ratio"], right["centered_pca"]["participation_ratio"])


class GeometryExportTests(unittest.TestCase):
    def test_small_run_exports_plots_metrics_and_review_audit(self):
        try:
            import matplotlib
        except ImportError:
            self.skipTest("Plot export test requires the optional analysis environment")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            db = root / "input.db"
            with contextlib.closing(sqlite3.connect(db)) as conn:
                conn.executescript("""
                    CREATE TABLE review_embeddings (recommendationid INTEGER PRIMARY KEY, embedding BLOB, appid INTEGER);
                    CREATE TABLE appreviews (recommendationid INTEGER PRIMARY KEY, appid INTEGER, review TEXT, datajson TEXT);
                    CREATE TABLE appdetails (appid INTEGER PRIMARY KEY, datajson TEXT);
                """)
                for appid in (10,20):
                    for index, vector in enumerate([[1.,0,0]]*3+[[.9,.1,0]]*3+[[0,1,.1]]*2):
                        review_id=appid*10+index
                        conn.execute("INSERT INTO review_embeddings VALUES (?,?,?)", (review_id,pickle.dumps([vector]),appid))
                        conn.execute("INSERT INTO appreviews VALUES (?,?,?,?)", (review_id,appid,"review "*(index+1),json.dumps({"voted_up":index%2==0})))
                    conn.execute("INSERT INTO appdetails VALUES (?,?)", (appid,json.dumps({"name":f"Title {appid}"})))
                conn.commit()
            with contextlib.redirect_stdout(io.StringIO()):
                extraction, clusters=root/"extraction", root/"clusters"
                run.extract(run.parse_args(["--db",str(db),"--output",str(extraction),"--appid","10","--appid","20"]))
                cluster.build_clusters(cluster.parse_args(["--input",str(extraction),"--output",str(clusters),"--clusters","2","--min-reviews","3","--min-cluster-size","1"]))
                args=argparse.Namespace(input=clusters,target_appid=10,compare_appid=[20],matched_reviews=6,null_repeats=5,seed=42,db=None,output=root/"geometry",immutable=False)
                output=analysis.build_analysis(args)
            manifest=json.loads((output/"manifest.json").read_text())
            self.assertEqual(manifest["status"],"complete")
            metrics=json.loads((output/"metrics.json").read_text())
            self.assertEqual(len(metrics["games"]),2)
            self.assertEqual(metrics["games"][0]["full"]["review_count"],8)
            for filename,digest in manifest["files"].items():
                self.assertEqual(run.sha256_file(output/filename),digest)
            self.assertTrue((output/"target-geometry.png").read_bytes().startswith(b"\x89PNG"))
            self.assertTrue((output/"comparison-games.svg").is_file())
            with np.load(output/"target-geometry.npz",allow_pickle=False) as cache:
                self.assertEqual(cache["cosine_distances"].shape,(8,8))


if __name__=="__main__":
    unittest.main()
