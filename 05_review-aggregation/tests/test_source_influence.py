import contextlib
import io
import json
from pathlib import Path
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_source_influence as analysis
import neighbors
import run
import test_review_pages as page_fixtures


class SourceInfluenceTests(unittest.TestCase):
    def test_deletions_equal_explicit_repooling_and_concentration(self):
        vectors = neighbors.unit_vectors([[1, 0, 1], [0, 1, 1], [1, 1, 0]])
        result = analysis.weighted_analysis(vectors, [8, 1, 1])
        self.assertAlmostEqual(result['concentration']['largest_share'], .8)
        self.assertAlmostEqual(result['concentration']['effective_weight_count'], 1/.66)
        for index in range(3):
            remaining = np.array([8., 1., 1.]); remaining[index] = 0
            explicit = np.sum(vectors * remaining[:, None], axis=0)
            explicit /= np.linalg.norm(explicit)
            np.testing.assert_allclose(result['deleted_vectors'][index], explicit, atol=1e-14)
            self.assertAlmostEqual(result['angles'][index], np.degrees(np.arccos(np.clip(np.sum(explicit*result['vector']), -1, 1))))

    def test_cap_is_per_source_and_empty_text_retains_equal_vote(self):
        weights = analysis.weights_for([0, 10, 5000], 256)
        np.testing.assert_array_equal(weights['Equal review'], [1, 1, 1])
        np.testing.assert_array_equal(weights['Capped text tokens'], [0, 10, 256])
        result = analysis.weighted_analysis([[1,0],[0,1],[1,1]], weights['Text tokens'])
        np.testing.assert_allclose(result['deleted_vectors'][0], result['vector'])
        self.assertAlmostEqual(result['angles'][0], 0, places=12)

    def test_undefined_deletions_and_invalid_weights(self):
        result = analysis.weighted_analysis([[1,0]], [1])
        self.assertFalse(result['valid'][0])
        self.assertIsNone(analysis.deletion_record(result, 0, [123])['angle_degrees'])
        result = analysis.weighted_analysis([[1,0],[-1,0],[0,1]], [1,1,1])
        self.assertFalse(result['valid'][2])
        for weights in ([0,0], [-1,2], [float('nan'),1]):
            with self.assertRaises(ValueError): analysis.weighted_analysis([[1,0],[0,1]], weights)
        for tokens in ([1.5], [-1], [float('inf')]):
            with self.assertRaises(ValueError): analysis.weights_for(tokens, 256)
        with self.assertRaises(ValueError): analysis.weights_for([1], 0)

    def test_neighbor_deletion_holds_candidates_fixed_and_excludes_self(self):
        appids = np.asarray([10,20,30,40], dtype=np.int64)
        candidates = np.asarray([[1.,0.],[0.,1.],[0.,1.],[-1.,0.]])
        rows = analysis.ranked(appids, candidates, np.asarray([0.,1.]), 10)
        self.assertEqual([row['appid'] for row in rows], [20,30,40])
        np.testing.assert_array_equal(candidates[0], [1,0])

    def fixture(self):
        fixture = page_fixtures.PageExperimentTests(methodName='runTest')
        fixture.setUp(); self.addCleanup(fixture.doCleanups)
        args = types.SimpleNamespace(input=fixture.baseline, output=fixture.root/'influence', token_cap=256)
        return fixture, args

    def test_cached_export_hashes_evidence_and_game_vectors(self):
        fixture, args = self.fixture()
        source_files = {p: run.sha256_file(p) for p in fixture.baseline.rglob('*') if p.is_file()}
        db_hash = run.sha256_file(fixture.db)
        with contextlib.redirect_stdout(io.StringIO()): output = analysis.analyze(args)
        manifest = json.loads((output/'manifest.json').read_text())
        self.assertEqual(manifest['status'], 'complete')
        for name, checksum in manifest['files'].items(): self.assertEqual(run.sha256_file(output/name), checksum)
        self.assertEqual(run.sha256_file(fixture.db), db_hash)
        for path, checksum in source_files.items(): self.assertEqual(run.sha256_file(path), checksum)
        metrics = json.loads((output/'metrics.json').read_text())
        self.assertEqual(metrics['review_count'], 12)
        self.assertIsNone(metrics['games'][0]['methods']['Equal review']['remove_most_token_heavy']['top3'])
        self.assertIn('&lt;script&gt;', (output/'index.html').read_text())
        with np.load(output/'game-vectors.npz', allow_pickle=False) as cache:
            self.assertEqual(cache['vectors'].shape, (3,1,3))
            self.assertTrue(cache['deletion_valid'].all())
        with self.assertRaises(FileExistsError): analysis.analyze(args)

    def test_rejects_cache_and_source_membership_drift(self):
        fixture, args = self.fixture()
        source = json.loads((fixture.baseline/'manifest.json').read_text())
        snapshot_file = fixture.baseline/source['generation_sources']['file']
        snapshot = json.loads(snapshot_file.read_text())
        snapshot['games']['10']['reviews'][0]['review_id'] = 999
        run.write_json(snapshot_file, snapshot)
        with self.assertRaisesRegex(ValueError, 'checksum'): analysis.analyze(args)
        source['generation_sources']['file_sha256'] = run.sha256_file(snapshot_file)
        run.write_json(fixture.baseline/'manifest.json', source)
        with self.assertRaisesRegex(ValueError, 'membership'): analysis.analyze(args)
        self.assertEqual(json.loads((args.output/'manifest.json').read_text())['status'], 'failed')


if __name__ == '__main__': unittest.main()
