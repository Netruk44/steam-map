"""Synthetic fixtures only; no model weights or production dataset mutations."""
import test_paths
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import connect, digest, dumps, meta, put, selection_digest, stage, writer
from snapshot import snapshot
from segment import process
from pack import pack_games
from embed import embed_pages
from pool import pool_games
from fork_dataset import fork
from apply_overrides import apply


class Tokenizer:
    max_length = 10000
    def tokenize_content(self, text): return list(text)
    def count_document_tokens(self, text): return len(text) + 1


def fake_neighbors(values,n_neighbors,*args,**kwargs):
    # Tiny numeric stand-in for graph-construction plumbing, not ANN accuracy.
    indices=np.tile(np.arange(n_neighbors,dtype=np.int32),(len(values),1))
    return indices,np.zeros_like(indices,dtype=np.float32),None


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source, self.run = self.root / 'source.db', self.root / 'run'
        db = sqlite3.connect(self.source)
        db.executescript('CREATE TABLE gamelist(appid INTEGER PRIMARY KEY,name TEXT); CREATE TABLE appreviews(recommendationid INTEGER PRIMARY KEY,appid INTEGER,review TEXT); CREATE TABLE appdetails(appid INTEGER PRIMARY KEY,datajson TEXT);')
        for app in range(1, 7):
            db.execute('INSERT INTO gamelist VALUES (?,?)', (app, f'Game {app}'))
            db.execute('INSERT INTO appdetails VALUES (?,?)', (app, '{"type":"game"}'))
            for review in range(2):
                # Repeated text is deliberately retained across distinct source IDs.
                text = '😀 I like the controls. The soundtrack is lovely. Performance is fine. The story is engaging. Co-op works. Inventory is small. Travel is slow. The art looks good. '
                db.execute('INSERT INTO appreviews VALUES (?,?,?)', (app * 10 + review, app, text))
        db.execute('INSERT INTO gamelist VALUES (99,"No reviews")')
        db.execute('INSERT INTO appdetails VALUES (99,\'{"type":"game"}\')')
        db.execute('INSERT INTO appreviews VALUES (999,1,"   ")')
        db.commit()
        db.close()
        self.source_sha = hashlib.sha256(self.source.read_bytes()).hexdigest()
        snapshot(self.source, self.run)
        self.args = argparse.Namespace(target_mode='global', retries=2, relative_tolerance=.75,
                                       absolute_tolerance=2, save_traces=False, retry_errors=False)

    def tearDown(self):
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), self.source_sha)
        self.temp.cleanup()

    def generate(self, case, temperature, seed, trace=False):
        sys.path.insert(0, str(self.run / 'assets/vendor'))
        from llm_constraints import candidates
        cuts = [p['offset'] for p in candidates(case['text'], 'punctuation-lines')]
        return {'offsets': cuts if temperature == 0 else cuts[1:3], 'seconds': .1, 'status': 'complete'}

    def segment(self, db):
        with stage(db, self.run, 'segmentation'):
            process(db, self.run, self.generate, self.args)

    def test_source_preservation_dedup_pooling_and_idempotent_resume(self):
        with connect(self.run) as db:
            self.assertEqual(meta(db, 'snapshot')['reviews'], 12)
            self.assertEqual(meta(db, 'snapshot')['blank_reviews'], 1)
            self.segment(db)
            self.assertEqual(dict(db.execute('SELECT outcome,COUNT(*) FROM segments GROUP BY outcome')), {'accepted': 12})
            with stage(db, self.run, 'packing'):
                pack_games(db, self.run, Tokenizer(), 16, 0)
            first_pages = [tuple(r) for r in db.execute('SELECT * FROM pages ORDER BY id')]
            pack_games(db, self.run, Tokenizer(), 16, 0)
            self.assertEqual(first_pages, [tuple(r) for r in db.execute('SELECT * FROM pages ORDER BY id')])
            coverage = {}
            for p in db.execute('SELECT * FROM pages'):
                for m in json.loads(p['members']):
                    coverage.setdefault(m['case_id'], []).append((m['start'], m['end']))
            for r in db.execute('SELECT * FROM reviews'):
                spans = sorted(coverage[r['id']])
                self.assertEqual(spans[0][0], 0)
                self.assertEqual(spans[-1][1], len(r['text']))
                self.assertTrue(all(a[1] == b[0] for a,b in zip(spans,spans[1:])))
            self.assertGreater(db.execute('SELECT COUNT(*) FROM pages WHERE oversize=1').fetchone()[0], 0)
            calls = []
            def encode(text):
                calls.append(text)
                return np.random.default_rng(int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)).normal(size=8)
            with stage(db, self.run, 'embedding'):
                embed_pages(db, self.run, encode)
            count = len(calls)
            embed_pages(db, self.run, encode)
            self.assertEqual(len(calls), count)
            self.assertLess(count, len(first_pages))
            with stage(db, self.run, 'pooling'):
                pool_games(db, self.run)
            for r in db.execute('SELECT vector FROM profiles'):
                self.assertAlmostEqual(np.linalg.norm(np.frombuffer(r[0], dtype='<f4')), 1., places=6)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM profiles').fetchone()[0], 6)

    def test_interrupted_review_reuses_completed_attempts(self):
        calls = []
        def interrupted(case, temp, seed, trace=False):
            calls.append(temp)
            if temp:
                raise KeyboardInterrupt()
            return self.generate(case, temp, seed, trace)
        with connect(self.run) as db:
            with self.assertRaises(KeyboardInterrupt), stage(db, self.run, 'segmentation'):
                process(db, self.run, interrupted, self.args)
            self.assertEqual(meta(db, 'segmentation_status'), 'interrupted')
            self.assertEqual(db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0], 1)
            def resumed(case, temp, seed, trace=False):
                calls.append(temp)
                return self.generate(case, temp, seed, trace)
            with stage(db, self.run, 'segmentation'):
                process(db, self.run, resumed, self.args)
            self.assertEqual(calls.count(0), 12)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM segments').fetchone()[0], 12)

    def test_27b_pass_and_manual_override_preserve_history(self):
        with connect(self.run) as db:
            row = db.execute('SELECT id FROM reviews ORDER BY id LIMIT 1').fetchone()[0]
            def stubborn(case, temp, seed, trace=False):
                return self.generate(case, 0 if case['id'] == row else temp, seed, trace)
            with stage(db,self.run,'segmentation'):
                process(db,self.run,stubborn,self.args)
            self.assertEqual(db.execute('SELECT outcome FROM segments WHERE review_id=?',(row,)).fetchone()[0], 'unresolved')
            def teacher(case, temp, seed, trace=False):
                return self.generate(case, .7, 0)
            process(db, self.run, teacher, self.args, second_pass=True)
            self.assertEqual(db.execute('SELECT outcome FROM segments WHERE review_id=?',(row,)).fetchone()[0], 'accepted')
            self.assertEqual(db.execute('SELECT selected FROM segments WHERE review_id=?',(row,)).fetchone()[0], '27b:greedy')
            self.assertEqual(db.execute('SELECT COUNT(*) FROM resolved').fetchone()[0], 1)
        override = self.root/'override.jsonl'
        override.write_text(dumps({'id':row,'offsets':[],'reason':'Explicit human judgment for fixture'})+'\n')
        apply(self.run, override)
        with connect(self.run) as db:
            self.assertTrue(db.execute('SELECT selected FROM segments WHERE review_id=?',(row,)).fetchone()[0].startswith('manual:'))
        apply(self.run, override)  # An identical explicit decision is safe and idempotent geometrically.
        child = self.root/'fork'
        fork(self.run, child)
        with connect(child) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0], 12)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM segments').fetchone()[0], 12)
            self.assertIsNone(meta(db, 'packing_config'))
            self.assertEqual(db.execute('SELECT COUNT(*) FROM vectors').fetchone()[0], 0)

    def test_single_writer_lock(self):
        with writer(self.run), self.assertRaisesRegex(RuntimeError, 'Another stage'):
            with writer(self.run):
                pass

    def test_no_candidates_skip_inference_and_bad_source_hash_is_flagged(self):
        with connect(self.run) as db:
            ids = [r[0] for r in db.execute('SELECT id FROM reviews ORDER BY id LIMIT 2')]
            db.execute('UPDATE reviews SET text=?,sha=? WHERE id=?', ('👍', digest('👍'), ids[0]))
            db.execute('UPDATE reviews SET text="changed source" WHERE id=?', (ids[1],))
            db.commit()
            def generate(case, temp, seed, trace=False):
                self.assertNotEqual(case['id'], ids[0])
                return self.generate(case, temp, seed, trace)
            process(db, self.run, generate, self.args)
            row = json.loads(db.execute('SELECT data FROM attempts WHERE review_id=?',(ids[0],)).fetchone()[0])
            self.assertIn('No candidate boundaries', row['derivation'])
            self.assertEqual(db.execute('SELECT outcome FROM segments WHERE review_id=?',(ids[1],)).fetchone()[0], 'failed')

    def test_embedding_interruption_reuses_committed_vectors(self):
        with connect(self.run) as db:
            self.segment(db)
            pack_games(db, self.run, Tokenizer(), 16, 0)
            calls = []
            def interrupted(text):
                calls.append(text)
                if len(calls) == 2:
                    raise KeyboardInterrupt()
                return np.arange(1,9)
            with self.assertRaises(KeyboardInterrupt), stage(db,self.run,'embedding'):
                embed_pages(db,self.run,interrupted)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM vectors').fetchone()[0],1)
            first = calls[0]
            def resume(text):
                calls.append(text)
                return np.arange(1,9)
            with stage(db,self.run,'embedding'):
                embed_pages(db,self.run,resume)
            self.assertEqual(calls.count(first),1)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM vectors').fetchone()[0],3)

    def test_export_refuses_unrelated_output_directory(self):
        from export_map import export
        out = self.root / 'existing-site'
        out.mkdir()
        (out / 'index.html').write_text('keep this')
        with self.assertRaisesRegex(ValueError, 'unrelated files'):
            export(argparse.Namespace(run=self.run, output=out))
        self.assertEqual((out/'index.html').read_text(), 'keep this')

    def test_retry_failure_retains_valid_greedy_source_partition(self):
        def retry_error(case, temp, seed, trace=False):
            if temp:
                raise ValueError('Injected retry failure')
            return self.generate(case, temp, seed, trace)
        with connect(self.run) as db:
            with stage(db,self.run,'segmentation'):
                process(db,self.run,retry_error,self.args)
            self.assertEqual(dict(db.execute('SELECT outcome,COUNT(*) FROM segments GROUP BY outcome')), {'unresolved':12})
            for r in db.execute('SELECT s.offsets,a.data FROM segments s JOIN attempts a ON a.review_id=s.review_id AND a.name="greedy"'):
                self.assertEqual(json.loads(r['offsets']),json.loads(r['data'])['offsets'])


if __name__ == '__main__':
    unittest.main()
