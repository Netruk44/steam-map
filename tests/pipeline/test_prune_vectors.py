"""Unused vector reclamation, concurrent references and durable bounded cleanup."""
import test_paths
import argparse
import json
import sqlite3
import unittest
from unittest.mock import patch

import test_pipeline as fixtures
from common import connect, digest, meta
from pack import run as run_pack
from prune_vectors import cleanup, delete_candidates


class PruneVectorTests(unittest.TestCase):
    setUp = fixtures.PipelineTests.setUp
    tearDown = fixtures.PipelineTests.tearDown

    def seed(self, count=3):
        with connect(self.run) as db:
            for i in range(count):
                blob = bytes([i + 1]) * 8
                db.execute('INSERT INTO vectors VALUES (?,?,?,?)',
                           (str(i), 2, blob, digest(blob)))
            db.commit()

    @staticmethod
    def reference(db, key, index=0):
        db.execute('INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?)',
                   ('1:' + str(index), 1, index, 'source', 1, 1, 0, '[]', key))

    def test_only_unreferenced_vectors_removed_shared_references_unchanged(self):
        self.seed()
        with connect(self.run) as db:
            self.reference(db, '1')
            self.reference(db, '1', 1)
            db.commit()
            before = [tuple(r) for r in db.execute('SELECT * FROM pages')]
            kept = tuple(db.execute('SELECT * FROM vectors WHERE document_sha="1"').fetchone())
        result = cleanup(self.run, batch_size=1)
        self.assertEqual(result['deleted_vectors'], 2)
        self.assertEqual(result['deleted_payload_bytes'], 16)
        with connect(self.run) as db:
            self.assertEqual([tuple(r) for r in db.execute('SELECT * FROM vectors')], [kept])
            self.assertEqual([tuple(r) for r in db.execute('SELECT * FROM pages')], before)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0], 12)
        self.assertEqual(cleanup(self.run)['deleted_vectors'], 0)

    def test_reference_added_after_candidate_selection_is_preserved(self):
        self.seed()
        def reference_then_delete(db, rows, counts, source):
            with connect(self.run) as other:
                self.reference(other, '0')
                other.commit()
            return delete_candidates(db, rows, counts, source)
        with patch('prune_vectors.delete_candidates', side_effect=reference_then_delete):
            result = cleanup(self.run)
        self.assertEqual(result['deleted_vectors'], 2)
        with connect(self.run) as db:
            self.assertEqual([r[0] for r in db.execute('SELECT document_sha FROM vectors')], ['0'])

    def test_interruption_keeps_committed_batches_and_rerun_resumes(self):
        self.seed()
        calls = []
        def interrupt(db, rows, counts, source):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt()
            return delete_candidates(db, rows, counts, source)
        with patch('prune_vectors.delete_candidates', side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                cleanup(self.run, batch_size=1)
        with connect(self.run) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM vectors').fetchone()[0], 2)
            self.assertEqual(meta(db, 'vector_cleanup_status'), 'interrupted')
            self.assertEqual(meta(db, 'vector_cleanup_counts')['deleted_vectors'], 1)
        progress = json.loads((self.run / 'vector_cleanup-progress.json').read_text())
        self.assertEqual(progress['status'], 'interrupted')
        self.assertEqual(progress['deleted_payload_bytes'], 8)
        self.assertEqual(cleanup(self.run)['deleted_vectors'], 2)

    def test_failed_batch_rolls_back_all_deletions(self):
        self.seed()
        with connect(self.run) as db:
            db.execute('''CREATE TRIGGER stop_delete BEFORE DELETE ON vectors
              WHEN OLD.document_sha='1' BEGIN SELECT RAISE(ABORT,'injected failure'); END''')
            db.commit()
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'injected failure'):
            cleanup(self.run)
        with connect(self.run) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM vectors').fetchone()[0], 3)
            self.assertEqual(meta(db, 'vector_cleanup_status'), 'failed')

    def test_normal_noop_pack_cleans_without_tokenizer_and_can_opt_out(self):
        self.seed()
        args = argparse.Namespace(run=self.run, target=512, seed=0, keep_unused_vectors=True)
        with patch('pack.tokenizer_model', side_effect=AssertionError('No tokenizer needed')):
            run_pack(args)
            with connect(self.run) as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM vectors').fetchone()[0], 3)
            args.keep_unused_vectors = False
            run_pack(args)
        with connect(self.run) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM vectors').fetchone()[0], 0)
            self.assertEqual(meta(db, 'vector_cleanup_counts')['deleted_payload_bytes'], 24)

    def test_failed_packing_does_not_start_cleanup(self):
        self.seed()
        with connect(self.run) as db:
            db.execute('INSERT INTO segments VALUES (?,?,?,?,?)', ('1-10', '[]', 'accepted', 'fixture', '{}'))
            db.commit()
        with patch('pack.tokenizer_model', side_effect=RuntimeError('injected tokenizer failure')):
            with self.assertRaisesRegex(RuntimeError, 'injected tokenizer failure'):
                run_pack(argparse.Namespace(run=self.run, target=512, seed=0))
        with connect(self.run) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM vectors').fetchone()[0], 3)
            self.assertIsNone(meta(db, 'vector_cleanup_status'))


if __name__ == '__main__':
    unittest.main()
