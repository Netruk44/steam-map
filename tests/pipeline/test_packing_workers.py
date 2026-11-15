"""Packing equivalence, worker isolation and durable interruption contracts."""
import test_paths
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import SCHEMA, QUARANTINE_SCHEMA, digest, dumps
from pack import pack_games
from packing_workers import TokenCounts, commit_game


class FakeTokenizer:
    def __init__(self):
        self.calls = 0

    def __call__(self, texts, **options):
        if options != {'add_special_tokens': options['add_special_tokens'],
                       'truncation': False, 'padding': False,
                       'return_attention_mask': False, 'return_token_type_ids': False}:
            raise AssertionError('Unexpected tokenization recipe')
        self.calls += 1
        return {'input_ids': [[0] * (len(s) + int(options['add_special_tokens'])) for s in texts]}


class FakeModel:
    max_length = 10000

    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self._tokenizer_lock = threading.Lock()

    def tokenize_content(self, text):
        return list(text)

    def count_document_tokens(self, text):
        return len(text) + 1


class PackingWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.run = Path(self.temp.name)
        (self.run/'assets/config').mkdir(parents=True)
        (self.run/'assets/vendor').mkdir()
        (self.run/'assets/config/embedding.json').write_text(json.dumps({'template_text':'\nGame Review:\n\n{content}'}))
        shutil.copy2(test_paths.ROOT/'shared/resources/pipeline-v1/vendor/paging_math.py', self.run/'assets/vendor/paging_math.py')
        self.db = sqlite3.connect(self.run/'pipeline.sqlite3')
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA+QUARANTINE_SCHEMA)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        text = '😀 操作很好。 Controls are good.\nPerformance is fine! Inventory is small.'
        self.offsets = [text.index('Controls'), text.index('Performance'), text.index('Inventory')]
        for app in range(1, 6):
            self.db.execute('INSERT INTO games VALUES (?,?,?,?,?)',(app,str(app),3,0,'{}'))
            for i in range(3):
                rid = f'{app}-{i}'
                self.db.execute('INSERT INTO reviews VALUES (?,?,?,?,?,?)',(rid,app,i,text,digest(text),None))
                self.db.execute('INSERT INTO segments VALUES (?,?,?,?,?)',(rid,dumps(self.offsets),'unresolved' if i==0 else 'accepted','test','{}'))
        self.db.commit()

    def tearDown(self):
        self.db.close()
        self.temp.cleanup()

    def rows(self):
        return [tuple(r) for r in self.db.execute('SELECT * FROM pages ORDER BY id')]

    def clear(self):
        self.db.execute('DELETE FROM pages')
        self.db.execute('DELETE FROM packed_games')
        self.db.commit()

    def test_scalar_batched_and_parallel_pages_are_identical(self):
        pack_games(self.db,self.run,FakeModel(),24,0,token_batch_size=1)
        original = self.rows()
        for workers in [1,2,4]:
            self.clear()
            stats=pack_games(self.db,self.run,FakeModel(),24,0,workers=workers,token_batch_size=8)
            self.assertEqual(self.rows(),original)
            self.assertEqual(stats['reviews'],15)
            # Cached games must never be retokenized, even after settings change.
            with patch.object(TokenCounts,'counts',side_effect=AssertionError('Retokenized cached game')):
                pack_games(self.db,self.run,FakeModel(),24,0,workers=workers,token_batch_size=1)
            self.assertEqual(self.rows(),original)

    def test_tokenizer_chunks_and_worker_state_are_private(self):
        counter=TokenCounts(FakeModel(),2)
        clone=counter.clone()
        self.assertIsNot(counter.model.tokenizer,clone.model.tokenizer)
        self.assertIsNot(counter.model._tokenizer_lock,clone.model._tokenizer_lock)
        self.assertEqual(counter.counts(['😀','你好','abc'],True),[1,2,3])
        self.assertEqual(counter.model.tokenizer.calls,2)
        self.assertEqual(clone.model.tokenizer.calls,0)
        self.assertEqual(clone.counts(['😀','你好'],False),[2,3])

    def test_interruption_preserves_completed_games_and_resumes(self):
        original_commit=commit_game
        calls=[]
        def interrupt(db, app, records, stats):
            if calls:
                raise KeyboardInterrupt()
            original_commit(db,app,records,stats)
            calls.append(app)
        with patch('pack.commit_game',side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                pack_games(self.db,self.run,FakeModel(),24,0,workers=2)
        self.assertEqual(self.db.execute('SELECT COUNT(*) FROM packed_games').fetchone()[0],1)
        saved=[tuple(r) for r in self.db.execute('SELECT * FROM pages WHERE appid=? ORDER BY id',(calls[0],))]
        pack_games(self.db,self.run,FakeModel(),24,0,workers=4,token_batch_size=2)
        self.assertEqual(self.db.execute('SELECT COUNT(*) FROM packed_games').fetchone()[0],5)
        self.assertEqual(saved,[tuple(r) for r in self.db.execute('SELECT * FROM pages WHERE appid=? ORDER BY id',(calls[0],))])

    def test_worker_validation_failure_can_resume_without_partial_game(self):
        self.db.execute('UPDATE segments SET offsets=? WHERE review_id=?',('[2,2]','3-0'))
        self.db.commit()
        with self.assertRaisesRegex(ValueError,'Invalid source offsets'):
            pack_games(self.db,self.run,FakeModel(),24,0,workers=2)
        self.assertEqual(self.db.execute('SELECT COUNT(*) FROM pages WHERE appid=3').fetchone()[0],0)
        self.assertEqual(self.db.execute('SELECT COUNT(*) FROM packed_games WHERE appid=3').fetchone()[0],0)
        self.db.execute('UPDATE segments SET offsets=? WHERE review_id=?',(dumps(self.offsets),'3-0'))
        self.db.commit()
        pack_games(self.db,self.run,FakeModel(),24,0,workers=2)
        self.assertEqual(self.db.execute('SELECT COUNT(*) FROM packed_games').fetchone()[0],5)

    def test_full_game_transaction_rolls_back_on_insert_error(self):
        self.db.execute("CREATE TRIGGER fail_second BEFORE INSERT ON pages WHEN NEW.number=1 BEGIN SELECT RAISE(ABORT,'injected failure'); END")
        self.db.commit()
        with self.assertRaisesRegex(sqlite3.IntegrityError,'injected failure'):
            pack_games(self.db,self.run,FakeModel(),24,0,workers=2)
        self.assertEqual(self.db.execute('SELECT COUNT(*) FROM pages').fetchone()[0],0)
        self.assertEqual(self.db.execute('SELECT COUNT(*) FROM packed_games').fetchone()[0],0)

    def test_hard_context_and_invalid_execution_settings(self):
        model=FakeModel()
        model.max_length=4
        with self.assertRaisesRegex(ValueError,'exceeds context'):
            pack_games(self.db,self.run,model,24,0,workers=2)
        self.assertEqual(self.rows(),[])
        for options in [{'workers':0},{'workers':9},{'token_batch_size':0}]:
            with self.assertRaises(ValueError):
                pack_games(self.db,self.run,FakeModel(),24,0,**options)


if __name__=='__main__':
    unittest.main()
