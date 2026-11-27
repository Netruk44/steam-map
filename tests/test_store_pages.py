"""Store pages reuse exact legacy vectors and flow through the normal stages."""
from contextlib import closing
import argparse
import json
import sqlite3
import unittest
from unittest.mock import patch

import numpy as np

import test_direct_pipeline as fixtures
import embed
import pack
import pool
import store_paging
from common import connect, digest, meta, put
from map_embeddings import snapshot_profiles
from shared.store_embeddings import TEMPLATE, ensure_store_schema, recipe_sha


class StoreTokenizer(fixtures.Tokenizer):
    max_length = 52

    def get_provenance(self):
        return {'fixture': 'store-tokenizer'}


class StorePagesTest(unittest.TestCase):
    setUp = fixtures.DirectPipelineTests.setUp
    tearDown = fixtures.DirectPipelineTests.tearDown

    def prepare(self):
        self.short = 'Short store description.'
        self.long = 'A paragraph. Another sentence.\n' + '文' * 84
        self.model = StoreTokenizer()
        asset = self.work / 'assets/config/embedding.json'
        self.recipe = json.loads(asset.read_text())
        config = {'version': 1, 'device': 'cpu', 'recipe': {**self.recipe, 'template_text': TEMPLATE}}
        self.blob = np.array([1., 0.], dtype='<f4').tobytes()
        with closing(connect(self.work)) as db:
            ensure_store_schema(db)
            put(db, 'store_embedding_config', config)
            put(db, 'store_embedding_runtime', self.model.get_provenance())
            for appid, text in [(1, self.short), (2, self.long)]:
                db.execute('UPDATE appdetails SET datajson=? WHERE appid=?',
                           (json.dumps({'type':'game', 'detailed_description':text}), appid))
            document = TEMPLATE.replace('{content}', self.short)
            db.execute('INSERT INTO store_vectors VALUES(?,?,?,?,?,?,?,?,?)',
                       (1, digest(self.short), digest(document), self.short, self.model.count_document_tokens(document),
                        recipe_sha(config), 2, self.blob, digest(self.blob)))
            db.execute('INSERT INTO profiles VALUES(?,?,?,?)', (1, 2, self.blob, digest(self.blob)))
            db.commit()
        self.pack_args = argparse.Namespace(run=self.work, source='store', workers=1)
        self.embed_args = argparse.Namespace(run=self.work, device='cpu', memory_gib=24, batch_size=2)

    def pack_store(self):
        with patch.object(pack, 'tokenizer_model', return_value=(self.model, self.recipe)):
            pack.run(self.pack_args)

    def test_incremental_store_pipeline_reuses_and_exports_legacy_vector(self):
        self.prepare()
        self.pack_store()
        with closing(connect(self.work)) as db:
            self.assertEqual(meta(db, 'store_packing_counts')['reused_vectors'], 1)
            rows = db.execute('SELECT body,input_tokens FROM store_pages WHERE appid=2 ORDER BY number').fetchall()
            self.assertGreater(len(rows), 1)
            self.assertEqual(''.join(row['body'] for row in rows), self.long)
            self.assertTrue(all(row['input_tokens'] <= self.model.max_length for row in rows))
            self.assertEqual(db.execute('SELECT vector FROM store_page_vectors').fetchone()[0], self.blob)

        texts = []
        def encode(batch, counts):
            texts.extend(batch)
            self.assertEqual(counts, [self.model.count_document_tokens(text) for text in batch])
            return np.array([[0., 1.] if '文' in text else [1., 0.] for text in batch], dtype='<f4')
        encode.multiple = 0
        with patch.object(embed, 'load_encoder', return_value=(self.model, encode)):
            embed.run(self.embed_args, source='store')
        self.assertNotIn(TEMPLATE.replace('{content}', self.short), texts)
        self.assertGreater(len(texts), 1)
        with patch.object(embed, 'load_encoder', side_effect=AssertionError('No pending pages')):
            embed.run(self.embed_args, source='store')
        pool.run(argparse.Namespace(run=self.work, source='store'))
        definition = {'id':'store', 'label':'Store', 'review_weight':0, 'store_weight':1}
        with closing(connect(self.work)) as db:
            self.assertEqual(db.execute('SELECT vector FROM store_profiles WHERE appid=1').fetchone()[0], self.blob)
            expected = np.array([sum(len(row['body']) for row in rows if '文' not in row['body']),
                                 sum(len(row['body']) for row in rows if '文' in row['body'])], dtype=float)
            pooled = db.execute('SELECT vector FROM store_profiles WHERE appid=2').fetchone()[0]
            np.testing.assert_allclose(np.frombuffer(pooled, dtype='<f4'), expected / np.linalg.norm(expected))
            self.assertEqual(tuple(db.execute('SELECT embedded_pages,total_pages FROM store_profile_inputs WHERE appid=2').fetchone()),
                             (len(rows), len(rows)))
            self.assertEqual(snapshot_profiles(db, definition, self.root)['appids'], [1, 2])
        with closing(sqlite3.connect(self.path)) as db:
            db.execute('UPDATE appdetails SET datajson=? WHERE appid=2', ('{"type":"game","short_description":"Changed"}',))
            db.commit()
        with closing(connect(self.work)) as db:
            self.assertEqual(snapshot_profiles(db, definition, self.root)['appids'], [1])
        self.pack_store()
        with closing(connect(self.work)) as db:
            self.assertEqual(db.execute('SELECT body FROM store_pages WHERE appid=2').fetchone()[0], 'Changed')
            self.assertEqual(db.execute('SELECT count(*) FROM store_page_vectors').fetchone()[0], 1)
            self.assertEqual(db.execute('SELECT vector FROM profiles WHERE appid=1').fetchone()[0], self.blob)

    def test_store_template_only_clears_store_vectors_after_confirmation(self):
        self.prepare()
        self.pack_store()
        path = self.root / 'store-template.txt'
        template = 'Store: {content}'
        path.write_text(template)
        with patch.object(store_paging, 'TEMPLATE_PATH', path), patch('page_template.sys.stdin.isatty', return_value=True):
            with patch('builtins.input', side_effect=['y', 'n']):
                self.pack_store()
            with closing(connect(self.work)) as db:
                self.assertEqual(meta(db, 'store_page_template'), TEMPLATE)
                self.assertEqual(db.execute('SELECT count(*) FROM store_page_vectors').fetchone()[0], 1)
            with patch('builtins.input', side_effect=['y', 'y']):
                self.pack_store()
        with closing(connect(self.work)) as db:
            self.assertEqual(meta(db, 'store_page_template'), template)
            self.assertEqual(db.execute('SELECT count(*) FROM store_page_vectors').fetchone()[0], 0)
            self.assertEqual(db.execute('SELECT count(*) FROM store_vectors').fetchone()[0], 0)
            self.assertEqual(db.execute('SELECT count(*) FROM profiles').fetchone()[0], 1)
