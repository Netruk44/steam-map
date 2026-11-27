"""Exercise template selection and resets against an isolated processing DB."""
import argparse
from contextlib import closing, redirect_stderr
from io import StringIO
import json
import unittest
from unittest.mock import patch

import numpy as np

import test_direct_pipeline as fixtures
import embed
from common import connect, digest, meta, put
import pack
from shared.store_embeddings import TEMPLATE, ensure_store_schema


class EmbeddingTemplateTests(unittest.TestCase):
    setUp = fixtures.DirectPipelineTests.setUp
    tearDown = fixtures.DirectPipelineTests.tearDown

    def seed(self):
        self.recipe = json.loads((self.work / 'assets/config/embedding.json').read_text())
        self.packing = {'version': 1, 'ordering': 'shuffle', 'target_tokens': 512, 'seed': 0}
        self.review = {'version': 1, 'device': 'cpu', 'packing': self.packing, 'recipe': self.recipe}
        self.store = {'version': 1, 'device': 'cpu', 'recipe': {**self.recipe, 'template_text': TEMPLATE},
                      'source': 'detailed_description, then about_the_game, then short_description; HTML text; whitespace normalized'}
        self.body = 'Nice puzzles.'
        document = self.recipe['template_text'].replace('{content}', self.body)
        self.old_sha = digest(document)
        self.vector = np.array([1., 0.], dtype='<f4').tobytes()
        with closing(connect(self.work)) as db:
            ensure_store_schema(db)
            for key, value in [('packing_config', self.packing), ('embedding_config', self.review),
                               ('store_embedding_config', self.store), ('pooling_config', {'embedding': self.review})]:
                put(db, key, value)
            db.execute('INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?)',
                       ('1:0', 1, 0, self.body, 3, len(document)+1, 0, '[]', self.old_sha))
            db.execute('INSERT INTO packed_games VALUES (?,?,?)', (1, 1, 1))
            db.executemany('INSERT INTO vectors VALUES (?,?,?,?)',
                           [(key, 2, self.vector, digest(self.vector)) for key in (self.old_sha, 'unused')])
            db.execute('INSERT INTO profiles VALUES (?,?,?,?)', (1, 2, self.vector, digest(self.vector)))
            db.execute('INSERT INTO profile_inputs VALUES (?,?,?,?,?)', (1, 'old', 1, 1, 3))
            db.execute('INSERT INTO store_vectors VALUES (?,?,?,?,?,?,?,?,?)',
                       (1, 'old', 'old', self.body, 3, 'old', 2, self.vector, digest(self.vector)))
            db.commit()

    def args(self):
        return argparse.Namespace(run=self.work, device='cpu', memory_gib=24,
            batch_size=1, max_batch_tokens=8192, lookahead=128, inference_process='in-process')

    def pack_args(self):
        return argparse.Namespace(run=self.work, target=512, seed=0, keep_unused_vectors=True)

    def test_review_confirmation_updates_packed_identity_and_restarts(self):
        self.seed()
        template = 'Puzzle impressions:\n{content}'
        path = self.root / 'review-template.txt'
        path.write_text(template)
        output = StringIO()
        model = fixtures.Tokenizer()
        model.get_provenance = lambda: {'model': 'fixture'}
        texts = []

        def encoder(batch, counts):
            self.assertEqual(counts, [len(text)+1 for text in batch])
            texts.extend(batch)
            return np.ones((len(batch), 2), dtype='<f4')

        encoder.multiple = 0
        with patch('page_template.TEMPLATE_PATH', path), \
             patch('page_template.sys.stdin.isatty', return_value=True), redirect_stderr(output):
            with patch('builtins.input', side_effect=['y', 'n']), patch.object(pack, 'tokenizer_model') as load:
                pack.run(self.pack_args())
                load.assert_not_called()
            with closing(connect(self.work)) as db:
                self.assertEqual(meta(db, 'embedding_config'), self.review)
                self.assertEqual(db.execute('SELECT count(*) FROM vectors').fetchone()[0], 2)
                self.assertEqual(db.execute('SELECT count(*) FROM profiles').fetchone()[0], 1)
            with patch('builtins.input', side_effect=['y', 'y']), \
                 patch.object(pack, 'tokenizer_model', return_value=(model, self.recipe)):
                pack.run(self.pack_args())
            with patch('builtins.input', side_effect=AssertionError('Stage 06 must not prompt')), \
                 patch.object(embed, 'load_encoder', return_value=(model, encoder)):
                embed.run(self.args())
        self.assertIn('remove 2 review page vectors', output.getvalue())
        self.assertEqual(texts, [template.replace('{content}', self.body)])
        with closing(connect(self.work)) as db:
            self.assertEqual(tuple(db.execute('SELECT body,document_sha,input_tokens FROM pages').fetchone()),
                             (self.body, digest(texts[0]), len(texts[0])+1))
            self.assertEqual([row[0] for row in db.execute('SELECT document_sha FROM vectors')], [digest(texts[0])])
            self.assertEqual(db.execute('SELECT count(*) FROM profiles').fetchone()[0], 0)
            self.assertEqual(db.execute('SELECT count(*) FROM profile_inputs').fetchone()[0], 0)
            self.assertIsNone(meta(db, 'pooling_config'))
            self.assertEqual(db.execute('SELECT vector FROM store_vectors').fetchone()[0], self.vector)
            db.execute('INSERT INTO segments VALUES (?,?,?,?,?)', ('2-20', '[]', 'accepted', 'fixture', '{}'))
            db.commit()
            pack.pack_games(db, self.work, model, 512, 0)
            page = db.execute('SELECT body,document_sha FROM pages WHERE appid=2').fetchone()
            self.assertEqual(page['document_sha'], digest(template.replace('{content}', page['body'])))

    def test_over_context_review_cannot_delete_vectors(self):
        self.seed()
        model = fixtures.Tokenizer()
        model.max_length = 16
        path = self.root / 'review-template.txt'
        path.write_text('Long: {content}')
        with patch('page_template.TEMPLATE_PATH', path), \
             patch('page_template.sys.stdin.isatty', return_value=True), \
             patch('builtins.input', side_effect=['y', 'y']), \
             patch.object(pack, 'tokenizer_model', return_value=(model, self.recipe)):
            with self.assertRaisesRegex(ValueError, 'old vectors retained'):
                pack.run(self.pack_args())
        with closing(connect(self.work)) as db:
            self.assertEqual(meta(db, 'embedding_config'), self.review)
            self.assertEqual(db.execute('SELECT count(*) FROM vectors').fetchone()[0], 2)
            self.assertEqual(db.execute('SELECT document_sha FROM pages').fetchone()[0], self.old_sha)

    def test_original_template_migrates_without_model_or_vector_changes(self):
        self.seed()
        with patch('builtins.input', side_effect=AssertionError('Matching template must not prompt')), \
             patch.object(pack, 'tokenizer_model', side_effect=AssertionError('No work')), \
             patch.object(embed, 'load_encoder', side_effect=AssertionError('No work')):
            pack.run(self.pack_args())
            embed.run(self.args())
        with closing(connect(self.work)) as db:
            self.assertEqual(meta(db, 'review_page_template'), self.recipe['template_text'])
            self.assertEqual(meta(db, 'embedding_config'), self.review)
            self.assertEqual(db.execute('SELECT count(*) FROM vectors').fetchone()[0], 2)
            self.assertEqual(db.execute('SELECT document_sha FROM pages').fetchone()[0], self.old_sha)
            self.assertEqual(db.execute('SELECT vector FROM profiles').fetchone()[0], self.vector)
