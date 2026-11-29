"""Representation math, freshness, resumed export and isolated store inference."""
from contextlib import closing, contextmanager
import argparse
import json
from pathlib import Path
import sqlite3
import sys
import tarfile
from threading import Event, get_ident
import unittest
from unittest.mock import patch

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
import test_direct_pipeline as fixtures
from common import connect, digest, meta, put
from embed_store import embed_descriptions
from export_map import export
from map_embeddings import combine, load_settings, REVIEW_ONLY
from shared.store_embeddings import TEMPLATE, description_text, ensure_store_schema, recipe_sha


class MapRepresentations(unittest.TestCase):
    setUp = fixtures.DirectPipelineTests.setUp
    tearDown = fixtures.DirectPipelineTests.tearDown

    def test_projection_batch_matches_standalone_bundle(self):
        from assemble_map import assemble
        args = self.seed()
        args.project_only = True
        args.snapshot_method = 'threaded'
        args.repulsion = 4.
        args.map_workers = 3
        args.threads_per_map = args.neighbor_threads = None
        description = 'A 3:1 blend.\n\nEmbedding model: Qwen3\nGame list updated.'
        args.settings.write_text(json.dumps({'version': 2, 'defaults': {'seeds': [3], 'neighbors': 8},
            'runs': [{'id': 'mixed', 'title': 'Mixed', 'description': description,
                      'review_weight': 3, 'store_weight': 1},
                     {'id': 'store', 'review_weight': 0, 'store_weight': 1, 'seeds': [4]},
                     {'id': 'mixed-wide', 'review_weight': 3, 'store_weight': 1,
                      'seeds': [5], 'repulsion': 8}]}))
        def project(profiles, seeds, **kwargs):
            if profiles.parent != (self.root / 'single').resolve():
                self.assertCountEqual(captured, ['mixed', 'store'])
                self.assertEqual(get_ident(), main_thread)
                projected.append(profiles.parent.name)
            for seed in seeds:
                yield seed, np.full((len(np.load(profiles)), 2), seed), {}
        from export_map import snapshot_profiles_many
        captured, projected = [], []
        main_thread = get_ident()

        def snapshot(db, targets, *options):
            if targets[0][1].parent == args.output.resolve() / 'work':
                captured.extend(output.name for _, output, *_ in targets)
            return snapshot_profiles_many(db, targets, *options)

        with patch('export_map.perspectives', side_effect=project), \
                patch('export_map.snapshot_profiles_many', side_effect=snapshot) as capture:
            export(args)
            self.assertEqual(capture.call_count, 1)
            self.assertEqual(projected, ['mixed', 'store', 'mixed-wide'])
            single = argparse.Namespace(**{**vars(args), 'settings': None, 'output': self.root / 'single',
                'id': 'mixed', 'title': 'Mixed', 'description': description,
                'review_weight': 3., 'store_weight': 1.,
                'seeds': [3], 'neighbors': 8})
            export(single)

        root = args.output
        batch = root / 'work/mixed'
        reused = root / 'work/mixed-wide'
        self.assertTrue(json.loads((reused / 'export-timings.json').read_text())['snapshot_reused'])
        self.assertEqual(json.loads((reused / 'export.json').read_text())['projection_config']['repulsion_strength'], 8)
        self.assertEqual((batch / 'profiles.npy').read_bytes(), (reused / 'profiles.npy').read_bytes())
        self.assertEqual((batch / 'profiles.npy').read_bytes(), (single.output / 'profiles.npy').read_bytes())
        self.assertFalse((batch / 'data').exists())
        self.assertEqual(list(root.rglob('coordinate-bundle.json')), [root / 'coordinate-bundle.json'])
        for shared in ('shared.json', 'filters/manifest.json', '1/1/1.json'):
            self.assertEqual((root / 'data' / shared).read_bytes(), (single.output / 'data' / shared).read_bytes())
        manifest = json.loads((root / 'coordinate-bundle.json').read_text())
        self.assertEqual([row['id'] for row in manifest['maps']], ['mixed-3', 'store-4', 'mixed-wide-5'])
        for row in manifest['maps']:
            self.assertEqual(row['data_root'], 'data')
            self.assertTrue((root / row['file']).is_file())
        self.assertEqual((root / manifest['maps'][0]['file']).read_bytes(),
                         (single.output / 'data/map-seed-3.json').read_bytes())

        config = self.root / 'site.json'
        config.write_text(json.dumps({'version': 1, 'bundles': [{'id': '2026', 'path': str(root)}]}))
        assemble(config, self.root / 'site')
        entries = {entry['id']: entry for entry in json.loads((self.root / 'site/datasets.json').read_text())['datasets']}
        self.assertEqual(entries['2026-mixed-3']['label'], 'Mixed [4 games]')
        self.assertEqual(entries['2026-store-4']['label'], 'Store descriptions · seed 4 [2 games]')
        self.assertEqual(entries['2026-mixed-3']['description'], description)
        self.assertNotIn('description', entries['2026-store-4'])
        self.assertIn('Review weight', entries['2026-store-4']['notes'])
        self.assertEqual(len({row['dataRoot'] for row in entries.values()}), 1)

    def test_batch_resumes_and_only_publishes_selected_runs(self):
        args = self.seed()
        args.project_only = True
        args.repulsion = 4.
        args.map_workers = 1
        args.threads_per_map = args.neighbor_threads = None
        args.settings.write_text(json.dumps({'version': 2,
            'runs': [{'id': 'first', 'seeds': [1]}, {'id': 'second', 'seeds': [2]}]}))

        def project(profiles, seeds, **kwargs):
            for seed in seeds:
                if seed == 2:
                    raise KeyboardInterrupt()
                yield seed, np.zeros((len(np.load(profiles)), 2)), {}

        with patch('export_map.perspectives', side_effect=project):
            with self.assertRaises(KeyboardInterrupt):
                export(args)
        root = args.output
        self.assertEqual(json.loads((root / 'export-progress.json').read_text())['status'], 'interrupted')
        self.assertFalse((root / 'coordinate-bundle.json').exists())
        first = root / 'data/maps/first/map-seed-1.json'
        original = first.stat().st_mtime_ns
        with patch('export_map.perspectives', side_effect=lambda profiles, seeds, **kwargs: (
                (seed, np.zeros((len(np.load(profiles)), 2)), {}) for seed in seeds)) as resume:
            export(args)
        self.assertEqual([call.args[1] for call in resume.call_args_list], [[], [2]])
        manifest = json.loads((root / 'coordinate-bundle.json').read_text())
        self.assertEqual([row['id'] for row in manifest['maps']], ['first-1', 'second-2'])

        args.datasets = ['first']
        with patch('export_map.perspectives', side_effect=project) as resume:
            export(args)
        self.assertEqual(resume.call_args.args[1], [])
        self.assertEqual(first.stat().st_mtime_ns, original)
        manifest = json.loads((root / 'coordinate-bundle.json').read_text())
        self.assertEqual([row['id'] for row in manifest['maps']], ['first-1'])

    def test_snapshot_interrupt_cancels_workers_and_cleans_pending_files(self):
        from export_map import prepare_batch_snapshots
        args = self.seed()
        args.output.mkdir()
        leaders = {(1, 0): args}
        started, cancelled = Event(), Event()

        def capture(run, jobs, *, stop, **options):
            (args.output / 'profiles.tmp.npy').touch()
            started.set()
            if stop.wait(timeout=5):
                cancelled.set()
            raise InterruptedError('worker stopped')

        def interrupt(futures):
            self.assertTrue(started.wait(timeout=5))
            raise KeyboardInterrupt()

        with patch('export_map.capture_snapshot_group', side_effect=capture), \
                patch('export_map.as_completed', side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                prepare_batch_snapshots(leaders, 1, 'threaded')
        self.assertTrue(cancelled.is_set())
        self.assertFalse((args.output / 'profiles.tmp.npy').exists())

    def test_min_dist_sweep_scans_and_hashes_one_profile_bank(self):
        from export_map import file_sha, snapshot_profiles_many

        args = self.seed()
        args.project_only = True
        args.repulsion = 4.
        args.map_workers = 1
        args.threads_per_map = args.neighbor_threads = None
        args.settings.write_text(json.dumps({'version': 2, 'defaults': {
            'review_weight': .8, 'store_weight': .2, 'require_both': True},
            'runs': [{'id': 'tight', 'min_dist': .01}, {'id': 'spread', 'min_dist': .5}]}))
        distances = []

        def project(profiles, seeds, *, min_dist, **kwargs):
            distances.append(min_dist)
            for seed in seeds:
                yield seed, np.full((len(np.load(profiles)), 2), min_dist), {}

        with patch('export_map.perspectives', side_effect=project), \
                patch('export_map.snapshot_profiles_many', wraps=snapshot_profiles_many) as scan, \
                patch('export_map.file_sha', wraps=file_sha) as hashes:
            export(args)
        self.assertEqual(scan.call_count, 1)
        self.assertEqual(len(scan.call_args.args[1]), 1)
        self.assertEqual(sum(call.args[0].name == 'profiles.npy' for call in hashes.call_args_list), 1)
        self.assertEqual(distances, [.01, .5])
        first, second = (args.output / 'work' / name for name in ('tight', 'spread'))
        for path in ('profiles.npy', 'excluded-games.json'):
            self.assertEqual((first / path).read_bytes(), (second / path).read_bytes())
        self.assertNotEqual((first / 'profiles.npy').stat().st_ino, (second / 'profiles.npy').stat().st_ino)

    def test_batch_checks_sources_once_and_shares_metadata_across_memberships(self):
        from export_map import app_detail, build_filters
        from map_embeddings import check_vectors

        args = self.seed()
        args.project_only = True
        args.repulsion = 4.
        args.map_workers = 1
        args.threads_per_map = args.neighbor_threads = None
        runs = [
            {'id': 'review', 'review_weight': 1, 'store_weight': 0},
            {'id': 'store', 'review_weight': 0, 'store_weight': 1},
            {'id': 'mixed', 'review_weight': 1, 'store_weight': 1, 'require_both': False},
            {'id': 'strict', 'review_weight': 1, 'store_weight': 1},
            {'id': 'strict-store-heavy', 'review_weight': 1, 'store_weight': 3},
        ]
        args.settings.write_text(json.dumps({'version': 2, 'defaults': {'require_both': True}, 'runs': runs}))
        def project(profiles, seeds, **kwargs):
            for seed in seeds:
                yield seed, np.zeros((len(np.load(profiles)), 2)), {}
        with patch('export_map.perspectives', side_effect=project), \
                patch('map_embeddings.check_vectors', wraps=check_vectors) as validate, \
                patch('export_map.app_detail', wraps=app_detail) as details, \
                patch('export_map.build_filters', wraps=build_filters) as filters:
            export(args)
        self.assertEqual(validate.call_count, 5)  # Three review vectors, two current store vectors.
        self.assertEqual(filters.call_count, 1)
        self.assertEqual(details.call_count, 4)
        expected = {'review': [1, 2, 6], 'store': [1, 3], 'mixed': [1, 2, 3, 6],
                    'strict': [1], 'strict-store-heavy': [1]}
        for name, membership in expected.items():
            data = args.output / 'data/maps' / name
            self.assertEqual(json.loads((data / 'map-seed-0.json').read_text())['appids'], membership)
        shared = json.loads((args.output / 'data/shared.json').read_text())
        self.assertEqual(set(shared), {'1', '2', '3', '6'})
        self.assertFalse(np.array_equal(np.load(args.output / 'work/strict/profiles.npy'),
                                        np.load(args.output / 'work/strict-store-heavy/profiles.npy')))

    def test_project_bundles_and_assemble_without_loading_projection(self):
        from assemble_map import assemble
        args = self.seed()
        args.project_only = True
        args.datasets = ['reviews', 'combined']

        def project(profiles, seeds, **kwargs):
            for seed in seeds:
                yield seed, np.zeros((len(np.load(profiles)), 2)), {}

        with patch('export_map.perspectives', side_effect=project):
            export(args)
        self.assertFalse((args.output / 'index.html').exists())
        bundle = json.loads((args.output / 'coordinate-bundle.json').read_text())
        maps = {entry['id']: entry for entry in bundle['maps']}
        self.assertNotEqual(maps['reviews-0']['data_root'], maps['combined-0']['data_root'])
        config = self.root / 'site.json'
        config.write_text(json.dumps({'version': 1, 'default': '2026-combined-0',
            'sections': [{'id': 'new', 'label': '2026'}, {'id': 'old', 'label': '2025'}],
            'bundles': [{'id': '2026', 'path': args.output.name, 'section': 'new',
                         'maps': {'combined-0': 'Combined'}},
                        {'id': '2025', 'path': args.output.name, 'section': 'old',
                         'maps': {'reviews-0': 'Reviews [999 games]'}}]}))
        site = self.root / 'site'
        archive = self.root / 'site.tar.gz'
        valid_config = config.read_text()
        config.write_text(valid_config.replace('2026-combined-0', 'combined-0'))
        with patch('assemble_map.coordinates', side_effect=AssertionError('Validation must precede data reads')):
            with self.assertRaisesRegex(ValueError, 'Unknown default.*2026-combined-0'):
                assemble(config, site)
            self.assertFalse(site.exists())
            config.write_text(valid_config)
            assemble(config, site, check_only=True)
        self.assertFalse(site.exists())
        with patch('export_map.perspectives', side_effect=AssertionError('Unexpected projection')):
            assemble(config, site, archive=archive)
            first_manifest = json.loads((site / 'datasets.json').read_text())
            combined = site / first_manifest['datasets'][0]['dataRoot']
            review = site / first_manifest['datasets'][1]['dataRoot']
            unchanged = combined / '2/2/2.json'
            changed = combined / '1/1/1.json'
            missing = combined / '6/6/6.json'
            previous_inode = unchanged.stat().st_ino
            changed_inode = changed.stat().st_ino
            review_inode = (review / '1/1/1.json').stat().st_ino
            config.write_text(valid_config.replace('"Combined"', '"New title"'))
            with patch('assemble_map.copy_metadata', side_effect=AssertionError('Viewer-only must skip metadata')):
                assemble(config, site)
            self.assertEqual(unchanged.stat().st_ino, previous_inode)
            self.assertEqual(json.loads((site / 'datasets.json').read_text())['datasets'][0]['label'],
                             'New title [4 games]')
            config.write_text(valid_config)
            missing.unlink()
            source = args.output / maps['combined-0']['data_root'] / '1/1/1.json'
            original = source.read_bytes()
            updated = json.loads(original)
            updated['price'] = 'Updated price'
            source.write_text(json.dumps(updated))
            fingerprint = source.parents[2] / 'game-details-fingerprint.json'
            fingerprint.write_text(json.dumps({'version': 1, 'sha256': digest(source.read_bytes())}))
            assemble(config, site)
            self.assertNotEqual(unchanged.stat().st_ino, previous_inode)
            self.assertEqual((review / '1/1/1.json').stat().st_ino, review_inode)
            self.assertNotEqual(changed.stat().st_ino, changed_inode)
            self.assertEqual(changed.read_bytes(), source.read_bytes())
            self.assertEqual((review / '1/1/1.json').read_bytes(), original)
            self.assertTrue(missing.is_file())
        manifest = json.loads((site / 'datasets.json').read_text())
        self.assertEqual(manifest['default'], '2026-combined-0')
        self.assertEqual([section['label'] for section in manifest['sections']], ['2026', '2025'])
        self.assertEqual([entry['section'] for entry in manifest['datasets']], ['new', 'old'])
        self.assertEqual([entry['label'] for entry in manifest['datasets']],
                         ['Combined [4 games]', 'Reviews [3 games]'])
        for entry in manifest['datasets']:
            map_id = entry['id'].split('-', 1)[1]
            self.assertEqual((site / entry['file']).read_bytes(),
                             (args.output / maps[map_id]['file']).read_bytes())
            self.assertTrue((site / entry['dataRoot'] / 'filters/manifest.json').exists())
        with tarfile.open(archive) as tar:
            self.assertIn('datasets.json', tar.getnames())
            self.assertFalse(any(name.endswith('.npy') for name in tar.getnames()))
        nested = json.loads(valid_config)
        for section, bundle in zip(nested['sections'], nested.pop('bundles')):
            bundle.pop('section')
            bundle['id'] = 'maps'
            section['bundles'] = [bundle]
        nested['default'] = 'new-maps-combined-0'
        config.write_text(json.dumps(nested))
        assemble(config, site)
        manifest = json.loads((site / 'datasets.json').read_text())
        self.assertEqual(manifest['default'], 'new-maps-combined-0')
        self.assertEqual([entry['id'] for entry in manifest['datasets']],
                         ['new-maps-combined-0', 'old-maps-reviews-0'])
        self.assertTrue(all(set(section) == {'id', 'label'} for section in manifest['sections']))

    def seed(self):
        recipe = json.loads((self.work / 'assets/config/embedding.json').read_text())
        store_recipe = {**recipe, 'template_text': TEMPLATE}
        self.config = {'recipe': store_recipe}
        with closing(connect(self.work)) as db:
            ensure_store_schema(db)
            put(db, 'embedding_config', {'recipe': recipe})
            put(db, 'store_embedding_config', self.config)
            for app in range(1, 7):
                db.execute('INSERT OR IGNORE INTO gamelist(appid,name) VALUES(?,?)', (app, f'Game {app}'))
                details = {'type': 'dlc' if app == 5 else 'game',
                           'detailed_description': '<p>Build <b>cities</b> &amp; roads.</p>',
                           'content_descriptors': {'ids': [3] if app == 4 else []}}
                db.execute('INSERT OR REPLACE INTO appdetails(appid,datajson) VALUES(?,?)', (app, json.dumps(details)))
                if app != 3:
                    value = np.array([3., 0., 0.], dtype='<f4').tobytes()
                    db.execute('INSERT INTO profiles VALUES(?,?,?,?)', (app, 3, value, digest(value)))
                if app != 2:
                    text = description_text(details)
                    vector = np.array([0., 2., 0.], dtype='<f4').tobytes()
                    db.execute('INSERT INTO store_vectors VALUES(?,?,?,?,?,?,?,?,?)',
                        (app, 'stale' if app == 6 else digest(text), digest(TEMPLATE.replace('{content}', text)),
                         text, 20, recipe_sha(self.config), 3, vector, digest(vector)))
            db.commit()
        self.settings = self.root / 'settings.json'
        self.settings.write_bytes((ROOT / '08_map-export/legacy-settings.json').read_bytes())
        return argparse.Namespace(run=self.work, output=self.root/'map', settings=self.settings,
            seeds=[0, 1], neighbors=10, min_dist=.01, epochs=10)

    def test_collection_weights_missing_sources_freshness_and_resume(self):
        args = self.seed()
        calls = []
        def project(profiles, seeds, **kwargs):
            if seeds:
                calls.append(str(profiles))
            values = np.load(profiles)
            for seed in seeds:
                yield seed, np.zeros((len(values), 2), dtype=np.float32), {'seed': seed}
        with patch('export_map.perspectives', side_effect=project):
            export(args)
            export(args)
        self.assertEqual(len(calls), 3)
        expected = {'reviews': [1,2,6], 'store': [1,3], 'combined': [1,2,3,6]}
        for name, ids in expected.items():
            data = json.loads((args.output/f'data/{name}/map-seed-0.json').read_text())
            self.assertEqual(data['appids'], ids)
        bank = np.load(args.output/'representations/combined/profiles.npy')
        np.testing.assert_allclose(bank[0], [2**-.5,2**-.5,0], atol=1e-7)
        np.testing.assert_array_equal(bank[1], [3.,0,0])  # Available review fallback preserves prior bytes.
        np.testing.assert_array_equal(bank[2], [0,1.,0])
        entries = json.loads((args.output/'manifest-entries.json').read_text())
        self.assertEqual(len(entries), 6)
        self.assertEqual(len(json.loads((args.output/'data/shared.json').read_text())), 4)
        self.assertEqual((args.output/'index.html').read_bytes(), (ROOT/'12_plotly-map/index.html').read_bytes())
        original = (args.output/'representations/reviews/data/map-seed-0.json').read_bytes()
        settings = json.loads(self.settings.read_text())
        settings['datasets'][2]['store_weight'] = .8
        self.settings.write_text(json.dumps(settings))
        with patch('export_map.perspectives', side_effect=project):
            export(args)
        self.assertEqual(len(calls), 4)  # Only the changed combined bank refits.
        self.assertEqual((args.output/'representations/reviews/data/map-seed-0.json').read_bytes(), original)
        self.assertEqual(len(list((args.output/'representations/combined/history').glob('*/export.json'))), 1)

    def test_custom_html_is_copied_without_replacement_and_selection_is_explicit(self):
        args = self.seed()
        args.datasets = ['store']
        args.index_html = self.root/'custom.html'
        args.index_html.write_text('<p>This is an embedding-based map CUSTOM</p>\n<p>The full dataset contains CUSTOM</p>')
        export(args)  # Two games, so no UMAP required.
        self.assertEqual((args.output/'index.html').read_bytes(), args.index_html.read_bytes())
        entries = json.loads((args.output/'manifest-entries.json').read_text())
        self.assertEqual({e['id'] for e in entries}, {'store-0','store-1'})

    def test_collection_bundle_contains_selected_maps_and_no_build_banks(self):
        args = self.seed(); args.datasets = ['store']
        args.deployment_bundle = self.root/'map.tar.gz'
        export(args)
        with tarfile.open(args.deployment_bundle, 'r:gz') as archive:
            self.assertEqual(archive.extractfile('data/store/map-seed-0.json').read(),
                             (args.output/'data/store/map-seed-0.json').read_bytes())
            self.assertIn('data/shared.json', archive.getnames())
            self.assertFalse(any('profiles.npy' in name or 'representations/' in name for name in archive.getnames()))

    def test_empty_store_bank_does_not_block_review_or_combined_exports(self):
        args = self.seed()
        with closing(connect(self.work)) as db:
            db.execute('DELETE FROM store_vectors');db.commit()
        def project(profiles,seeds,**kwargs):
            for seed in seeds:
                yield seed,np.zeros((len(np.load(profiles)),2),dtype=np.float32),{}
        with patch('export_map.perspectives',side_effect=project):export(args)
        entries=json.loads((args.output/'manifest-entries.json').read_text())
        self.assertEqual({e['id'].rsplit('-',1)[0] for e in entries},{'reviews','combined'})
        np.testing.assert_array_equal(np.load(args.output/'representations/reviews/profiles.npy'),
                                      np.load(args.output/'representations/combined/profiles.npy'))

    def test_collection_resume_keeps_completed_perspectives(self):
        args = self.seed(); args.datasets = ['store']
        def interrupted(profiles,seeds,**kwargs):
            yield 0,np.zeros((len(np.load(profiles)),2),dtype=np.float32),{}
            raise KeyboardInterrupt()
        with patch('export_map.perspectives',side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):export(args)
        checkpoint=args.output/'representations/store/export.json'
        self.assertEqual(set(json.loads(checkpoint.read_text())['maps']),{'0'})
        def resumed(profiles,seeds,**kwargs):
            self.assertEqual(seeds,[1])
            yield 1,np.zeros((len(np.load(profiles)),2),dtype=np.float32),{}
        with patch('export_map.perspectives',side_effect=resumed):export(args)
        self.assertEqual(json.loads((args.output/'export.json').read_text())['status'],'complete')

    def test_incompatible_encoders_and_corrupt_vectors_are_rejected(self):
        args = self.seed()
        args.datasets = ['combined']
        with closing(connect(self.work)) as db:
            bad = {**self.config, 'recipe': {**self.config['recipe'], 'model': {'different': True}}}
            put(db, 'store_embedding_config', bad); db.commit()
        with self.assertRaisesRegex(ValueError, 'incompatible model'):
            export(args)
        with closing(connect(self.work)) as db:
            put(db, 'store_embedding_config', self.config)
            db.execute('UPDATE store_vectors SET sha="corrupt" WHERE appid=1'); db.commit()
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            export(args)

    def test_stale_store_vector_disappears_then_reappears_after_reembedding(self):
        args = self.seed(); args.datasets = ['store']
        export(args)
        with sqlite3.connect(self.path) as raw:
            raw.execute('UPDATE appdetails SET datajson=? WHERE appid=1',
                        ('{"type":"game","short_description":"New content"}',))
        export(args)
        self.assertEqual(json.loads((args.output/'data/store/map-seed-0.json').read_text())['appids'], [3])

    def test_store_embedding_resume_changes_and_concurrent_raw_edits(self):
        self.seed()
        with closing(connect(self.work)) as db:
            db.execute('DELETE FROM store_vectors');db.commit()
            calls = []
            class Tokenizer:
                def count_document_tokens(self, text): return len(text)
            @contextmanager
            def encoder():
                def encode(texts, counts):
                    calls.extend(texts)
                    return np.tile(np.array([1,0,0],dtype='<f4'), (len(texts),1))
                yield encode
            counts = embed_descriptions(db, self.work, self.config, tokenizer_factory=Tokenizer,
                encoder_factory=encoder, batch_size=2)
            self.assertEqual(counts['embedded'], 4)  # Only eligible games.
            with patch('shared.embedding_contract.tokenizer_model', side_effect=AssertionError('no tokenizer')):
                counts = embed_descriptions(db, self.work, self.config,
                    tokenizer_factory=lambda: self.fail('Cached no-op loaded tokenizer'),
                    encoder_factory=lambda: self.fail('Cached no-op loaded encoder'))
            self.assertEqual(counts['reused'], 4)
            self.assertEqual(len(calls), 4)
            with sqlite3.connect(self.path) as raw:
                raw.execute('UPDATE appdetails SET datajson=? WHERE appid=1',
                    ('{"type":"game","short_description":"Edited description"}',))
            @contextmanager
            def changing_encoder():
                def encode(texts, counts):
                    with sqlite3.connect(self.path) as raw:
                        raw.execute('UPDATE appdetails SET datajson=? WHERE appid=1',
                            ('{"type":"game","short_description":"Edited again during inference"}',))
                    return np.ones((len(texts),3), dtype='<f4')
                yield encode
            counts = embed_descriptions(db, self.work, self.config, tokenizer_factory=Tokenizer,
                encoder_factory=changing_encoder)
            self.assertEqual(counts['changed_during_inference'], 1)
            self.assertEqual(counts['embedded'], 0)
            counts = embed_descriptions(db, self.work, self.config, tokenizer_factory=Tokenizer,
                encoder_factory=encoder)
            self.assertEqual(counts['embedded'], 1)

    def test_store_embeddings_over_context_and_interrupted_batch_resume(self):
        self.seed()
        with closing(connect(self.work)) as db:
            db.execute('DELETE FROM store_vectors');db.commit()
            class Tokenizer:
                def count_document_tokens(self, text): return 9000
            counts = embed_descriptions(db, self.work, self.config, tokenizer_factory=Tokenizer,
                encoder_factory=lambda: self.fail('Over-context inputs loaded weights'))
            self.assertEqual(counts['over_context'], 4)
            class ShortTokenizer:
                def count_document_tokens(self, text): return 10
            calls=[]
            @contextmanager
            def encoder():
                def encode(texts, counts):
                    calls.append(texts)
                    if len(calls)==2:raise KeyboardInterrupt()
                    return np.ones((len(texts),3), dtype='<f4')
                yield encode
            with self.assertRaises(KeyboardInterrupt):
                embed_descriptions(db,self.work,self.config,tokenizer_factory=ShortTokenizer,
                    encoder_factory=encoder,batch_size=1)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM store_vectors').fetchone()[0],1)


class SettingsAndMath(unittest.TestCase):
    def test_html_normalization_and_fallback(self):
        self.assertEqual(description_text({'detailed_description':'<p>A &amp; B</p><script>ignore()</script><p>战斗</p>'}), 'A & B\n战斗')
        self.assertEqual(description_text({'detailed_description':'<img src="x">', 'short_description':'Build cities'}), 'Build cities')

    def test_weighted_unit_vectors_and_degenerate_mixes(self):
        definition = {**REVIEW_ONLY,'review_weight':1.,'store_weight':3.}
        np.testing.assert_allclose(combine(np.array([7.,0]),np.array([0.,2]),definition), np.array([1.,3.])/np.sqrt(10), atol=1e-7)
        with self.assertRaisesRegex(ValueError,'cancel'):
            combine(np.array([1.,0]),np.array([-1.,0]),{**definition,'review_weight':3.})
        with self.assertRaisesRegex(ValueError,'dimensions differ'):
            combine(np.array([1.,0]),np.array([1.,0,0]),definition)

    def test_settings_reject_invalid_weights_and_unsafe_ids(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'settings.json'
            for update in [{'id':'../escape'},{'review_weight':float('nan')},{'store_weight':-1},
                           {'review_weight':0,'store_weight':0},{'review_weight':True}]:
                path.write_text(json.dumps({'version':1,'datasets':[{**REVIEW_ONLY,**update}]}))
                with self.assertRaises(ValueError):load_settings(path)


if __name__ == '__main__':
    unittest.main()
