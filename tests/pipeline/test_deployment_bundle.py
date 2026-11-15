"""Deployable static assets, extraction paths and atomic archive replacement."""
import test_paths
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from export_map import deployment_destination, write_deployment_bundle


class DeploymentBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.output = self.root / 'export'
        self.output.mkdir()
        self.bundle = self.root / 'map.tar.gz'
        self.assets = {
            'index.html': '<html>Steam map</html>',
            'index.js': 'import "./modules/config.js";',
            'index.css': 'body {}',
            'modules/config.js': 'export const datasetManifest = [];',
            'icons/pin.svg': '<svg/>',
            'data/map-seed-0.json': '{"xs":[0],"ys":[0],"appids":[123]}',
            'data/shared.json': '{"123":{"label":"Game"}}',
            'data/1/12/123.json': '{"tags":[]}',
            'data/filters/manifest.json': '{"version":1}',
            'data/filters/tags.abc.json.gz': 'compressed filter placeholder',
        }
        for name, value in {**self.assets, 'profiles.npy': 'large build input',
                'export.json': '{}', 'export-progress.json': '{}',
                'history/previous/map.json': '{}', '.review-map-export.json': '{}'}.items():
            path = self.output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(value)

    def tearDown(self):
        self.temp.cleanup()

    def test_bundle_extracts_only_serving_files_at_web_root(self):
        write_deployment_bundle(self.output, self.bundle)
        with tarfile.open(self.bundle, 'r:gz') as archive:
            files = {entry.name for entry in archive.getmembers() if entry.isfile()}
            self.assertEqual(files, set(self.assets))
            extracted = self.root / 'web-root'
            archive.extractall(extracted, filter='data')
        for name, content in self.assets.items():
            self.assertEqual((extracted / name).read_text(), content)

    def test_failure_preserves_existing_bundle_and_cleans_temporary_file(self):
        self.bundle.write_bytes(b'previous deployment')
        with patch('export_map.tarfile.TarFile.add', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError, 'disk full'):
                write_deployment_bundle(self.output, self.bundle)
        self.assertEqual(self.bundle.read_bytes(), b'previous deployment')
        self.assertEqual(list(self.root.glob('map.tar.gz.*.tmp')), [])
        write_deployment_bundle(self.output, self.bundle)
        self.assertTrue(tarfile.is_tarfile(self.bundle))

    def test_invalid_destinations_are_rejected(self):
        for destination in [self.output, self.output / 'map.tar.gz',
                self.root / 'missing' / 'map.tar.gz', self.root]:
            with self.subTest(destination=destination), self.assertRaises(ValueError):
                deployment_destination(self.output, destination)


if __name__ == '__main__':
    unittest.main()
