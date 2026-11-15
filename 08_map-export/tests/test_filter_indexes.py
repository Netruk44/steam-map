import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('make_filter_indexes', Path(__file__).resolve().parents[1] / 'lib/make_filter_indexes.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class FilterIndexTests(unittest.TestCase):
    def test_dates_platforms_and_real_tags(self):
        result = module.build_indexes([
            (10, {'release_date': {'date': 'Jan 4, 2020', 'coming_soon': False},
                  'platforms': {'windows': True, 'mac': False, 'linux': True}, 'tags': ['Strategy', 'Strategy']}),
            (20, {'release_date': {'date': 'Q2 2027', 'coming_soon': True}, 'platforms': ['mac'], 'categories': ['Co-op']}),
            (30, {'release_date': 'Coming soon', 'platforms': ['unknown']}),
            (40, {'release_date': '2015', 'platforms': []}),
            (50, {})])
        self.assertEqual(result['years']['values']['10'], [2020, 'released'])
        self.assertEqual(result['years']['values']['20'], [2027, 'upcoming'])
        self.assertEqual(result['years']['values']['30'], [None, 'upcoming'])
        self.assertEqual(result['years']['values']['40'], [2015, 'unknown'])
        self.assertEqual(result['platforms']['values'], {'10': 5, '20': 2, '30': None, '40': None, '50': None})
        self.assertEqual(result['tags']['tags'], [['0', 'Strategy', [10]]])

    def test_content_addressed_output_and_missing_details(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / 'shared.json').write_text(json.dumps({'10': {}, '20': {}}))
            (directory / '1' / '10').mkdir(parents=True)
            (directory / '1' / '10' / '10.json').write_text(json.dumps({'release_date': '2000', 'tags': ['Action']}))
            indexes = module.build_indexes(module.exported_records(directory))
            self.assertEqual(indexes['years']['values']['20'], [None, 'unknown'])
            first = module.write_indexes(indexes, directory / 'filters')
            second = module.write_indexes(indexes, directory / 'filters')
            self.assertEqual(first, second)
            for kind, entry in first['categories'].items():
                payload = json.loads((directory / 'filters' / entry['url']).read_text())
                self.assertEqual(payload['kind'], kind)
                self.assertTrue((directory / 'filters' / (entry['url'] + '.gz')).exists())


if __name__ == '__main__':
    unittest.main()
