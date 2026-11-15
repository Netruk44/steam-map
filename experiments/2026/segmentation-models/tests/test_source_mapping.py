import importlib.util
from pathlib import Path
import unittest
import copy

spec=importlib.util.spec_from_file_location('sample_runner',Path(__file__).resolve().parents[1]/'run_samples.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
spec2=importlib.util.spec_from_file_location('sample_comparison',Path(__file__).resolve().parents[1]/'compare_samples.py')
comparison=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(comparison)


class SourceMappingTests(unittest.TestCase):
    def test_publisher_spacing_matches_original_and_preserves_mapping(self):
        for text in ('Good, but slow. Fine; okay.', 'x.  y', 'No punctuation', 'final.', 'a,b', ' é, bad.\n'):
            expected=text.replace(', ',' , ').replace('. ',' . ').replace('; ',' ; ')
            if expected.endswith('.'):expected=expected[:-1]+' .'
            actual,mapping=runner.publisher_spacing(text)
            self.assertEqual(actual,expected)
            self.assertEqual(len(actual),len(mapping))
            self.assertEqual(''.join(actual[i] for i,(a,b) in enumerate(mapping) if a!=b),text)

    def test_offsets_map_inserted_spaces_without_rewriting_source(self):
        text='Good, but slow.';prepared,mapping=runner.publisher_spacing(text)
        comma=prepared.index(',');start=prepared.index('but')
        self.assertEqual(runner.remap_offsets([(comma-1,comma+1),(start,start+3)],mapping),[(4,5),(6,9)])

    def test_segment_coverage_retains_whitespace_and_attaches_trailing_space(self):
        text='Good, but slow.\n\n';parts=runner.segments(text,[(0,4),(4,5),(6,9),(10,14),(14,15)],[1,4])
        self.assertEqual([part['text'] for part in parts],['Good,',' but slow.\n\n'])
        self.assertEqual(''.join(part['text'] for part in parts),text)
        self.assertTrue(all(part['start']<part['end'] for part in parts))

    def test_source_terminal_boundary_is_present_without_model_end_prediction(self):
        parts=runner.segments('one two',[(0,3),(4,7)],[0])
        self.assertEqual([part['text'] for part in parts],['one',' two'])

    def test_report_rejects_incomplete_or_changed_sources(self):
        case={'id':'one','text':'Good screen.'}
        record={'status':'complete','model':'bert-edu','samples_sha256':comparison.digest(comparison.ROOT/'samples.json'),
            'cases':[{**case,'segments':[{'start':0,'end':12,'text':case['text']}]}]}
        comparison.validate(record,[case])
        broken=copy.deepcopy(record);broken['status']='failed'
        with self.assertRaisesRegex(ValueError,'failed'):comparison.validate(broken,[case])
        broken=copy.deepcopy(record);broken['cases'][0]['text']='Changed'
        with self.assertRaisesRegex(ValueError,'Source'):comparison.validate(broken,[case])

    def test_report_rejects_extraction_offset_errors(self):
        case={'id':'one','text':'Good screen.'}
        record={'status':'complete','model':'span-aste','samples_sha256':comparison.digest(comparison.ROOT/'samples.json'),
            'cases':[{**case,'triplets':[{'aspect':'screen','aspect_offsets':[5,11],'opinion':'Good','opinion_offsets':[0,4]}]}]}
        comparison.validate(record,[case])
        record['cases'][0]['triplets'][0]['aspect_offsets']=[4,11]
        with self.assertRaisesRegex(ValueError,'offset'):comparison.validate(record,[case])

    def test_report_rejects_missing_trailing_source_characters(self):
        case={'id':'one','text':'Good\n'}
        record={'status':'complete','model':'segbot','samples_sha256':comparison.digest(comparison.ROOT/'samples.json'),
            'cases':[{**case,'segments':[{'start':0,'end':4,'text':'Good'}]}]}
        with self.assertRaisesRegex(ValueError,'Incomplete source'):comparison.validate(record,[case])


if __name__=='__main__':unittest.main()
