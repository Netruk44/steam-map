"""Conservative draft cleaning, exact source mapping and no production mutation."""
import test_paths
import importlib.util
import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
HAS_REGEX=importlib.util.find_spec('regex') is not None
if HAS_REGEX:
    from text_sanitization import sanitize_excessive_marks, project_offset, project_partition

@unittest.skipUnless(HAS_REGEX,'Use the existing embedding environment for regex')
class SanitizationTests(unittest.TestCase):
    def test_long_decorative_run_removed_without_rewriting_other_characters(self):
        text='Café: I'+('\u0301'*20)+' must expand.\n'
        d=sanitize_excessive_marks(text)
        self.assertEqual(d['sanitized_text'],'Café: I must expand.\n')
        self.assertEqual(d['removed_codepoints'],20)
        self.assertEqual(d['removed_source_spans'],[[7,27]])
        self.assertFalse(d['embedding_generated'])

    def test_ordinary_accents_scripts_and_emoji_unchanged(self):
        for t in ['Cafe\u0301 très bien','هٰذِهِ لُعْبَةٌ','यह खेल अच्छा है।','1️⃣👍🏽👩‍💻🇺🇸','A'+('\u0301'*7)]:
            self.assertIsNone(sanitize_excessive_marks(t))

    def test_non_target_script_marks_and_variation_selectors_are_preserved(self):
        for t in ['ا'+('\u064e'*30),'क'+('\u093e'*30),'👍'+('\ufe0f'*30)]:
            self.assertIsNone(sanitize_excessive_marks(t))

    def test_cleanup_catches_shorter_overlay_runs_after_heavy_trigger(self):
        text='N'+('\u0301'*20)+'o, Ophelì̷̧̺̆̇a. P̸͚̋ḽ̷̂ay. Cafe\u0301 and Café.'
        d=sanitize_excessive_marks(text)
        self.assertEqual(d['sanitized_text'],'No, Ophelia. Play. Cafe\u0301 and Café.')
        for s in d['retained_source_spans']:
            self.assertEqual(text[s['source_start']:s['source_end']],d['sanitized_text'][s['sanitized_start']:s['sanitized_end']])
        self.assertIsNone(sanitize_excessive_marks(d['sanitized_text']))

    def test_short_overlays_without_heavy_trigger_are_not_silently_changed(self):
        self.assertIsNone(sanitize_excessive_marks('x̸ is not y; Ophelì̷̧̺̆̇a'))

    def test_heavy_decoration_does_not_strip_ordinary_marks_or_emoji(self):
        text='I'+('\u0301'*20)+' love Cafe\u0301, a\u0302\u0301, هٰذِهِ, यह, and 1️⃣👩‍💻.'
        self.assertEqual(sanitize_excessive_marks(text)['sanitized_text'],text.replace('\u0301'*20,''))

    def test_multiple_spans_reconstruct_exact_source_and_partition(self):
        text='I'+('\u0301'*12)+' love Café. '+('x'+('\u0334'*15))+' Factory!'
        d=sanitize_excessive_marks(text)
        self.assertEqual(d['sanitized_text'],'I love Café. x Factory!')
        rebuilt=''.join(text[s['source_start']:s['source_end']] for s in d['retained_source_spans'])
        self.assertEqual(rebuilt,d['sanitized_text'])
        for s in d['retained_source_spans']:
            self.assertEqual(text[s['source_start']:s['source_end']],d['sanitized_text'][s['sanitized_start']:s['sanitized_end']])
        rows=project_partition(text,[2,5,13,20],d)
        self.assertEqual(''.join(r['text'] for r in rows),d['sanitized_text'])
        self.assertEqual(project_offset(1,d),project_offset(10,d))
        self.assertEqual(project_offset(len(text),d),len(d['sanitized_text']))

    def test_empty_result_is_explicit_and_bad_source_offsets_are_rejected(self):
        d=sanitize_excessive_marks('\u0301'*20)
        self.assertEqual(d['status'],'empty_after_sanitization')
        self.assertEqual(d['sanitized_text'],'')
        with self.assertRaises(ValueError):project_offset(21,d)
        with self.assertRaises(ValueError):project_partition('different',[],d)
