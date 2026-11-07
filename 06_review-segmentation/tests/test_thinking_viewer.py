import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from watch_thinking_reviews import TextDelta,TraceDisplay,load_snapshot


class ThinkingViewerTests(unittest.TestCase):
    def decode(self,tokens):return bytes(tokens).decode('utf-8',errors='replace')

    def trace(self,reasoning=b'plan',final=b'',status='running'):
        return {'reasoning_token_ids':list(reasoning),'reasoning_close_token_id':255,
            'generated_steps':[{'token':v} for v in final],'status':status}

    def test_repeated_checkpoints_do_not_duplicate_text(self):
        delta=TextDelta(self.decode)
        self.assertEqual(delta.update(list(b'plan'))[0],'plan')
        self.assertEqual(delta.update(list(b'plan'))[0],'')
        self.assertEqual(delta.update(list(b'plan more'))[0],' more')

    def test_partial_unicode_is_not_printed_as_replacement_characters(self):
        delta=TextDelta(self.decode);encoded='A😀'.encode()
        self.assertEqual(delta.update(list(encoded[:-1]))[0],'A')
        self.assertEqual(delta.update(list(encoded))[0],'😀')
        literal=TextDelta(self.decode)
        self.assertEqual(literal.update(list('�'.encode()),complete=True)[0],'�')

    def test_reasoning_and_final_have_separate_headers_and_no_close_token(self):
        out=io.StringIO();display=TraceDisplay(self.decode,write=out.write)
        progress={'case_id':'1-2','method':'ids'}
        display.update(progress,self.trace())
        trace=self.trace(final=b'{"boundary_ids":[]}',status='complete');trace['reasoning_token_ids'].append(255)
        display.update(progress,trace)
        text=out.getvalue();self.assertIn('REASONING',text);self.assertIn('FINAL OUTPUT',text)
        self.assertEqual(text.count('plan'),1);self.assertNotIn('�',text);self.assertIn('{"boundary_ids":[]}',text)

    def test_from_now_skips_only_initial_snapshot(self):
        out=io.StringIO();display=TraceDisplay(self.decode,write=out.write,from_now=True)
        display.update({'case_id':'1-2','method':'copy'},self.trace(b'old'))
        display.update({'case_id':'1-2','method':'copy'},self.trace(b'old new'))
        display.update({'case_id':'2-3','method':'copy'},self.trace(b'next review'))
        self.assertNotIn('old',out.getvalue());self.assertIn(' new',out.getvalue());self.assertIn('next review',out.getvalue())

    def test_output_only_and_trace_restart(self):
        out=io.StringIO();display=TraceDisplay(self.decode,show='output',write=out.write)
        progress={'case_id':'1-2','method':'copy'}
        display.update(progress,self.trace(b'private plan',b'original'))
        display.update(progress,self.trace(b'new plan',b'restarted'))
        self.assertNotIn('plan',out.getvalue());self.assertIn('trace restarted',out.getvalue())

    def test_progress_membership_checked_without_mutating_any_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary);(base/'cases/1-2/ids').mkdir(parents=True)
            (base/'results.json').write_text(json.dumps({'selected_case_ids':['1-2'],'methods':['ids']}))
            (base/'progress.json').write_text(json.dumps({'case_id':'1-2','method':'ids'}))
            (base/'cases/1-2/ids/trace.json').write_text(json.dumps(self.trace()))
            before={p:p.read_bytes() for p in base.rglob('*.json')}
            load_snapshot(base)
            self.assertEqual(before,{p:p.read_bytes() for p in before})
            (base/'progress.json').write_text(json.dumps({'case_id':'wrong','method':'ids'}))
            with self.assertRaises(ValueError):load_snapshot(base)


if __name__=='__main__':unittest.main()
