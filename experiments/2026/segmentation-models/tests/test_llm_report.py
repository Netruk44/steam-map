import copy
import hashlib
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from llm_constraints import candidates,reconstruct
from report_llm_reviews import validate_result


class LLMReportTests(unittest.TestCase):
    def fixture(self,text,offsets):
        chunks=reconstruct(text,offsets)
        for c in chunks:c.update(start_utf8_byte=len(text[:c['start']].encode()),end_utf8_byte=len(text[:c['end']].encode()))
        result={'status':'complete','chunks':chunks,'boundary_offsets':offsets,'prompt_token_ids':[112],'prompt_text':'p'}
        return {'text':text},result,lambda ids:''.join(chr(i) for i in ids)

    def test_copy_audit_replays_actual_tokens_and_insertions(self):
        case,result,decode=self.fixture('ab',[1]);tokens=[97,167,98]
        result.update(source_token_ids=[97,98],separator_token_id=167,separator_text='§',generated_text='a§b',
            generated_tokens=3,generated_steps=[{'token':v} for v in tokens],actions=[
                {'action':'copy','token':97,'source_token_index':0},
                {'action':'insert_separator','token':167,'source_token_index':1,'offset':1},
                {'action':'copy','token':98,'source_token_index':1}])
        validate_result(result,case,'copy',decode)
        wrong=copy.deepcopy(result);wrong['actions'][-1]['source_token_index']=0
        with self.assertRaisesRegex(ValueError,'order'):validate_result(wrong,case,'copy',decode)
        wrong=copy.deepcopy(result);wrong['generated_text']='rewritten'
        with self.assertRaisesRegex(ValueError,'Rendered'):validate_result(wrong,case,'copy',decode)

    def test_id_audit_requires_known_original_offset_mapping(self):
        case,result,decode=self.fixture('Good. Slow.',[6]);raw='{"boundary_ids":[1]}'
        result.update(candidate_policy='punctuation-lines',candidate_positions=candidates(case['text'],'punctuation-lines'),
            raw_response=raw,generated_tokens=len(raw),generated_steps=[{'token':ord(c)} for c in raw])
        validate_result(result,case,'ids',decode)
        result['candidate_positions'][0]['offset']=5
        with self.assertRaisesRegex(ValueError,'mapping'):validate_result(result,case,'ids',decode)

    def test_incomplete_or_altered_utf8_slices_are_not_accepted(self):
        case,result,decode=self.fixture('é',[ ])
        result['chunks'][0]['end_utf8_byte']=1
        with self.assertRaisesRegex(ValueError,'UTF-8'):validate_result(result,case,'copy',decode)
        result['status']='failed'
        with self.assertRaisesRegex(ValueError,'Incomplete'):validate_result(result,case,'copy',decode)


if __name__=='__main__':unittest.main()
