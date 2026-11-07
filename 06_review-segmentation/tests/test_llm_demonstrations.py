import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from llm_constraints import safe_token_offsets
from llm_demonstrations import DEFAULT_EXAMPLES,load_demonstrations,messages,validate_tokenization

ROOT=Path(__file__).resolve().parents[1]


class DemonstrationTests(unittest.TestCase):
    def setUp(self):
        self.templates={name:(ROOT/'templates'/f'llm-section-{name}.txt').read_text() for name in ('system','copy','ids')}
        self.panel={'cases':[{'text':'Unrelated evaluation review'}]}

    def test_fixed_nested_selection_and_exact_sources(self):
        one=load_demonstrations(DEFAULT_EXAMPLES,1,'punctuation-lines',self.templates,self.panel)
        four=load_demonstrations(DEFAULT_EXAMPLES,4,'punctuation-lines',self.templates,self.panel)
        self.assertEqual(one['examples'],four['examples'][:1])
        self.assertEqual(len(four['messages']['copy']),8)
        self.assertEqual(four['examples'][1]['raw_ids'],'{"boundary_ids":[]}')
        for example in four['examples']:self.assertEqual(''.join(example['sections']),example['text'])

    def test_zero_shot_chat_is_unchanged(self):
        self.assertIsNone(load_demonstrations(DEFAULT_EXAMPLES,0,'words',self.templates,self.panel))
        self.assertEqual(messages('system','source'),[{'role':'system','content':'system'},{'role':'user','content':'source'}])

    def test_demonstration_coverage_and_no_evaluation_duplicates(self):
        tokenizer=type('Characters',(),{'encode':lambda self,text,**kwargs:list(map(ord,text))})()
        examples=load_demonstrations(DEFAULT_EXAMPLES,4,'punctuation-lines',self.templates,self.panel)
        decode=lambda ids:''.join(map(chr,ids))
        validate_tokenization(examples,tokenizer,decode,safe_token_offsets)
        panel={'cases':[{'text':examples['examples'][0]['text']}]}
        with self.assertRaisesRegex(ValueError,'duplicates'):load_demonstrations(DEFAULT_EXAMPLES,1,'punctuation-lines',self.templates,panel)

    def test_illegal_candidate_or_empty_sections_refused(self):
        data=json.loads(DEFAULT_EXAMPLES.read_text());data['examples'][0]['sections']=['inside','word']
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'examples.json';path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'candidate'):load_demonstrations(path,1,'punctuation-lines',self.templates,self.panel)
            data['examples'][0]['sections']=['text','  '];path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'nonempty'):load_demonstrations(path,1,'words',self.templates,self.panel)


if __name__=='__main__':unittest.main()
