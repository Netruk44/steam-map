import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from compare_llm_runs import comparison_data,matched


class LLMComparisonTests(unittest.TestCase):
    def fixture(self):
        arm={'prompt_text':'same','prompt_token_ids':[1],'constraint':'same','boundary_offsets':[],
            'chunks':[{'text':'x'}],'candidate_positions':[{'id':1,'offset':1}],'candidate_policy':'punctuation-lines'}
        record={'status':'complete','panel_sha256':'same','selected_case_ids':['1-2'],'methods':['ids'],
            'templates':{},'configuration':{},'software':{},'tokenizer_runtime_policy':{},
            'cases':[{'id':'1-2','appid':1,'review_id':2,'text_sha256':'same','results':{'ids':arm}}]}
        return {'experiment':record,'summary':{},'panel':{}}

    def test_changed_prompt_or_candidate_space_refused(self):
        old=self.fixture()['experiment'];new=copy.deepcopy(old);matched(old,new)
        new['cases'][0]['results']['ids']['prompt_text']='different'
        with self.assertRaisesRegex(ValueError,'prompt'):matched(old,new)
        new=copy.deepcopy(old);new['cases'][0]['results']['ids']['candidate_positions'][0]['offset']=2
        with self.assertRaisesRegex(ValueError,'Candidate'):matched(old,new)

    def test_incomplete_or_different_panel_refused(self):
        old=self.fixture()['experiment'];new=copy.deepcopy(old);new['status']='failed'
        with self.assertRaisesRegex(ValueError,'complete'):matched(old,new)
        new=copy.deepcopy(old);new['panel_sha256']='changed'
        with self.assertRaisesRegex(ValueError,'control'):matched(old,new)

    def test_boundary_change_counts_are_directional(self):
        old=self.fixture();new=copy.deepcopy(old)
        arm=new['experiment']['cases'][0]['results']['ids'];arm['boundary_offsets']=[1];arm['chunks']=[{},{}]
        change=comparison_data(old,new)['changes']['ids']
        self.assertEqual(change['newly_split_reviews'],1)
        self.assertEqual(change['reviews_with_more_sections'],1)
        self.assertEqual(change['reviews_with_fewer_sections'],0)
        self.assertEqual(change['candidate_selecting_all_nonempty_candidates'],1)
        self.assertEqual(change['baseline_selecting_all_nonempty_candidates'],0)


if __name__=='__main__':unittest.main()
