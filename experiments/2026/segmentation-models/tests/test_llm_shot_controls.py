import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from report_llm_shots import controls


class ShotControlTests(unittest.TestCase):
    def fixture(self):
        arm={'constraint':'fixed','candidate_policy':'punctuation-lines','candidate_positions':[{'id':1,'offset':3}],
            'prompt_text':'zero-shot prompt'}
        return {'status':'complete','panel_sha256':'fixed','selected_case_ids':['1-2'],'methods':['ids'],
            'templates':{},'configuration':{'temperature':0},'software':{},'tokenizer_runtime_policy':{},'checkpoint':{'revision':'fixed'},
            'cases':[{'id':'1-2','appid':1,'review_id':2,'text_sha256':'fixed','results':{'ids':arm}}]}

    def test_demonstrations_can_change_prompt_but_not_other_controls(self):
        old=self.fixture();new=copy.deepcopy(old);new['cases'][0]['results']['ids']['prompt_text']='with demonstrations'
        new['demonstrations']={'count':4};controls(old,new)
        new['checkpoint']['revision']='different'
        with self.assertRaisesRegex(ValueError,'checkpoint'):controls(old,new)

    def test_candidate_changes_and_incomplete_runs_refused(self):
        old=self.fixture();new=copy.deepcopy(old);new['cases'][0]['results']['ids']['candidate_positions'][0]['offset']=4
        with self.assertRaisesRegex(ValueError,'Boundary space'):controls(old,new)
        new=copy.deepcopy(old);new['status']='running'
        with self.assertRaisesRegex(ValueError,'Incomplete'):controls(old,new)


if __name__=='__main__':unittest.main()
