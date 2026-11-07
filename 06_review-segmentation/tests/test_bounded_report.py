import copy
import hashlib
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from report_bounded_reviews import validate_result


class BoundedReportTests(unittest.TestCase):
    def fixture(self,model='bert-edu'):
        text='Good, but slow.';checksum=hashlib.sha256(text.encode()).hexdigest()
        case={'id':'10-1','appid':10,'review_id':1,'text':text,'text_sha256':checksum}
        row={key:case[key] for key in ('id','appid','review_id','text_sha256')};row['status']='complete'
        if model=='span-aste':row.update(triplets=[],uncovered_text=[{'start':0,'end':len(text),'text':text}])
        else:row.update(token_count=2,windows=[{'start':0,'end':2,'owner_start':0,'owner_end':2}],
            segments=[{'start':0,'end':len(text),'text':text}],boundaries=[])
        return {'status':'complete','panel_sha256':'panel','model':model,'cases':[row]},{'cases':[case]}

    def test_complete_retained_source_accepts_no_extraction(self):
        for model in ('bert-edu','bart-edu','span-aste'):
            record,panel=self.fixture(model);validate_result(record,panel,'panel')

    def test_failed_run_and_missing_source_fail(self):
        record,panel=self.fixture();record['status']='failed'
        with self.assertRaisesRegex(ValueError,'Incomplete'):validate_result(record,panel,'panel')
        record['status']='complete';record['cases']=[]
        with self.assertRaisesRegex(ValueError,'membership'):validate_result(record,panel,'panel')

    def test_synthetic_edge_cannot_be_presented_as_learned(self):
        record,panel=self.fixture();row=record['cases'][0];text=panel['cases'][0]['text']
        row['segments']=[{'start':0,'end':5,'text':text[:5]},{'start':5,'end':len(text),'text':text[5:]}]
        with self.assertRaisesRegex(ValueError,'no model evidence'):validate_result(record,panel,'panel')
        row['boundaries']=[{'offset':5,'origin':'technical_window'}]
        with self.assertRaisesRegex(ValueError,'Synthetic edge'):validate_result(record,panel,'panel')

    def test_token_ownership_holes_are_rejected(self):
        record,panel=self.fixture();record['cases'][0]['windows'][0]['owner_end']=1
        with self.assertRaisesRegex(ValueError,'token coverage'):validate_result(record,panel,'panel')

    def test_uncovered_text_cannot_be_silently_discarded(self):
        record,panel=self.fixture('span-aste');record['cases'][0]['uncovered_text']=[]
        with self.assertRaisesRegex(ValueError,'discarded'):validate_result(record,panel,'panel')


if __name__=='__main__':unittest.main()
