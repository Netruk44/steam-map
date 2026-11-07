from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bounded_windows import windows,piece_windows,source_segments


class BoundedWindowTests(unittest.TestCase):
    def assert_ownership(self,plan,length):
        owners=[0]*length
        for window in plan:
            self.assertLess(window['start'],window['end'])
            self.assertLessEqual(window['start'],window['owner_start'])
            self.assertLessEqual(window['owner_end'],window['end'])
            for i in range(window['owner_start'],window['owner_end']):owners[i]+=1
        self.assertEqual(owners,[1]*length)

    def test_overlapping_token_windows_have_exactly_one_prediction_owner(self):
        for length in (0,1,2,127,128,129,256,257,1000,4751):
            for maximum,overlap in ((128,32),(256,64)):
                plan=windows(length,maximum,overlap);self.assert_ownership(plan,length)
                self.assertTrue(all(w['end']-w['start']<=maximum for w in plan))
                if length:self.assertEqual(plan[-1]['end'],length)

    def test_word_windows_obey_piece_and_word_limits_without_losing_words(self):
        for counts in ([1]*500,[8]*500,[100]*30,[2,400,2,3,4,400,2],[0,0,2,0,3],[]):
            plan=piece_windows(counts);self.assert_ownership(plan,len(counts))
            for w in plan:
                self.assertLessEqual(w['end']-w['start'],96)
                self.assertLessEqual(sum(counts[w['start']:w['end']]),510)

    def test_invalid_policies_fail_instead_of_looping(self):
        for args in ((10,128,128),(10,128,0),(-1,128,32)):
            with self.assertRaises(ValueError):windows(*args)
        for counts in ([511],[-1]):
            with self.assertRaises(ValueError):piece_windows(counts)

    def test_no_technical_edges_are_added_to_source_segments(self):
        text=('alpha '*300)+'\n\n'
        self.assertEqual(source_segments(text,[]),[{'start':0,'end':len(text),'text':text}])
        cuts=[{'offset':6},{'offset':6},{'offset':len(text)-2}]
        parts=source_segments(text,cuts)
        self.assertEqual(len(parts),2)
        self.assertEqual(''.join(p['text'] for p in parts),text)

    def test_clipped_bart_terminals_do_not_become_semantic_boundaries(self):
        from run_bounded_reviews import edu
        class Tokenizer:
            unk_token_id=-1
            def __call__(self,text,**kwargs):
                return {'input_ids':list(range(len(text))),'offset_mapping':[(i,i+1) for i in range(len(text))]}
        class Model:
            calls=0
            def boundaries(self,inputs,mask,real):
                self.calls+=1
                return [real-1],[]
        model=Model();runtime={'model':model,'tokenizer':Tokenizer()};text='x'*500
        row=edu(text,runtime,'bart-edu')
        self.assertGreater(model.calls,1);self.assertEqual(row['boundaries'],[])
        self.assertEqual(row['segments'][0]['text'],text)

    def test_window_budget_rejects_before_any_model_call(self):
        from run_bounded_reviews import edu
        class Tokenizer:
            unk_token_id=-1
            def __call__(self,text,**kwargs):return {'input_ids':list(range(len(text))),'offset_mapping':[(i,i+1) for i in range(len(text))]}
        class Model:
            def boundaries(self,*args):raise AssertionError('Model must not be called')
        with self.assertRaisesRegex(ValueError,'before inference'):edu('x'*500,{'model':Model(),'tokenizer':Tokenizer()},'bart-edu',1)


if __name__=='__main__':unittest.main()
