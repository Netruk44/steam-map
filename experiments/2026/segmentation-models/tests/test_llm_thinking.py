from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from llm_thinking import GenerationFailure,ReasoningState,ThinkingEngine
from llm_constraints import CopyConstraint


class ReasoningProtocolTests(unittest.TestCase):
    def test_only_native_close_finishes_reasoning(self):
        state=ReasoningState(99,[0],10)
        for token in (10,20,30):state.advance(token)
        self.assertFalse(state.complete)
        state.advance(99);self.assertTrue(state.complete);self.assertEqual(state.tokens,[10,20,30,99])
        with self.assertRaisesRegex(ValueError,'already closed'):state.advance(8)

    def test_eos_cannot_stand_in_for_closed_reasoning(self):
        state=ReasoningState(99,[0,1],10);state.advance(3)
        with self.assertRaisesRegex(ValueError,'EOS'):state.advance(1)
        self.assertFalse(state.complete);self.assertEqual(state.tokens,[3])

    def test_budget_exhaustion_does_not_invent_a_close(self):
        state=ReasoningState(99,[0],2);state.advance(3);state.advance(4)
        with self.assertRaisesRegex(ValueError,'exhausted'):state.advance(99)
        self.assertFalse(state.complete);self.assertEqual(state.tokens,[3,4])

    def fake_engine(self,budget=10):
        engine=ThinkingEngine.__new__(ThinkingEngine)
        engine.settings=SimpleNamespace(timeout_seconds=3600,max_reasoning_tokens=budget,max_context=100)
        engine.close_token=99;engine.eos_tokens=[0];engine.bridge=[30,31];engine.make_cache=lambda model:[]
        engine.mx=SimpleNamespace(array=np.array,eval=lambda *args:None,argmax=np.argmax,isfinite=np.isfinite,
            all=np.all,clear_cache=lambda:None,get_peak_memory=lambda:0)
        engine.decode=lambda ids:','.join(map(str,ids));engine.progress=lambda trace:None
        seen=[];choices={12:20,20:21,21:99,31:40,40:41}
        def model(inputs,cache):
            seen.extend(inputs.flatten().tolist());logits=np.zeros((1,1,128));logits[0,0,choices.get(int(inputs[0,-1]),5)]=10
            return logits
        engine.model=model;return engine,seen

    def test_reasoning_and_bridge_share_cache_but_never_enter_copy_actions(self):
        engine,seen=self.fake_engine();state=CopyConstraint([40,41],60,{1:1})
        steps=engine.generate([10,11,12],state,state.allowed,state.advance,5)
        self.assertEqual(seen,[10,11,12,20,21,99,30,31,40])
        self.assertEqual(engine.last_trace['reasoning_token_ids'],[20,21,99])
        self.assertEqual([step['token'] for step in steps],[40,41]);state.verify()
        self.assertEqual(engine.last_trace['status'],'complete')

    def test_exhausted_reasoning_never_starts_final_constraints(self):
        engine,seen=self.fake_engine(budget=2);state=CopyConstraint([40,41],60,{1:1})
        with self.assertRaises(GenerationFailure):engine.generate([10,11,12],state,state.allowed,state.advance,5)
        self.assertEqual(state.actions,[]);self.assertFalse(state.complete)
        self.assertNotIn(99,seen);self.assertEqual(engine.last_trace['status'],'failed')


if __name__=='__main__':unittest.main()
