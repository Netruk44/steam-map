"""Prompt-state isolation tests without MLX, weights or production writes."""
import test_paths
from pathlib import Path
import sys
import unittest
import argparse
import json
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_inference import CachedDecoder, common_prefix
import test_pipeline as fixtures
from common import connect, dumps, meta
from segment import run as run_segment


class Cache:
    def __init__(self): self.state = []


class MX:
    array = staticmethod(np.array)
    eval = staticmethod(lambda *args: None)
    clear_cache = staticmethod(lambda: None)


class Engine:
    mx = MX()
    temperature = 0

    def __init__(self): self.calls = []
    def make_cache(self, model): return [Cache()]
    def model(self, tokens, cache):
        values = tokens[0].tolist()
        self.calls.append(values)
        cache[0].state.extend(values)
        return np.zeros((1, len(values), 10))


class State:
    def __init__(self, count=3): self.tokens, self.count = [], count
    @property
    def complete(self): return len(self.tokens) == self.count
    def allowed(self): return [2]
    def advance(self, token): self.tokens.append(token)


class FastInferenceTests(unittest.TestCase):
    def test_prefix_alignment_preserves_original_prefill_boundaries(self):
        a = [1] * 518 + [2]
        b = [1] * 518 + [3]
        self.assertEqual(common_prefix([a,b]), [1] * 512)
        self.assertEqual(common_prefix([[1,2],[1,3]]), [])

    def test_cache_branches_are_independent_and_mismatches_start_fresh(self):
        engine = Engine()
        decoder = CachedDecoder(engine, [1] * 512)
        a, position, hit = decoder.initial_cache([1] * 600)
        self.assertEqual((position,hit), (512,'prefix'))
        a[0].state.append(9)
        b, _, _ = decoder.initial_cache([1] * 600)
        self.assertEqual(b[0].state, [1]*512)
        self.assertEqual(decoder.prefix_cache[0].state, [1]*512)
        c, position, hit = decoder.initial_cache([4]*600)
        self.assertEqual((position,hit,c[0].state), (0,'none',[]))

    def test_retry_snapshot_excludes_generated_tokens_and_is_bounded(self):
        engine=Engine()
        decoder=CachedDecoder(engine,[1]*512,True)
        prompt=[1]*600
        state=State()
        decoder(prompt,state,state.allowed,state.advance,10)
        self.assertEqual(decoder.last,{'cache_hit':'prefix','reused_prompt_tokens':512})
        self.assertEqual(decoder.review_cache[0].state,prompt[:-1])
        engine.calls.clear()
        state=State()
        decoder(prompt,state,state.allowed,state.advance,10)
        self.assertEqual(decoder.last,{'cache_hit':'review','reused_prompt_tokens':599})
        self.assertEqual(engine.calls,[[1],[2],[2]])
        self.assertEqual(decoder.review_cache[0].state,prompt[:-1])
        changed=prompt[:-2]+[5,6]
        state=State()
        decoder(changed,state,state.allowed,state.advance,10)
        self.assertEqual(decoder.last['cache_hit'],'prefix')
        self.assertEqual(decoder.review_ids,tuple(changed[:-1]))
        self.assertEqual(decoder.review_cache[0].state,changed[:-1])

    def test_interrupted_decode_does_not_contaminate_retry_or_prefix(self):
        engine=Engine()
        decoder=CachedDecoder(engine,[1]*512,True)
        state=State(count=4)
        with self.assertRaisesRegex(ValueError,'budget exhausted'):
            decoder([1]*600,state,state.allowed,state.advance,1)
        state=State(count=3)
        decoder([1]*600,state,state.allowed,state.advance,10)
        self.assertEqual(state.tokens,[2,2,2])
        self.assertEqual(decoder.review_cache[0].state,[1]*599)
        self.assertEqual(decoder.prefix_cache[0].state,[1]*512)


class ExecutionResumeTests(unittest.TestCase):
    setUp = fixtures.PipelineTests.setUp
    tearDown = fixtures.PipelineTests.tearDown
    generate = fixtures.PipelineTests.generate

    def test_cached_execution_resumes_old_attempts_without_changing_recipe(self):
        config={'target_mode':'global','relative_tolerance':.75,'absolute_tolerance':2,
                'sampler_sha256':'original-sampler-identity'}
        with connect(self.run) as db:
            case=dict(db.execute('SELECT * FROM reviews ORDER BY id LIMIT 1').fetchone())
            old=dumps(self.generate(case,0,0))
            db.execute('INSERT INTO attempts VALUES (?,?,?,?)',(case['id'],'moe','greedy',old))
            db.commit()
        owner=self
        class Wrapped:
            record={'mode':'prefix-retry','implementation_sha256':'synthetic-test'}
            def __call__(self,c,temp,seed,trace=False):
                result=owner.generate(c,temp,seed,trace)
                result['execution']=self.record
                return result
        args=argparse.Namespace(**vars(self.args),run=self.run,db=None,memory_gib=72,execution='prefix-retry')
        with patch('inference.configuration',return_value=({},config)),patch('inference.load_backend') as backend,patch('inference.Generator'),patch('fast_inference.ExecutionGenerator',return_value=Wrapped()):
            run_segment(args)
            run_segment(args)
            self.assertEqual(backend.call_count,1)
        with connect(self.run) as db:
            self.assertEqual(meta(db,'segmentation_config'),config)
            self.assertEqual(meta(db,'segmentation_execution_history')[0]['execution'],Wrapped.record)
            self.assertEqual(db.execute('SELECT data FROM attempts WHERE review_id=? AND name="greedy"',(case['id'],)).fetchone()[0],old)
            new=[json.loads(r[0]) for r in db.execute('SELECT data FROM attempts WHERE NOT(review_id=? AND name="greedy")',(case['id'],))]
            self.assertTrue(new)
            self.assertTrue(all(r['execution']['mode']=='prefix-retry' for r in new))


if __name__=='__main__': unittest.main()
