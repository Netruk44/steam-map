"""Bounded prompt-cache reuse for the unchanged grammar/temperature sampler.

The shared prefix ends on an original 256-token prefill boundary. Hybrid
recurrent states are copied, never trimmed or reused after decoding advances.
Only one prepared review prompt is retained for its immediate retries.
"""
import copy
from common import file_sha


MODES = ('baseline', 'prefix', 'prefix-retry')


def common_prefix(sequences, step=256):
    end = min(map(len, sequences))
    for i in range(end):
        if any(ids[i] != sequences[0][i] for ids in sequences[1:]):
            end = i
            break
    return list(sequences[0][:end // step * step])


class CachedDecoder:
    def __init__(self, engine, prefix, reuse_review=False):
        self.engine = engine
        self.prefix = tuple(prefix)
        self.reuse_review = reuse_review
        self.review_ids, self.review_cache = None, None
        self.last = {}
        self.prefix_cache = engine.make_cache(engine.model)
        mx = engine.mx
        for position in range(0, len(prefix), 256):
            engine.model(mx.array([prefix[position:position + 256]]), cache=self.prefix_cache)
            mx.eval([entry.state for entry in self.prefix_cache])
            mx.clear_cache()

    def initial_cache(self, prompt_ids):
        wanted = tuple(prompt_ids[:-1])
        if self.reuse_review and wanted == self.review_ids:
            return copy.deepcopy(self.review_cache), len(wanted), 'review'
        if len(prompt_ids) > len(self.prefix) and tuple(prompt_ids[:len(self.prefix)]) == self.prefix:
            return copy.deepcopy(self.prefix_cache), len(self.prefix), 'prefix'
        # Unusual tokenizer joins must fall back to a fresh complete prompt.
        return self.engine.make_cache(self.engine.model), 0, 'none'

    def __call__(self, prompt_ids, state, allowed_tokens, advance, max_tokens):
        engine, mx = self.engine, self.engine.mx
        cache, position, hit = self.initial_cache(prompt_ids)
        self.last = {'cache_hit': hit, 'reused_prompt_tokens': position}
        steps = []
        try:
            while len(prompt_ids) - position > 1:
                size = min(256, len(prompt_ids) - position - 1)
                engine.model(mx.array([prompt_ids[position:position + size]]), cache=cache)
                mx.eval([entry.state for entry in cache])
                position += size
                mx.clear_cache()
            if self.reuse_review and hit != 'review':
                # A snapshot before the last prompt token, with no generated state.
                self.review_ids = tuple(prompt_ids[:-1])
                self.review_cache = copy.deepcopy(cache)
            current = prompt_ids[-1]
            for index in range(max_tokens):
                if state.complete:
                    break
                logits = engine.model(mx.array([[current]]), cache=cache)[0, -1]
                allowed = list(allowed_tokens())
                if not allowed:
                    raise ValueError('Constraint has no valid continuation')
                scores = None
                if len(allowed) == 1:
                    current = allowed[0]
                else:
                    values = logits[mx.array(allowed)]
                    choice = mx.argmax(values) if engine.temperature == 0 else mx.random.categorical(values / engine.temperature)
                    mx.eval(choice, values)
                    if not bool(mx.all(mx.isfinite(values)).item()):
                        raise ValueError('Non-finite logits')
                    current = allowed[int(choice.item())]
                    scores = values.tolist() if len(allowed) <= 2 else None
                advance(current)
                mx.eval([entry.state for entry in cache])
                steps.append({'token': current, 'allowed_token_count': len(allowed), 'allowed_logits': scores})
                if index % 128 == 0:
                    mx.clear_cache()
            if not state.complete:
                raise ValueError('Output budget exhausted; no truncated result accepted')
            return steps
        finally:
            del cache
            mx.clear_cache()


class ExecutionGenerator:
    def __init__(self, generator, mode):
        if mode not in MODES:
            raise ValueError('Unknown execution mode: ' + mode)
        self.generator, self.engine, self.mode = generator, generator.engine, mode
        engine = self.engine
        if not hasattr(engine, '_baseline_generate'):
            engine._baseline_generate = engine.generate
        engine.generate = engine._baseline_generate
        self.decoder = None
        self.record = {'mode': mode, 'implementation_sha256': file_sha(__file__),
                       'prefill_step': 256, 'shared_prefix_tokens': 0,
                       'review_prompt_cache_entries': int(mode == 'prefix-retry')}
        if mode != 'baseline':
            probes = [engine.prompt(generator.templates['system'],
                      generator.templates['ids'].replace('__MARKED_SOURCE__', text),
                      generator.demo, 'ids')[1] for text in ['a', '🧪']]
            prefix = common_prefix(probes)
            if not prefix:
                raise ValueError('No complete common prefill block found')
            self.decoder = CachedDecoder(engine, prefix, mode == 'prefix-retry')
            self.record['shared_prefix_tokens'] = len(prefix)
            engine.generate = self.decoder

    def __call__(self, case, temperature, seed, trace=False):
        row = self.generator(case, temperature, seed, trace)
        row['execution'] = {**self.record, **(self.decoder.last if self.decoder else {})}
        return row
