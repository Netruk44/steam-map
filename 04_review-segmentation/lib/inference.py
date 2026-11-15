"""MLX adapter matching the tested grammar-masked temperature sampler."""
import importlib.metadata
import json
import sys
from types import SimpleNamespace
from common import digest, dumps, file_sha


def load_backend(run, record, memory_gib):
    vendor = run / 'assets/vendor'
    sys.path.insert(0, str(vendor))
    from llm_segment_reviews import Engine
    class SamplingEngine(Engine):
        temperature = 0.
        def generate(self, prompt_ids, state, allowed_tokens, advance, max_tokens):
            mx = self.mx
            cache = self.make_cache(self.model)
            position, steps = 0, []
            try:
                while len(prompt_ids) - position > 1:
                    size = min(256, len(prompt_ids) - position - 1)
                    self.model(mx.array([prompt_ids[position:position + size]]), cache=cache)
                    mx.eval([entry.state for entry in cache])
                    position += size
                    mx.clear_cache()
                current = prompt_ids[-1]
                for index in range(max_tokens):
                    if state.complete:
                        break
                    logits = self.model(mx.array([[current]]), cache=cache)[0, -1]
                    allowed = list(allowed_tokens())
                    if not allowed:
                        raise ValueError('Constraint has no valid continuation')
                    scores = None
                    if len(allowed) == 1:
                        current = allowed[0]
                    else:
                        values = logits[mx.array(allowed)]
                        choice = mx.argmax(values) if self.temperature == 0 else mx.random.categorical(values / self.temperature)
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
    for name, identity in record['files'].items():
        if file_sha(__import__('pathlib').Path(record['directory']) / name) != identity['sha256']:
            raise ValueError('Checkpoint checksum mismatch: ' + name)
    engine = SamplingEngine(record, memory_gib)
    engine.json_tokens()
    return engine


def configuration(run, model, args):
    from pathlib import Path
    record = json.loads((run / f'assets/config/{model}-checkpoint.json').read_text())
    if args.checkpoint_dir:
        record['directory'] = str(args.checkpoint_dir.resolve(strict=True))
    recipe = {'version': 1, 'model': {k: v for k, v in record.items() if k != 'directory'},
              'target_mode': args.target_mode, 'relative_tolerance': args.relative_tolerance,
              'absolute_tolerance': args.absolute_tolerance, 'retry_budget': args.retries,
              'retry_temperature': .7, 'retry_seeds': [0, 1], 'require_within_band': True,
              'thinking': False, 'candidate_policy': 'punctuation-lines', 'max_context': 131072,
              'max_id_tokens': 16384, 'memory_gib': args.memory_gib, 'traces': args.save_traces,
              'sampler_sha256': file_sha(Path(__file__)),
              'software': {n: importlib.metadata.version(n) for n in ['mlx', 'mlx-lm', 'transformers', 'tokenizers']}}
    return record, recipe


class Generator:
    def __init__(self, run, engine):
        sys.path.insert(0, str(run / 'assets/vendor'))
        from llm_demonstrations import load_demonstrations
        self.engine = engine
        self.templates = {n: (run / f'assets/config/templates/llm-section-{n}.txt').read_text() for n in ['system', 'copy', 'ids']}
        self.demo = load_demonstrations(run / 'assets/config/examples.json', 1, 'punctuation-lines', self.templates, {'cases': []})
        self.settings = SimpleNamespace(max_context=131072, max_id_tokens=16384, candidate_policy='punctuation-lines')

    def __call__(self, case, temperature, seed, trace=False):
        from llm_segment_reviews import segment
        from llm_constraints import ids_to_offsets, candidates
        from moe_temperature_math import case_seed
        if any(e['text'] == case['text'] for e in self.demo['examples']):
            raise ValueError('Review duplicates a synthetic demonstration')
        effective = case_seed(seed, case['id'])
        self.engine.temperature = temperature
        self.engine.mx.random.seed(effective)
        r = segment(self.engine, case['text'], 'ids', self.settings, self.templates, self.demo)
        offsets = ids_to_offsets(r['raw_response'], candidates(case['text'], 'punctuation-lines'))
        if offsets != r['boundary_offsets'] or ''.join(c['text'] for c in r['chunks']) != case['text']:
            raise ValueError('Invalid source partition')
        row = {'offsets': offsets, 'seconds': r['seconds'], 'status': 'complete',
               'temperature': temperature, 'seed': seed, 'effective_case_seed': effective,
               'prompt_sha256': digest(r['prompt_text']), 'prompt_ids_sha256': digest(dumps(r['prompt_token_ids'])),
               'prompt_tokens': r['prompt_tokens'], 'generated_tokens': r['generated_tokens'], 'raw_response': r['raw_response']}
        if trace:
            row['trace'] = r
        return row
