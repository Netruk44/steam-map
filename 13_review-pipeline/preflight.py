#!/usr/bin/env python3
"""Optional tokenizer-only input/context check before expensive segmentation."""
import argparse
from pathlib import Path
import sys
from tqdm import tqdm
from common import connect, digest, dumps, meta, primary_tables, put, stage, writer, Progress
from pack import tokenizer_model


def preflight(run, include_quarantined=False):
    run = run.resolve()
    name = 'preflight_all' if include_quarantined else 'preflight'
    with writer(run, 'preflight'), connect(run) as db, stage(db, run, name):
        model, recipe = tokenizer_model(run)
        sys.path.insert(0, str(run / 'assets/vendor'))
        from llm_constraints import candidates
        table = 'reviews' if include_quarantined else primary_tables(db)[0]
        count = db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
        stats = {'reviews': count, 'whole_inputs_over_context': 0, 'over_context_with_no_candidates': 0,
                 'zero_content_token_reviews': 0, 'maximum_whole_input_tokens': 0, 'model_weights_loaded': False}
        stats['scope'] = 'all stored reviews' if include_quarantined else 'primary reviews'
        progress = Progress(run, name)
        filename = 'context-risks-all.jsonl' if include_quarantined else 'context-risks.jsonl'
        tmp = run / (filename + '.tmp')
        with tmp.open('w') as f, tqdm(total=count, desc='Preflight source lengths', smoothing=0) as bar:
            for r in db.execute(f'SELECT * FROM {table} ORDER BY id'):
                if digest(r['text']) != r['sha']:
                    raise ValueError('Source checksum differs: ' + r['id'])
                tokens = len(model.tokenize_content(r['text']))
                full = model.count_document_tokens(recipe['template_text'].replace('{content}', r['text']))
                stats['maximum_whole_input_tokens'] = max(stats['maximum_whole_input_tokens'], full)
                if full > model.max_length or tokens == 0:
                    possible = len(candidates(r['text'], 'punctuation-lines'))
                    stats['whole_inputs_over_context'] += full > model.max_length
                    stats['over_context_with_no_candidates'] += full > model.max_length and possible == 0
                    stats['zero_content_token_reviews'] += tokens == 0
                    f.write(dumps({'id': r['id'], 'appid': r['appid'], 'text_sha256': r['sha'],
                                   'content_tokens': tokens, 'whole_input_tokens': full, 'candidates': possible}) + '\n')
                bar.update()
                progress.update(bar)
        tmp.replace(run / filename)
        put(db, name + '_counts', stats)
        put(db, name + '_input', {'source_revision':meta(db,'source_revision'),
            'quarantine_revision':meta(db,'quarantine_revision',0),'scope':stats['scope']})
        print(dumps(stats))
        print('A long whole review may fit after segmentation. No-candidate/zero-token cases require an explicit policy decision; no source is dropped.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--include-quarantined',action='store_true',help='Audit all raw sources into context-risks-all.jsonl')
    a=p.parse_args()
    preflight(a.run,a.include_quarantined)
