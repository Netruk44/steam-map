#!/usr/bin/env python3
"""Prepare reviews for segmentation and optionally write diagnostic reports."""
import argparse
from pathlib import Path
import sys
from tqdm import tqdm
from common import connect, digest, dumps, meta, primary_tables, put, stage, writer, Progress
from shared.embedding_contract import review_template, tokenizer_model


def preflight(run, include_quarantined=False):
    run = run.resolve()
    name = 'preflight_all' if include_quarantined else 'preflight'
    with writer(run, 'preflight'), connect(run) as db, stage(db, run, name):
        model, recipe = tokenizer_model(run)
        template = review_template(db, recipe)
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
                full = model.count_document_tokens(template.replace('{content}', r['text']))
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


def main(*, default_reports=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--include-quarantined',action='store_true',help='Include already quarantined versions; quality and context reports use separate all-source outputs')
    p.add_argument('--reports', '--checks', nargs='?', const='all', choices=['all','quality','context'],
                   default=default_reports,
                   help='Also write diagnostic reports after applying the policies; --reports alone writes both')
    p.add_argument('--quality-output',type=Path,help='Default RUN/input-quality-audit (or -all)')
    p.add_argument('--quality-batch-size',type=int,default=1000,help='Bounded source read/cache checkpoint size')
    a=p.parse_args()
    if a.quality_batch_size < 1:
        p.error('quality-batch-size must be positive')
    if a.reports is None and (a.include_quarantined or a.quality_output is not None or a.quality_batch_size != 1000):
        p.error('Report options require --reports')
    from review_inputs import reconcile
    result = reconcile(a.run, apply_defaults=True)
    if a.reports is None:
        print(dumps(result))
    if a.reports in ['all','quality']:
        from quality_audit import audit
        audit(a.run,a.include_quarantined,a.quality_output,a.quality_batch_size)
    if a.reports in ['all','context']:
        preflight(a.run,a.include_quarantined)


if __name__ == '__main__':
    main(default_reports='all')
