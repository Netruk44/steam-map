#!/usr/bin/env python3
"""Real-model integration check on a new bounded sidecar, never production."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from common import SCHEMA, SOURCE_SCHEMA, QUARANTINE_SCHEMA, connect, digest, dumps, meta, put, save


def verify(args):
    run, output = args.run.resolve(), args.output.resolve()
    if output.exists() or output == run:
        raise ValueError('Use a new validation directory')
    output.mkdir(parents=True)
    child = output/'dataset'
    child.mkdir()
    repo = Path(__file__).resolve().parents[1]
    bank = repo/'13_review-pipeline/outputs'
    panel = json.loads((bank/'throughput-decode-ablation-v1/panel.json').read_text())['cases']
    diagnostics = json.loads((bank/'throughput-worker-holdout-v1/panel.json').read_text())['cases']
    old_rows = json.loads((bank/'throughput-worker-catalogue-neighborhood-v1/5x4-1-uniform.json').read_text())['rows']
    partial = next(r for r in old_rows if 'retry-0' in r['attempts'])
    complete = next(r for r in old_rows if r['id'] != partial['id'])
    ids = list(dict.fromkeys([c['id'] for c in panel] +
        [c['id'] for group in ['long', 'retry'] for c in [c for c in diagnostics if group in c['groups']][:8]] +
        [partial['id'], complete['id']]))
    with connect(run, readonly=True) as old:
        counts = {t: old.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in ['attempts', 'segments']}
        if meta(old, 'segmentation_status') != 'interrupted':
            raise ValueError('Production must remain paused')
        shutil.copytree(run/'assets', child/'assets', ignore=shutil.ignore_patterns('__pycache__'))
        rows = [dict(old.execute('SELECT * FROM primary_reviews WHERE id=?', (key,)).fetchone()) for key in ids]
        quarantined = dict(old.execute('SELECT r.* FROM reviews r JOIN review_quarantine q ON q.review_id=r.id AND q.text_sha256=r.sha LIMIT 1').fetchone())
        all_rows = rows+[quarantined]
        target = sqlite3.connect(child/'pipeline.sqlite3')
        target.executescript(SCHEMA+SOURCE_SCHEMA+QUARANTINE_SCHEMA)
        for appid in sorted({r['appid'] for r in all_rows}):
            game = dict(old.execute('SELECT * FROM games WHERE appid=?', (appid,)).fetchone())
            target.execute('INSERT INTO games VALUES (?,?,?,?,?)', tuple(game[k] for k in ['appid','label','total_reviews','review_score','details']))
        for r in all_rows:
            target.execute('INSERT INTO reviews(id,appid,recommendationid,text,sha,source_import) VALUES (?,?,?,?,?,?)',
                tuple(r[k] for k in ['id','appid','recommendationid','text','sha','source_import']))
        target.execute('INSERT INTO quarantine_batches VALUES (?,?,?)', ('validation', time.time(), '{}'))
        target.execute('INSERT INTO review_quarantine VALUES (?,?,?,?)',
            (quarantined['id'], quarantined['sha'], 'Retain explicit source quarantine in bounded validation', 'validation'))
        for key in ['assets','schema_version','source_scope','source_revision','source_sync_status','segmentation_config']:
            put(target,key,meta(old,key))
        put(target,'snapshot_status','complete')
        put(target,'snapshot',{'reviews':len(all_rows),'validation_fixture':True,'source':str(run)})
        put(target,'segmentation_status','interrupted')
        for name in ['greedy','retry-0']:
            target.execute('INSERT INTO attempts VALUES (?,?,?,?)', (partial['id'],'moe',name,dumps(partial['attempts'][name])))
        for name, value in complete['attempts'].items():
            target.execute('INSERT INTO attempts VALUES (?,?,?,?)',(complete['id'],'moe',name,dumps(value)))
        decision = complete['decision'].copy()
        decision['target']['outside_training_length_range'] = None
        decision['selected_attempt'] = 'moe:'+decision['selected_condition']
        target.execute('INSERT INTO segments VALUES (?,?,?,?,?)',(complete['id'],dumps(decision['offsets']),
            'unresolved' if decision['still_flagged'] else 'accepted',decision['selected_attempt'],dumps(decision)))
        target.commit()
        prior_attempts = [tuple(r) for r in target.execute('SELECT * FROM attempts ORDER BY review_id,pass,name')]
        prior_selection = target.execute('SELECT * FROM segments').fetchone()
        target.close()
    save(output/'sources.json',{'primary_ids':ids,'quarantined_id':quarantined['id'],
        'partial_review_id':partial['id'],'completed_review_id':complete['id']})

    command = [sys.executable,'-u',str(repo/'13_review-pipeline/segment.py'),'--run',str(child),'--workers','5','--batch-size','4']
    def execute(name, interrupt=False, extra=None):
        with (output/f'{name}.log').open('w') as log:
            process = subprocess.Popen(command+(extra or []),cwd=repo,stdout=log,stderr=subprocess.STDOUT)
            try:
                if interrupt:
                    limit = time.monotonic()+180
                    while process.poll() is None:
                        with sqlite3.connect((child/'pipeline.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
                            new_count = db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0]
                        if new_count >= len(prior_attempts)+20:
                            process.send_signal(signal.SIGINT)
                            break
                        if time.monotonic() > limit:
                            raise RuntimeError('Timed out waiting for initial GPU attempts')
                        time.sleep(.1)
                code = process.wait(timeout=180)
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=60)
        return code

    first_code = execute('interrupted', interrupt=True)
    with connect(child,readonly=True) as db:
        if meta(db,'segmentation_status') != 'interrupted':
            raise ValueError('SIGINT failed to leave an interrupted, resumable stage')
        checkpoint = [tuple(r) for r in db.execute('SELECT * FROM attempts ORDER BY review_id,pass,name')]
        incomplete = db.execute('SELECT COUNT(*) FROM primary_reviews r LEFT JOIN segments s ON s.review_id=r.id WHERE s.review_id IS NULL').fetchone()[0]
        if not incomplete or len(checkpoint) <= len(prior_attempts):
            raise ValueError('Integration interruption did not exercise partial progress')
    if execute('resumed') != 0:
        raise ValueError('Production CLI resume failed; inspect resumed.log')
    if execute('completed-noop',extra=['--workers','3','--batch-size','2']) != 0:
        raise ValueError('Completed run was not idempotent after changing execution counts')
    with connect(child,readonly=True) as db:
        if meta(db,'segmentation_status') != 'complete':
            raise ValueError('Resumed stage incomplete')
        attempts = {(r['review_id'],r['pass'],r['name']):r['data'] for r in db.execute('SELECT * FROM attempts')}
        for row in prior_attempts+checkpoint:
            if attempts[row[:3]] != row[3]:
                raise ValueError('An already saved attempt changed during resume')
        if tuple(db.execute('SELECT * FROM segments WHERE review_id=?',(complete['id'],)).fetchone()) != tuple(prior_selection):
            raise ValueError('Previously selected review was overwritten')
        if db.execute('SELECT COUNT(*) FROM attempts WHERE review_id=?',(quarantined['id'],)).fetchone()[0]:
            raise ValueError('Quarantined source was processed')
        sys.path.insert(0,str(child/'assets/vendor'))
        from llm_constraints import candidates, ids_to_offsets, reconstruct
        from moe_target_math import prediction,target_retry
        from moe_temperature_math import case_seed
        config=meta(db,'segmentation_config')
        fit=json.loads((child/'assets/config/calibration.json').read_text())['fit']
        validated=0
        for case in rows:
            positions=candidates(case['text'],'punctuation-lines')
            values={name:json.loads(value) for (key,phase,name),value in attempts.items() if key==case['id'] and phase=='moe'}
            for name,result in values.items():
                if 'raw_response' in result:
                    if ids_to_offsets(result['raw_response'],positions)!=result['offsets']:
                        raise ValueError('Invalid boundary IDs')
                    seed=0 if name=='greedy' else int(name.split('-')[1])
                    if result['seed']!=seed or result['temperature']!=(0. if name=='greedy' else .7) or result['effective_case_seed']!=case_seed(seed,case['id']):
                        raise ValueError('Wrong temperature or per-review seed')
                if ''.join(c['text'] for c in reconstruct(case['text'],result['offsets'])).encode()!=case['text'].encode():
                    raise ValueError('Source coverage changed')
                validated+=1
            target=prediction(fit,0,len(positions),'global');target['outside_training_length_range']=None
            expected=target_retry(values,target,['retry-0','retry-1'],budget=2,
                relative_tolerance=config['relative_tolerance'],absolute_tolerance=config['absolute_tolerance'],require_within_band=True)
            expected['selected_attempt']='moe:'+expected['selected_condition']
            selection=db.execute('SELECT * FROM segments WHERE review_id=?',(case['id'],)).fetchone()
            if json.loads(selection['data'])!=expected:
                raise ValueError('Selection policy changed')
        final_counts=dict(db.execute('SELECT outcome,COUNT(*) FROM primary_segments GROUP BY outcome'))
    with connect(run,readonly=True) as production:
        after={t:production.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in counts}
        if counts!=after or meta(production,'segmentation_status')!='interrupted':
            raise ValueError('Production was modified')
    result={'status':'passed','primary_reviews':len(rows),'quarantined_reviews':1,
        'model_attempts_replayed':validated,'initial_process_exit_code':first_code,
        'interrupted_attempts_preserved':len(checkpoint),'prior_attempts_preserved':len(prior_attempts),
        'pending_reviews_after_interrupt':incomplete,'outcomes':final_counts,
        'completed_selection_preserved':True,'production_counts_unchanged':counts,
        'production_status':'interrupted','workers':5,'batch_size':4}
    save(output/'validation.json',result)
    print(dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    verify(p.parse_args())
