#!/usr/bin/env python3
"""Explicit, reversible ID+text-hash exclusions from primary model inputs."""
import argparse
import json
from pathlib import Path
import shutil
import time
from tqdm import tqdm
from common import connect, digest, dumps, file_sha, invalidate_game, meta, population, put, save, writer, ProgressFile


def refresh_segment_counts(db):
    # Run the catalogue-wide read after committing exclusions/invalidations.
    # It must never hold the SQLite writer lock while scanning millions of rows.
    counts=dict(db.execute('SELECT outcome,COUNT(*) FROM primary_segments GROUP BY outcome'))
    put(db,'segmentation_counts',counts)
    db.commit()


def apply_panel(run, panel, reason, action='apply', batch_size=100):
    run, panel = Path(run).resolve(), Path(panel).resolve(strict=True)
    if batch_size<1:raise ValueError('Quarantine batch size must be positive')
    if not reason.strip() or action not in ['apply', 'restore']:
        raise ValueError('Explicit reason and apply/restore action required')
    items = [json.loads(line) for line in panel.read_text().splitlines() if line.strip()]
    if not items or len({r['id'] for r in items}) != len(items):
        raise ValueError('Panel must contain distinct review IDs')
    selection = sorted([{'id': r['id'], 'text_sha256': r['text_sha256']} for r in items], key=lambda r:r['id'])
    manifest = {'action': action, 'reason': reason, 'selection': selection, 'input_sha256': file_sha(panel)}
    batch = digest(dumps(manifest))
    with writer(run, 'quarantine'), connect(run) as db:
        evidence = []
        for item in items:
            r = db.execute('SELECT r.*,g.label FROM reviews r JOIN games g USING(appid) WHERE r.id=?', (item['id'],)).fetchone()
            if r is None or r['sha'] != item['text_sha256'] or digest(r['text']) != item['text_sha256']:
                raise ValueError('Panel is stale or source is unknown: ' + item['id'])
            evidence.append({'id':r['id'], 'appid':r['appid'], 'label':r['label'], 'text':r['text'],
                             'text_sha256':r['sha'], 'diagnostics':item})
        # Preserve the input report and raw texts before recording any exclusions.
        out = run / 'quarantine' / batch
        out.mkdir(parents=True, exist_ok=True)
        if not (out / 'input.jsonl').exists():
            shutil.copyfile(panel, out / 'input.jsonl')
        if not (out / 'reviews.jsonl').exists():
            (out / 'reviews.jsonl').write_text(''.join(dumps(row)+'\n' for row in evidence))
        manifest['preflight_counts_at_decision'] = meta(db, 'preflight_counts')
        if (out / 'manifest.json').exists():
            manifest = json.loads((out / 'manifest.json').read_text())
        else:
            save(out / 'manifest.json', manifest)
        changed, affected = 0, set()
        progress=ProgressFile(run/'quarantine-progress.json')
        progress.update({'status':'running','action':action,'batch':batch,'completed':0,'total':len(evidence)},force=True)
        with tqdm(total=len(evidence),desc='Quarantine sources' if action=='apply' else 'Restore sources',smoothing=0) as bar:
            try:
                for start in range(0,len(evidence),batch_size):
                    part=evidence[start:start+batch_size];batch_changed=0;batch_apps=set()
                    try:
                        db.execute('BEGIN IMMEDIATE')
                        db.execute('INSERT OR IGNORE INTO quarantine_batches VALUES (?,?,?)',(batch,time.time(),dumps(manifest)))
                        active=meta(db,'input_policy');compression=meta(db,'compression_policy');density=meta(db,'token_density_policy')
                        for r in part:
                            current=db.execute('SELECT sha FROM reviews WHERE id=?',(r['id'],)).fetchone()
                            if current is None or current[0]!=r['text_sha256']:
                                raise ValueError('Panel became stale during application: '+r['id'])
                            if action=='apply':
                                cursor=db.execute('INSERT OR IGNORE INTO review_quarantine VALUES (?,?,?,?)',
                                    (r['id'],r['text_sha256'],reason,batch))
                            else:
                                cursor=db.execute('DELETE FROM review_quarantine WHERE review_id=? AND text_sha256=?',
                                    (r['id'],r['text_sha256']))
                            row_changed=cursor.rowcount
                            for policy,check_table,status_key in [(active,'review_input_checks','inputs_status'),
                                    (compression,'review_compression_checks','compression_inputs_status'),
                                    (density,'review_token_density_checks','token_density_inputs_status')]:
                                if policy is None:continue
                                if action=='restore':
                                    db.execute('INSERT OR REPLACE INTO review_input_allow VALUES (?,?,?,?)',
                                        (r['id'],r['text_sha256'],policy['sha'],reason))
                                    db.execute('DELETE FROM '+check_table+' WHERE review_id=? AND source_sha=?',
                                        (r['id'],r['text_sha256']))
                                    put(db,status_key,'pending')
                                else:
                                    db.execute('DELETE FROM review_input_allow WHERE review_id=? AND source_sha=? AND policy_sha=?',
                                        (r['id'],r['text_sha256'],policy['sha']))
                            if row_changed:
                                batch_changed+=1;batch_apps.add(r['appid'])
                        for app in batch_apps:invalidate_game(db,app)
                        if batch_changed:
                            put(db,'quarantine_revision',meta(db,'quarantine_revision',0)+1)
                            for phase in ['segmentation','resolve','preflight']:put(db,phase+'_status','pending')
                        put(db,'quarantine_last_batch',batch)
                        db.commit()
                    except BaseException:
                        db.rollback();raise
                    changed+=batch_changed;affected.update(batch_apps);bar.update(len(part))
                    progress.update({'status':'running','action':action,'batch':batch,'completed':bar.n,
                        'total':len(evidence),'changed_reviews':changed,'affected_games':len(affected)})
                if changed:
                    progress.update({**progress.latest,'phase':'refreshing counts without writer lock'})
                    refresh_segment_counts(db)
            except BaseException as error:
                terminal={**progress.latest,'status':'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
                    'error':f'{type(error).__name__}: {error}'}
                progress.update(terminal,force=True);save(out/'result.partial.json',terminal)
                raise
        result = {'action':action,'batch':batch,'changed_reviews':changed,'affected_games':len(affected),
                  **population(db),'evidence_directory':str(out),'raw_reviews_deleted':0,'model_weights_loaded':False}
        save(out / 'result.json',result)
        progress.update({**progress.latest,'status':'complete',**result},force=True)
        print(dumps(result))
        return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['apply','restore'])
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--panel',type=Path,required=True,help='JSONL with id and text_sha256; context-risks.jsonl is accepted')
    p.add_argument('--reason',required=True)
    p.add_argument('--batch-size',type=int,default=100,help='Bounded exclusion/invalidation transactions')
    a=p.parse_args()
    apply_panel(a.run,a.panel,a.reason,a.action,a.batch_size)
