#!/usr/bin/env python3
"""Explicit, reversible ID+text-hash exclusions from primary model inputs."""
import argparse
import json
from pathlib import Path
import shutil
import time
from tqdm import tqdm
from common import connect, digest, dumps, file_sha, invalidate_game, meta, population, put, save, writer


def apply_panel(run, panel, reason, action='apply'):
    run, panel = Path(run).resolve(), Path(panel).resolve(strict=True)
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
        try:
            db.execute('INSERT OR IGNORE INTO quarantine_batches VALUES (?,?,?)', (batch,time.time(),dumps(manifest)))
            for r in tqdm(evidence, desc='Quarantine sources' if action=='apply' else 'Restore sources', smoothing=0):
                if action=='apply':
                    cursor=db.execute('INSERT OR IGNORE INTO review_quarantine VALUES (?,?,?,?)',
                        (r['id'],r['text_sha256'],reason,batch))
                else:
                    cursor=db.execute('DELETE FROM review_quarantine WHERE review_id=? AND text_sha256=?', (r['id'],r['text_sha256']))
                if cursor.rowcount:
                    changed += 1
                    affected.add(r['appid'])
            for app in affected:
                invalidate_game(db,app)
            if changed:
                put(db,'quarantine_revision',meta(db,'quarantine_revision',0)+1)
                put(db,'segmentation_status','pending')
                put(db,'resolve_status','pending')
                put(db,'preflight_status','pending')
                put(db,'segmentation_counts',dict(db.execute('SELECT outcome,COUNT(*) FROM primary_segments GROUP BY outcome')))
            put(db,'quarantine_last_batch',batch)
            db.commit()
        except BaseException:
            db.rollback()
            raise
        result = {'action':action,'batch':batch,'changed_reviews':changed,'affected_games':len(affected),
                  **population(db),'evidence_directory':str(out),'raw_reviews_deleted':0,'model_weights_loaded':False}
        save(out / 'result.json',result)
        print(dumps(result))
        return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['apply','restore'])
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--panel',type=Path,required=True,help='JSONL with id and text_sha256; context-risks.jsonl is accepted')
    p.add_argument('--reason',required=True)
    a=p.parse_args()
    apply_panel(a.run,a.panel,a.reason,a.action)
