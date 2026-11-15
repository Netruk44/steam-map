#!/usr/bin/env python3
"""Approved, incremental input policy. Raw reviews and segmentation offsets stay immutable."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import time
from tqdm import tqdm
from common import connect,digest,dumps,invalidate_game,meta,put,save,stage,writer,Progress

APPROVED_REASONS = ('drawing_dominated_review','nonword_dominated_review')


def configuration():
    from input_quality import policy_record
    from text_sanitization import record
    detector=policy_record()
    sanitizer={k:v for k,v in record().items() if k!='mode'}
    return {'version':1,'quarantine_reasons':list(APPROVED_REASONS),'detector':detector,
            'sanitizer':sanitizer,'application':'Sanitize before paging; weight by derived content tokens; omit empty derived inputs',
            'restore':'Explicit restores override automatic quarantine for the exact source hash and policy; new versions are rechecked'}


def active_policy(db):
    return meta(db,'input_policy')


def verify_policy(active):
    if active['config'] != configuration():
        raise ValueError('Approved input policy differs from this runtime/implementation; reactivate a reviewed policy before processing new inputs')


def pending_query():
    return '''FROM reviews r INDEXED BY reviews_source_versions LEFT JOIN review_input_checks c ON c.review_id=r.id
      WHERE (c.review_id IS NULL OR c.source_sha!=r.sha OR c.policy_id!=?)
      AND NOT EXISTS(SELECT 1 FROM review_quarantine q WHERE q.review_id=r.id AND q.text_sha256=r.sha)'''


def quarantine_batch(db,run,rows,active,reason=None):
    """Caller owns the write transaction and has revalidated every source version."""
    if not rows:return 0
    reason=reason or 'Approved input quality: >75% non-word or drawing dominated; policy '+active['sha']
    manifest={'action':'apply','reason':reason,'policy_sha256':active['sha'],
              'selection':sorted([{'id':r['id'],'text_sha256':r['sha']} for r in rows],key=lambda r:r['id'])}
    batch=digest(dumps(manifest));out=Path(run)/'quarantine'/batch;out.mkdir(parents=True,exist_ok=True)
    evidence=[{'id':r['id'],'appid':r['appid'],'text_sha256':r['sha'],'text':r['text'],
               'diagnostics':r['diagnostics']} for r in rows]
    if not (out/'manifest.json').exists():
        save(out/'manifest.json',manifest)
        (out/'input.jsonl').write_text(''.join(dumps(x)+'\n' for x in manifest['selection']))
        (out/'reviews.jsonl').write_text(''.join(dumps(x)+'\n' for x in evidence))
    db.execute('INSERT OR IGNORE INTO quarantine_batches VALUES (?,?,?)',(batch,time.time(),dumps(manifest)))
    changed=0
    for r in rows:
        changed+=db.execute('INSERT OR IGNORE INTO review_quarantine VALUES (?,?,?,?)',(r['id'],r['sha'],reason,batch)).rowcount
    if changed:
        put(db,'quarantine_revision',meta(db,'quarantine_revision',0)+1)
        put(db,'quarantine_last_batch',batch)
    return changed


def process_pending(db,run,active,batch_size=500):
    from input_quality import metrics,reasons
    from text_sanitization import sanitize_excessive_marks
    verify_policy(active)
    total=db.execute('SELECT COUNT(*) '+pending_query(),(active['id'],)).fetchone()[0]
    counts={'checked_reviews':0,'quarantined_reviews':0,'sanitized_reviews':0,'empty_sanitized_reviews':0,
            'invalidated_games':0,'stale_reviews':0}
    affected_all=set();cursor='';progress=Progress(run,'inputs')
    with tqdm(total=total,desc='Check new review inputs',smoothing=0) as bar:
        while True:
            ids=[r[0] for r in db.execute('SELECT r.id '+pending_query()+' AND r.id>? ORDER BY r.id LIMIT ?',
                (active['id'],cursor,batch_size))]
            if not ids:break
            cursor=ids[-1];planned=[]
            for key in ids:
                row=db.execute('SELECT * FROM reviews WHERE id=?',(key,)).fetchone()
                if row is None:continue
                r=dict(row)
                if digest(r['text'])!=r['sha']:raise ValueError('Source checksum differs: '+key)
                measured=metrics(r['text']);found=reasons(measured)
                cleaned=sanitize_excessive_marks(r['text']) if not r['text'].isascii() else None
                r.update(diagnostics={'metrics':measured,'reasons':found},cleaned=cleaned,
                         quarantine=any(x in APPROVED_REASONS for x in found))
                planned.append(r)
            try:
                db.execute('BEGIN IMMEDIATE')
                if active_policy(db)!=active:raise ValueError('Input policy changed while checks were running')
                valid=[]
                for r in planned:
                    current=db.execute('SELECT sha FROM primary_reviews WHERE id=?',(r['id'],)).fetchone()
                    if current is None or current[0]!=r['sha']:
                        counts['stale_reviews']+=1;continue
                    prior=db.execute('SELECT source_sha,policy_id FROM review_input_checks WHERE review_id=?',(r['id'],)).fetchone()
                    if prior is not None and tuple(prior)==(r['sha'],active['id']):continue
                    if r['cleaned']:
                        d=r['cleaned']
                        db.execute('INSERT OR REPLACE INTO review_input_transforms VALUES (?,?,?,?,?,?)',
                            (r['id'],r['sha'],active['sha'],d['sanitized_text'],d['sanitized_text_sha256'],dumps({k:v for k,v in d.items() if k!='embedding_generated'})))
                        counts['sanitized_reviews']+=1
                        counts['empty_sanitized_reviews']+=d['status']=='empty_after_sanitization'
                    db.execute('INSERT OR REPLACE INTO review_input_checks VALUES (?,?,?)',(r['id'],r['sha'],active['id']))
                    allowed=db.execute('SELECT 1 FROM review_input_allow WHERE review_id=? AND source_sha=? AND policy_sha=?',(r['id'],r['sha'],active['sha'])).fetchone()
                    if allowed:r['quarantine']=False
                    valid.append(r)
                added=quarantine_batch(db,run,[r for r in valid if r['quarantine']],active)
                counts['quarantined_reviews']+=added
                for app in {r['appid'] for r in valid if r['quarantine'] or r['cleaned']}:
                    invalidate_game(db,app);affected_all.add(app)
                counts['checked_reviews']+=len(valid);counts['invalidated_games']=len(affected_all)
                if added:
                    for phase in ['segmentation','resolve','preflight']:put(db,phase+'_status','pending')
                db.commit()
            except BaseException:
                db.rollback();raise
            bar.update(len(ids));progress.update(bar,**counts)
    if counts['quarantined_reviews']:
        put(db,'segmentation_counts',dict(db.execute('SELECT outcome,COUNT(*) FROM primary_segments GROUP BY outcome')))
    put(db,'inputs_counts',counts);db.commit()
    progress.reporter.update({**progress.reporter.latest,'completed':bar.n,'total':total,**counts})
    return counts


def reconcile(run):
    """Preflight/explicit preparation step; does not enable unconfigured policies."""
    from compression_inputs import reconcile as compression_reconcile
    compression_reconcile(run)
    with closing(connect(run,readonly=True)) as check:
        active=active_policy(check)
    result=None
    if active is not None:
        with writer(run,'input-policy'),connect(run) as db:
            active=active_policy(db)
            with stage(db,run,'inputs'):
                result=process_pending(db,run,active)
    from token_density_inputs import reconcile as density_reconcile
    density_reconcile(run)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    args=parser.parse_args()
    print(dumps(reconcile(args.run)))
