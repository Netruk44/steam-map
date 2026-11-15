#!/usr/bin/env python3
"""Incremental approved token-density quarantine on effective review text."""
import argparse
from contextlib import closing
from pathlib import Path
from tqdm import tqdm
from common import connect,digest,dumps,invalidate_game,meta,put,save,stage,writer,Progress
from token_density_rule import MINIMUM_BYTES,record,measure


def active_policy(db):
    return meta(db,'token_density_policy')


def configuration(db,run):
    from shared.embedding_contract import tokenizer_model
    model,_=tokenizer_model(run)
    return model,record(model.get_provenance(),(meta(db,'input_policy') or {}).get('sha'))


def query(db):
    sanitizer=(meta(db,'input_policy') or {}).get('sha','')
    return '''FROM reviews r LEFT JOIN review_input_transforms t
      ON t.review_id=r.id AND t.source_sha=r.sha AND t.policy_sha=?
      WHERE LENGTH(CAST(r.text AS BLOB))>=?
      AND NOT EXISTS(SELECT 1 FROM review_quarantine q WHERE q.review_id=r.id AND q.text_sha256=r.sha)
      AND NOT EXISTS(SELECT 1 FROM review_token_density_checks c WHERE c.review_id=r.id
        AND c.source_sha=r.sha AND c.input_sha=COALESCE(t.sha,r.sha) AND c.policy_sha=?)''',sanitizer


def process_pending(db,run,active,batch_size=256):
    from review_inputs import quarantine_batch
    from shared.tokenization import TokenCounts
    sql,sanitizer=query(db);args=(sanitizer,MINIMUM_BYTES,active['sha'])
    if (meta(db,'input_policy') or {}).get('sha')!=active['config']['sanitizer_policy_sha256']:
        raise ValueError('Token-density sanitizer policy changed; explicit migration required')
    total=db.execute('SELECT COUNT(*) '+sql,args).fetchone()[0]
    counts={'checked_reviews':0,'quarantined_reviews':0,'invalidated_games':0,'stale_reviews':0,'model_weights_loaded':False}
    progress=Progress(run,'token_density_inputs');affected=set();cursor=0
    model,config=configuration(db,run)
    if config!=active['config']:raise ValueError('Approved token-density tokenizer/rule differs; explicit migration required')
    counter=TokenCounts(model,batch_size)
    with tqdm(total=total,desc='Check review token density',smoothing=0) as bar:
        while True:
            rows=db.execute('''SELECT r.rowid AS position,r.*,COALESCE(t.text,r.text) AS effective_text,
              COALESCE(t.sha,r.sha) AS input_sha '''+sql+' AND r.rowid>? ORDER BY r.rowid LIMIT ?',
              (*args,cursor,batch_size)).fetchall()
            if not rows:break
            cursor=rows[-1]['position'];planned=[dict(r) for r in rows]
            for r in planned:
                if digest(r['text'])!=r['sha'] or digest(r['effective_text'])!=r['input_sha']:
                    raise ValueError('Source/input checksum differs: '+r['id'])
            bodies={r['input_sha']:r['effective_text'] for r in planned if len(r['effective_text'].encode())>=MINIMUM_BYTES}
            tokens=dict(zip(bodies,counter.counts(list(bodies.values()),content=True)))
            for r in planned:
                m=measure(r['effective_text'],tokens.get(r['input_sha']))
                r.update(quarantine=m['quarantine'],measurement=m,diagnostics={'token_density':m,
                    'input_sha256':r['input_sha'],'effective_text':r['effective_text'],
                    'reasons':['high_token_density_review'] if m['quarantine'] else []})
            # Tokenization and source reads never hold the SQLite writer lock.
            for start in range(0,len(planned),100):
                try:
                    db.execute('BEGIN IMMEDIATE')
                    if active_policy(db)!=active or (meta(db,'input_policy') or {}).get('sha','')!=sanitizer:
                        raise ValueError('Input policy changed during token-density checks')
                    valid=[]
                    for r in planned[start:start+100]:
                        current=db.execute('''SELECT r.sha,COALESCE(t.sha,r.sha) FROM primary_reviews r
                          LEFT JOIN review_input_transforms t ON t.review_id=r.id AND t.source_sha=r.sha AND t.policy_sha=?
                          WHERE r.id=?''',(sanitizer,r['id'])).fetchone()
                        if current is None or tuple(current)!=(r['sha'],r['input_sha']):
                            counts['stale_reviews']+=1;continue
                        m=r['measurement']
                        db.execute('INSERT OR REPLACE INTO review_token_density_checks VALUES (?,?,?,?,?,?)',
                            (r['id'],r['sha'],r['input_sha'],active['sha'],m['utf8_bytes'],m['content_tokens']))
                        if db.execute('SELECT 1 FROM review_input_allow WHERE review_id=? AND source_sha=? AND policy_sha=?',
                            (r['id'],r['sha'],active['sha'])).fetchone():r['quarantine']=False
                        valid.append(r)
                    excluded=[r for r in valid if r['quarantine']]
                    reason='Approved token density: effective review >=1024 UTF-8 bytes and >0.5 content tokens/byte; policy '+active['sha']
                    added=quarantine_batch(db,run,excluded,active,reason)
                    counts['quarantined_reviews']+=added
                    apps={r['appid'] for r in excluded}
                    for app in apps:
                        invalidate_game(db,app);affected.add(app)
                    counts['checked_reviews']+=len(valid);counts['invalidated_games']=len(affected)
                    if added:
                        for phase in ['segmentation','resolve','preflight']:put(db,phase+'_status','pending')
                    db.commit()
                    bar.update(len(planned[start:start+100]));progress.update(bar,**counts)
                except BaseException:
                    db.rollback();raise
    if counts['quarantined_reviews']:
        put(db,'segmentation_counts',dict(db.execute('SELECT outcome,COUNT(*) FROM primary_segments GROUP BY outcome')))
    put(db,'token_density_inputs_counts',counts);db.commit();progress.update(bar,**counts)
    return counts


def reconcile(run,activate=False):
    run=Path(run).resolve()
    with closing(connect(run,readonly=True)) as check:
        active=active_policy(check)
    if active is None and not activate:return None
    with writer(run,'token-density-policy'),connect(run) as db:
        with stage(db,run,'token_density_inputs'):
            if activate and active_policy(db) is None:
                _,config=configuration(db,run);sha=digest(dumps(config))
                db.execute('INSERT OR IGNORE INTO input_policies(sha,config) VALUES (?,?)',(sha,dumps(config)))
                active={'id':db.execute('SELECT id FROM input_policies WHERE sha=?',(sha,)).fetchone()[0],'sha':sha,'config':config}
                put(db,'token_density_policy',active);db.commit()
            active=active_policy(db)
            out=run/'token-density-policy'/active['sha'];out.mkdir(parents=True,exist_ok=True)
            save(out/'policy.json',active)
            result=process_pending(db,run,active)
        return {'policy_sha256':active['sha'],**result}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--activate',action='store_true',help='Enable the explicitly approved >=1 KiB, >0.5 tokens/byte rule')
    a=p.parse_args()
    if a.activate:
        from review_inputs import reconcile as existing_checks
        existing_checks(a.run)
    print(dumps(reconcile(a.run,a.activate)))
