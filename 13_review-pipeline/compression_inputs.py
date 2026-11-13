"""Incremental approved compression quarantines, independent of Unicode sanitization."""
from contextlib import closing
from tqdm import tqdm
from common import connect,digest,invalidate_game,meta,put,stage,writer,Progress
from compression_rule import MINIMUM_BYTES,record,measure


def active_policy(db):
    return meta(db,'compression_policy')


def verify(active):
    if active['config']!=record():
        raise ValueError('Approved compression policy/runtime differs; review a policy migration explicitly')


def pending_query():
    return '''FROM reviews r WHERE LENGTH(CAST(r.text AS BLOB))>=?
      AND NOT EXISTS(SELECT 1 FROM review_quarantine q WHERE q.review_id=r.id AND q.text_sha256=r.sha)
      AND NOT EXISTS(SELECT 1 FROM review_compression_checks c
        WHERE c.review_id=r.id AND c.source_sha=r.sha AND c.policy_sha=?)'''


def process_pending(db,run,active,batch_size=100):
    from review_inputs import quarantine_batch
    verify(active)
    arguments=(MINIMUM_BYTES,active['sha'])
    total=db.execute('SELECT COUNT(*) '+pending_query(),arguments).fetchone()[0]
    counts={'checked_reviews':0,'quarantined_reviews':0,'invalidated_games':0,'stale_reviews':0}
    progress=Progress(run,'compression_inputs');affected=set();cursor=0
    with tqdm(total=total,desc='Check review compressibility',smoothing=0) as bar:
        while True:
            rows=db.execute('SELECT r.rowid AS position,r.* '+pending_query()+
                ' AND r.rowid>? ORDER BY r.rowid LIMIT ?',(*arguments,cursor,batch_size)).fetchall()
            if not rows:break
            cursor=rows[-1]['position'];planned=[]
            for row in rows:
                r=dict(row)
                if digest(r['text'])!=r['sha']:raise ValueError('Source checksum differs: '+r['id'])
                measured=measure(r['text'])
                r.update(quarantine=measured['quarantine'],diagnostics={'compression':measured,
                    'reasons':['highly_compressible_review'] if measured['quarantine'] else []})
                planned.append(r)
            try:
                db.execute('BEGIN IMMEDIATE')
                if active_policy(db)!=active:raise ValueError('Compression policy changed during checks')
                valid=[]
                for r in planned:
                    current=db.execute('SELECT sha FROM primary_reviews WHERE id=?',(r['id'],)).fetchone()
                    if current is None or current[0]!=r['sha']:
                        counts['stale_reviews']+=1;continue
                    if db.execute('SELECT 1 FROM review_compression_checks WHERE review_id=? AND source_sha=? AND policy_sha=?',
                        (r['id'],r['sha'],active['sha'])).fetchone():continue
                    db.execute('INSERT OR REPLACE INTO review_compression_checks VALUES (?,?,?)',(r['id'],r['sha'],active['sha']))
                    if db.execute('SELECT 1 FROM review_input_allow WHERE review_id=? AND source_sha=? AND policy_sha=?',
                        (r['id'],r['sha'],active['sha'])).fetchone():r['quarantine']=False
                    valid.append(r)
                reason='Approved highly compressible input: >=1024 UTF-8 bytes and zlib level-1 size <10%; policy '+active['sha']
                counts['quarantined_reviews']+=quarantine_batch(db,run,[r for r in valid if r['quarantine']],active,reason)
                for app in {r['appid'] for r in valid if r['quarantine']}:
                    invalidate_game(db,app);affected.add(app)
                counts['checked_reviews']+=len(valid);counts['invalidated_games']=len(affected)
                if any(r['quarantine'] for r in valid):
                    for phase in ['segmentation','resolve','preflight']:put(db,phase+'_status','pending')
                db.commit()
            except BaseException:
                db.rollback();raise
            bar.update(len(rows));progress.update(bar,**counts)
    if counts['quarantined_reviews']:
        put(db,'segmentation_counts',dict(db.execute('SELECT outcome,COUNT(*) FROM primary_segments GROUP BY outcome')))
    put(db,'compression_inputs_counts',counts);db.commit();progress.update(bar,**counts)
    return counts


def reconcile(run):
    with closing(connect(run,readonly=True)) as check:
        active=active_policy(check)
    if active is None:return None
    with writer(run,'compression-policy'),connect(run) as db:
        active=active_policy(db)
        with stage(db,run,'compression_inputs'):
            return process_pending(db,run,active)
