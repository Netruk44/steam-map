#!/usr/bin/env python3
"""Apply an approved low-compression audit and enable incremental quarantines."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time
from tqdm import tqdm
from common import connect,digest,dumps,meta,put,save,stage,writer,ProgressFile
from compression_audit import ALGORITHM
from compression_rule import MINIMUM_BYTES,MAXIMUM_RATIO_EXCLUSIVE,record,measure
from compression_inputs import active_policy,process_pending,verify
from quarantine import apply_panel


def _approve(run,report,progress):
    config=record();sha=digest(dumps(config));out=run/'compression-policy'/sha
    with writer(run,'compression-policy'),writer(report,'compression'),connect(run) as db:
        active=active_policy(db)
        if active is not None:
            verify(active)
            with stage(db,run,'compression_inputs'):
                checked=process_pending(db,run,active)
            return {'policy_sha256':sha,'already_active':True,'processed_inputs':checked}
        summary=json.loads((report/'summary.json').read_text())
        if summary['status']!='complete' or summary['run']!=str(run):
            raise ValueError('A completed compression audit of this dataset is required')
        if summary['algorithm']!=ALGORITHM:
            raise ValueError('Reviewed compression algorithm/runtime differs')
        if (summary['rule']['minimum_utf8_bytes']!=MINIMUM_BYTES or
                summary['rule']['ratio_below']!=MAXIMUM_RATIO_EXCLUSIVE):
            raise ValueError('Approved rule is >=1024 UTF-8 bytes and ratio strictly below 10%')
        rows=[]
        with (report/summary['candidate_file']).open() as evidence:
            for line in evidence:
                r=json.loads(line)
                if 'very_compressible' in r['reasons']:
                    if digest(r['text'])!=r['text_sha256'] or not measure(r['text'])['quarantine']:
                        raise ValueError('Invalid low-compression source evidence: '+r['id'])
                    rows.append(r)
        if len(rows)!=summary['reason_counts'].get('very_compressible',0):
            raise ValueError('Low-compression candidate count differs from audit')
        out.mkdir(parents=True,exist_ok=True);panel=out/'approved-quarantine.jsonl'
        panel.write_text(''.join(dumps(r)+'\n' for r in rows))
        # Reject a foreign/incomplete cache before applying any quarantine.
        cache_path=report/'measurements.sqlite3'
        with closing(sqlite3.connect(cache_path.as_uri()+'?mode=ro',uri=True)) as cache:
            if json.loads(cache.execute('SELECT value FROM meta WHERE key="algorithm"').fetchone()[0])!=ALGORITHM:
                raise ValueError('Compression measurement cache algorithm differs')
            expected=cache.execute('SELECT COUNT(*) FROM reviewed WHERE scan=?',(summary['scan'],)).fetchone()[0]
            if expected!=summary['eligible_reviews']:raise ValueError('Compression cache no longer matches the reviewed scan')
            reason='Approved highly compressible reviews: >=1024 UTF-8 bytes; zlib level-1 size <10%; policy '+sha
            decision=apply_panel(run,panel,reason) if rows else {'changed_reviews':0,'affected_games':0,'batch':None}
            progress.update({'status':'running','phase':'seeding exact reviewed versions','quarantine':decision})
            seeded=visited=0;cursor=''
            with tqdm(total=expected,desc='Reuse audited compression checks',smoothing=0) as bar:
                while True:
                    batch=cache.execute('SELECT id,sha FROM reviewed WHERE scan=? AND id>? ORDER BY id LIMIT 5000',
                        (summary['scan'],cursor)).fetchall()
                    if not batch:break
                    try:
                        db.execute('BEGIN IMMEDIATE');before=db.total_changes
                        db.executemany('''INSERT OR REPLACE INTO review_compression_checks(review_id,source_sha,policy_sha)
                          SELECT id,sha,? FROM reviews WHERE id=? AND sha=?''',[(sha,rid,body_sha) for rid,body_sha in batch])
                        seeded+=db.total_changes-before;db.commit()
                    except BaseException:
                        db.rollback();raise
                    cursor=batch[-1][0];visited+=len(batch);bar.update(len(batch))
                    progress.update({'status':'running','phase':'seeding exact reviewed versions','checked':visited,'total':expected,'seeded':seeded})
            if visited!=expected:raise ValueError('Reviewed compression membership changed during activation')
        try:
            db.execute('BEGIN IMMEDIATE')
            db.execute('INSERT OR IGNORE INTO input_policies(sha,config) VALUES (?,?)',(sha,dumps(config)))
            policy_id=db.execute('SELECT id FROM input_policies WHERE sha=?',(sha,)).fetchone()[0]
            active={'id':policy_id,'sha':sha,'config':config}
            put(db,'compression_policy',active)
            db.commit()
        except BaseException:
            db.rollback();raise
        with stage(db,run,'compression_inputs'):
            checked=process_pending(db,run,active)
        result={'policy_sha256':sha,'selected_quarantine_reviews':len(rows),'quarantine':decision,
                'reused_exact_review_checks':seeded,'activation_invalidated_games':0,
                'processed_inputs':checked,'upper_ratio_quarantine_enabled':False}
        save(out/'activation.json',result);return result


def approve(run,report=None):
    run=Path(run).resolve();report=Path(report).resolve() if report else run/'compression-audit-v1'
    progress=ProgressFile(run/'compression-policy-activation-progress.json')
    progress.update({'status':'running','phase':'validating approved lower-tail rule'},force=True)
    try:result=_approve(run,report,progress)
    except BaseException as error:
        progress.update({**progress.latest,'status':'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
            'error':f'{type(error).__name__}: {error}'},force=True)
        raise
    progress.update({'status':'complete',**result},force=True);print(dumps(result));return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--report',type=Path)
    args=parser.parse_args();approve(args.run,args.report)
