#!/usr/bin/env python3
"""Apply an approved audit and enable automatic versioned input processing."""
import argparse
from contextlib import closing
import json
import sqlite3
from pathlib import Path
from common import connect,digest,dumps,meta,put,save,writer,stage,ProgressFile
from quarantine import apply_panel
from review_inputs import configuration,process_pending,APPROVED_REASONS


def validate_cache(cache_path,active):
    """Validate trusted classifier decisions and the unchanged sanitizer detection gate."""
    with closing(sqlite3.connect(Path(cache_path).as_uri()+'?mode=ro',uri=True)) as cache:
        audited=json.loads(cache.execute('SELECT value FROM meta WHERE key="policy"').fetchone()[0])
    detector={k:v for k,v in audited.items() if k!='sanitization_drafts'}
    if detector!=active['config']['detector']:
        raise ValueError('Audit cache detector/runtime differs; cannot seed input checks')
    old=audited.get('sanitization_drafts');new=active['config']['sanitizer']
    if old is None or old['version'] not in [1,2] or new['version']!=2:
        raise ValueError('Unrecognized sanitizer gate; a new audit is required')
    for key in ['minimum_mark_run','removable_ranges','normalization']:
        if old[key]!=new[key]:raise ValueError('Sanitizer gate changed; cannot seed negative results')


def seed_audited_negatives(db,cache_path,active):
    """Reuse only exact negative decisions. Positive/derived results are rechecked."""
    validate_cache(cache_path,active)
    db.execute('ATTACH DATABASE ? AS audited_inputs',(Path(cache_path).resolve().as_uri()+'?mode=ro',))
    before=db.total_changes
    db.execute('''INSERT OR REPLACE INTO review_input_checks(review_id,source_sha,policy_id)
      SELECT r.id,r.sha,? FROM primary_reviews r JOIN audited_inputs.checks c ON c.text_sha=r.sha
      WHERE c.result='' ''',(active['id'],))
    return db.total_changes-before


def _activate(run,report,progress):
    run,report=Path(run).resolve(),Path(report).resolve()
    summary=json.loads((report/'summary.json').read_text())
    if summary['status']!='complete' or summary['run']!=str(run):raise ValueError('A complete audit of this dataset is required')
    config=configuration();detector=config['detector']
    if detector!={k:v for k,v in summary['policy'].items() if k!='sanitization_drafts'}:
        raise ValueError('Reviewed detector differs from the current policy')
    # The sanitizer used to refresh these drafts must be exactly the reviewed one.
    reviewed={k:v for k,v in summary['policy']['sanitization_drafts'].items() if k!='mode'}
    if reviewed!=config['sanitizer']:raise ValueError('Reviewed sanitizer differs from the implementation')
    policy_sha=digest(dumps(config));out=run/'input-policy'/policy_sha;out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for line in (report/summary['candidate_file']).open():
        r=json.loads(line)
        if any(x in APPROVED_REASONS for x in r['reasons']):rows.append(r)
    panel=out/'approved-quarantine.jsonl'
    panel.write_text(''.join(dumps(r)+'\n' for r in rows))
    with writer(run,'input-policy'),connect(run) as db:
        prior=meta(db,'input_policy')
        if prior is not None and prior['sha']==policy_sha:
            with stage(db,run,'inputs'):
                processed=process_pending(db,run,prior)
            return {'policy_sha256':policy_sha,'already_active':True,'processed_inputs':processed}
        if meta(db,'source_revision')!=summary['source_revision_end']:raise ValueError('Source was refreshed after the audit; rerun preflight first')
        if prior is not None and prior['sha']!=policy_sha:raise ValueError('A different input policy is already active; review a version migration explicitly')
        db.execute('INSERT OR IGNORE INTO input_policies(sha,config) VALUES (?,?)',(policy_sha,dumps(config)))
        policy_id=db.execute('SELECT id FROM input_policies WHERE sha=?',(policy_sha,)).fetchone()[0]
        db.commit();active={'id':policy_id,'sha':policy_sha,'config':config}
        cache_path=summary.get('classification_cache_origin') or summary.get('cache_path')
        if not cache_path:raise ValueError('The completed audit needs its exact-text cache to enable this existing catalogue')
        validate_cache(cache_path,active)
        # This decision preserves full input and source evidence and exact hashes.
        quarantined=(apply_panel(run,panel,'Approved >75% non-word/drawing input policy '+policy_sha)
            if rows else {'action':'apply','batch':None,'changed_reviews':0,'affected_games':0})
        progress.update({'status':'running','phase':'seeding checked source versions','quarantined_reviews':quarantined['changed_reviews']})
        try:
            db.execute('BEGIN IMMEDIATE')
            seeded=seed_audited_negatives(db,cache_path,active)
            # Versions explicitly quarantined by this decision are checked too;
            # restoring the same version is an explicit override, not re-quarantine.
            for r in rows:
                current=db.execute('SELECT sha FROM reviews WHERE id=?',(r['id'],)).fetchone()
                if current is None or current[0]!=r['text_sha256']:raise ValueError('Approved panel became stale: '+r['id'])
            db.executemany('INSERT OR REPLACE INTO review_input_checks VALUES (?,?,?)',
                [(r['id'],r['text_sha256'],active['id']) for r in rows])
            put(db,'input_policy',active)
            db.commit()
        except BaseException:
            db.rollback();raise
        finally:
            if any(r[1]=='audited_inputs' for r in db.execute('PRAGMA database_list')):db.execute('DETACH DATABASE audited_inputs')
        progress.update({'status':'running','phase':'sanitizing pending versions','seeded_checks':seeded})
        with stage(db,run,'inputs'):
            processed=process_pending(db,run,active)
        result={'policy_sha256':policy_sha,'selected_quarantine_reviews':len(rows),'quarantine':quarantined,
                'seeded_unchanged_negative_checks':seeded,'processed_inputs':processed,
                'activation_invalidated_games':0,'embedding_function_unchanged':True}
        save(out/'activation.json',result)
        print(dumps(result))
        return result


def activate(run,report):
    progress=ProgressFile(Path(run)/'input-policy-activation-progress.json')
    progress.update({'status':'running','phase':'validating reviewed input policy'},force=True)
    try:
        result=_activate(run,report,progress)
    except BaseException as error:
        progress.update({**progress.latest,'status':'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
                         'error':f'{type(error).__name__}: {error}'},force=True)
        raise
    progress.update({'status':'complete',**result},force=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--report',required=True,type=Path)
    args=p.parse_args();activate(args.run,args.report)
