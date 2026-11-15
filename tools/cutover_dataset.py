#!/usr/bin/env python3
"""Replace an explicitly disposable inactive DB with a fully validated candidate."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared.storage.database import connect,value
from shared.storage.paths import validate_destination


def assert_closed(paths):
    existing=[str(p) for path in paths for p in [path,Path(str(path)+'-wal'),Path(str(path)+'-shm')] if p.exists()]
    result=subprocess.run(['/usr/sbin/lsof','-t','--',*existing],capture_output=True,text=True)
    if result.returncode not in [0,1] or result.stderr.strip():
        raise RuntimeError('Cannot establish inactive database handles: '+result.stderr.strip())
    if result.stdout.strip():raise RuntimeError('Database is open by process IDs: '+result.stdout.strip().replace('\n',', '))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--replace-disposable',type=Path,required=True)
    parser.add_argument('--validation',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    candidate=validate_destination(args.candidate)
    target=validate_destination(args.replace_disposable,upstream=candidate)
    report_path=validate_destination(args.report,upstream=candidate)
    validate_destination(report_path,upstream=target)
    report=json.loads(args.validation.read_text())
    if report.get('status')!='complete' or Path(report['db']).resolve()!=candidate:
        raise ValueError('A completed parity report for this candidate is required')
    assert_closed([candidate,target])
    with closing(connect(candidate,readonly=True)) as db:
        if json.loads(db.execute("SELECT value FROM rp_migration WHERE key='status'").fetchone()[0])!='complete':
            raise ValueError('Candidate migration is incomplete')
        if json.loads(db.execute("SELECT value FROM rp_migration WHERE key='validation'").fetchone()[0])!=report:
            raise ValueError('Candidate ledger does not match parity report')
        identity=db.execute('SELECT identity FROM rp_dataset').fetchone()[0]
        upstream=value(db,'upstream_source')
    validate_destination(target,upstream=upstream)
    # Convert the candidate to a standalone closed file before rename. Never
    # rename an open WAL database or copy a live main file without its WAL.
    with closing(sqlite3.connect(candidate)) as db:
        if db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()[0]:raise RuntimeError('Candidate checkpoint is busy')
        if db.execute('PRAGMA journal_mode=DELETE').fetchone()[0].lower()!='delete':raise RuntimeError('Cannot close WAL mode')
    assert_closed([candidate,target])
    # The target contents were explicitly declared disposable. No source DB is
    # opened here, including the protected live upstream or the old target.
    for suffix in ['-wal','-shm','-journal']:
        sidecar=validate_destination(Path(str(target)+suffix),upstream=upstream)
        sidecar.unlink(missing_ok=True)
    os.replace(candidate,target)
    with closing(connect(target,readonly=True)) as db:
        if db.execute('SELECT identity FROM rp_dataset').fetchone()[0]!=identity:raise RuntimeError('Cutover identity mismatch')
        counts={name:db.execute('SELECT COUNT(*) FROM '+name).fetchone()[0] for name in ['rp_review_keys','rp_pages','rp_vectors','rp_profiles']}
    result={'status':'complete','from':str(candidate),'active_db':str(target),'dataset_identity':identity,
        'counts':counts,'validation':str(args.validation.resolve()),'upstream_source':upstream,
        'upstream_opened':False,'original_catalogue_retained':True}
    report_path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
