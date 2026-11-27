#!/usr/bin/env python3
"""Exercise final stage CLIs and a DB-only serial handoff on two bounded cases."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import subprocess
import sqlite3
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared.storage import database
from shared.storage.migration import backup_catalogue
from shared.storage.resources import register
from shared.storage.paths import REPOSITORY,validate_destination


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',type=Path,required=True)
    p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    a=p.parse_args();workspace=validate_destination(a.workspace,upstream=a.db)
    if workspace.exists():raise ValueError('Use a new bounded workspace')
    workspace.mkdir();first=workspace/'first';away=workspace/'away';returned=workspace/'returned'
    for directory in [first,away,returned]:directory.mkdir()
    initial=first/'arbitrary-name.db';database.initialize(initial);register(initial)
    baseline={}
    with closing(database.connect(a.db,readonly=True)) as src,closing(database.connect(initial)) as dst:
        for app in [10,20]:
            row=src.execute('''SELECT r.*,s.offsets FROM primary_reviews r JOIN segments s ON s.review_id=r.id
                WHERE r.appid=? AND length(r.text) BETWEEN 300 AND 700 AND s.outcome='accepted' LIMIT 1''',(app,)).fetchone()
            if row is None:raise ValueError('Missing bounded source case')
            for table in ['gamelist','appdetails','appdetails_reviewsummary']:
                raw=src.execute('SELECT * FROM '+table+' WHERE appid=?',(app,)).fetchone()
                if raw:dst.execute('INSERT INTO '+table+'('+','.join(raw.keys())+') VALUES('+','.join('?' for _ in raw)+')',tuple(raw))
            dst.execute('INSERT INTO appreviews(appid,recommendationid,review) VALUES(?,?,?)',(app,row['recommendationid'],row['text']))
            baseline[row['id']]=json.loads(row['offsets'])
        for key in ['segmentation_config','packing_config','embedding_tokenizer','embedding_config','pooling_config']:
            value=database.value(src,key)
            if value is not None:database.put(dst,key,value)
        dst.commit()
    events=[]
    def run(stage,path,*flags):
        entrypoint = 'embed_reviews.py' if stage == '06_embedding' else 'run.py'
        command=[str(REPOSITORY/stage/'.venv/bin/python'),str(REPOSITORY/stage/entrypoint),'--db',str(path),*flags]
        started=time.monotonic();subprocess.run(command,cwd=REPOSITORY,check=True)
        # Each handoff is serial: publish a closed standalone file. This also
        # avoids read-only WAL-sidecar creation across the two local runtimes
        # under the desktop sandbox. Live upstream readers never do this.
        with closing(sqlite3.connect(path)) as handle:
            if handle.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()[0]:raise RuntimeError('Fixture is still busy')
            handle.execute('PRAGMA journal_mode=DELETE')
        events.append({'stage':stage,'db':str(path),'seconds':time.monotonic()-started})
    run('04_review-segmentation',initial,'--workers','2','--batch-size','2')
    with closing(database.connect(initial,readonly=True)) as db:
        selected={r['review_id']:json.loads(r['offsets']) for r in db.execute('SELECT review_id,offsets FROM segments')}
        if len(selected)!=2:raise ValueError('Bounded segmentation incomplete')
    # Only the committed SQLite file crosses each handoff. No work/assets cache
    # is copied. Backup publishes a closed DELETE-journal standalone file.
    transferred=away/'gpu-work.db';backup_catalogue(initial,transferred)
    run('05_paging',transferred,'--workers','2','--keep-unused-vectors')
    run('06_embedding',transferred,'--batch-size','2','--memory-gib','24')
    run('07_aggregation',transferred)
    destination=returned/'resumed-under-another-name.db';backup_catalogue(transferred,destination)
    def state():
        with closing(database.connect(destination,readonly=True)) as db:
            return {table:[hashlib.sha256(repr(tuple(r)).encode()).hexdigest() for r in db.execute('SELECT * FROM '+table+' ORDER BY 1')]
                for table in ['attempts','segments','pages','vectors','profiles']}
    before=state()
    for stage in ['04_review-segmentation','05_paging','06_embedding','07_aggregation']:
        run(stage,destination,*(['--keep-unused-vectors'] if stage=='05_paging' else []))
    if state()!=before:raise ValueError('Returned no-op changed compatible records')
    output=workspace/'map'
    run('08_map-export',destination,'--output',str(output),'--seeds','0','--neighbors','2','--epochs','10')
    coordinates=hashlib.sha256((output/'data/map-seed-0.json').read_bytes()).hexdigest()
    run('08_map-export',destination,'--output',str(output),'--seeds','0','--neighbors','2','--epochs','10')
    if hashlib.sha256((output/'data/map-seed-0.json').read_bytes()).hexdigest()!=coordinates:raise ValueError('No-op coordinates changed')
    result={'status':'complete','bounded_cases':2,'reference_offsets_matched':selected==baseline,
        'db_only_handoffs':2,'host':'local Apple Silicon; remote host/CUDA not exercised',
        'completed_records_unchanged_on_return':True,'coordinate_reuse':True,
        'dataset_db':str(destination),'static_export':str(output),'events':events}
    validate_destination(a.report,upstream=a.db).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
