#!/usr/bin/env python3
"""Matched CPU-only packing benchmark on isolated copies of real source reviews.

Never writes the source dataset. No embedding weights or GPU work are used.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import resource
import shutil
import sqlite3
import subprocess
import sys
import time

from common import SCHEMA, SOURCE_SCHEMA, QUARANTINE_SCHEMA, dumps, put, save


def page_digest(db):
    h = hashlib.sha256()
    for table, order in [('pages', 'id'), ('packed_games', 'appid')]:
        for row in db.execute(f'SELECT * FROM {table} ORDER BY {order}'):
            h.update((dumps(list(row)) + '\n').encode())
    return h.hexdigest()


def measure(args):
    from pack import tokenizer_model, pack_games
    model, _ = tokenizer_model(args.run)
    model.tokenize_content('Warm the frozen tokenizer. 😀 操作很好。')
    model.count_document_tokens('\nGame Review:\n\nWarm up.')
    if args.legacy:
        spec = importlib.util.spec_from_file_location('original_packing', args.legacy)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        runner = original.pack_games
    else:
        runner = pack_games
    db = sqlite3.connect(args.run/'pipeline.sqlite3')
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=FULL')
    started = time.monotonic()
    if args.legacy:
        totals = runner(db, args.run, model, 512, 0)
    else:
        totals = runner(db, args.run, model, 512, 0,
                        workers=args.workers, token_batch_size=args.token_batch_size)
    elapsed = time.monotonic() - started
    games, pages, snippets = db.execute('SELECT COUNT(*),SUM(pages),SUM(snippets) FROM packed_games').fetchone()
    reviews = db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0]
    result = {'seconds': elapsed, 'games': games, 'pages': pages, 'snippets': snippets,
        'reviews': reviews, 'reviews_per_second': reviews/elapsed, 'games_per_second': games/elapsed,
        'workers': args.workers, 'token_batch_size': args.token_batch_size,
        'legacy': bool(args.legacy), 'page_and_membership_sha256': page_digest(db),
        'peak_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
        'totals': totals}
    db.close()
    save(args.run/'result.json', result)
    print(json.dumps(result, indent=2), flush=True)


def prepare(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    panel = output/'panel'
    if panel.exists():
        raise ValueError('Panel already exists; use a new output directory')
    panel.mkdir()
    source = args.source_run.resolve()
    shutil.copytree(source/'assets', panel/'assets', ignore=shutil.ignore_patterns('__pycache__'))
    src = sqlite3.connect((source/'pipeline.sqlite3').as_uri()+'?mode=ro', uri=True)
    src.row_factory = sqlite3.Row
    groups = [(1,9), (10,24), (25,49), (50,99), (100,199), (200,1000000)]
    counts = src.execute('SELECT appid,COUNT(*) AS n FROM reviews GROUP BY appid ORDER BY appid').fetchall()
    rng = random.Random(20261104)
    members = []
    for low, high in groups:
        eligible = [r['appid'] for r in counts if low <= r['n'] <= high]
        members.extend(rng.sample(eligible, min(args.per_group, len(eligible))))
    members.extend(rng.sample([r['appid'] for r in counts], min(args.uniform_games, len(counts))))
    # Always include a few of the largest games as memory/context controls.
    members = sorted(set(members + [r['appid'] for r in sorted(counts, key=lambda r:r['n'], reverse=True)[:4]]))
    db = sqlite3.connect(panel/'pipeline.sqlite3')
    db.executescript(SCHEMA+SOURCE_SCHEMA+QUARANTINE_SCHEMA)
    for app in members:
        db.execute('INSERT INTO games VALUES (?,?,?,?,?)', tuple(src.execute('SELECT * FROM games WHERE appid=?',(app,)).fetchone()))
        rows = src.execute('SELECT * FROM primary_reviews WHERE appid=? ORDER BY recommendationid',(app,)).fetchall()
        for r in rows:
            db.execute('INSERT INTO reviews VALUES (?,?,?,?,?,?)',tuple(r))
            s = src.execute('SELECT * FROM segments WHERE review_id=?',(r['id'],)).fetchone()
            if s is None or s['outcome']=='failed':
                raise ValueError('Missing/failed segmentation in panel')
            db.execute('INSERT INTO segments VALUES (?,?,?,?,?)',tuple(s))
    for key in ['assets','schema_version','snapshot_status','source_sync_status']:
        r = src.execute('SELECT value FROM meta WHERE key=?',(key,)).fetchone()
        if r:
            put(db,key,json.loads(r[0]))
    db.commit()
    save(output/'membership.json', {'source_run':str(source),'seed':20261104,
        'groups':groups,'uniform_games_requested':args.uniform_games,'games':members,'reviews':db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0],
        'quarantined_reviews_excluded':True})
    db.close()
    src.close()


def benchmark(args):
    if args.prepare:
        prepare(args)
    output=args.output.resolve()
    original=output/'implementation/pack-original.py'
    if not original.exists():
        raise ValueError('Save the original pack.py to implementation/pack-original.py first')
    results=[]
    modes=[('original',1,1,True),('batch-1w',1,128,False),('batch-2w',2,128,False),
           ('batch-4w',4,128,False),('batch-8w',8,128,False)]
    for repeat in range(args.repeats):
        # Reverse later passes to reduce order/cache bias.
        for label,workers,size,legacy in modes if repeat%2==0 else reversed(modes):
            run=output/f'{label}-r{repeat}'
            run.mkdir()
            (run/'assets').symlink_to('../panel/assets',target_is_directory=True)
            shutil.copy2(output/'panel/pipeline.sqlite3',run/'pipeline.sqlite3')
            cmd=[sys.executable,str(Path(__file__).resolve()),'--run',str(run),
                 '--workers',str(workers),'--token-batch-size',str(size)]
            if legacy:
                cmd+=['--legacy',str(original)]
            print('Starting',run.name,flush=True)
            with (run/'run.log').open('w') as log:
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
            result=json.loads((run/'result.json').read_text())
            results.append({'mode':label,'repeat':repeat,**result})
            save(output/'results.json',results)
            print(label,round(result['seconds'],3),'seconds',round(result['reviews_per_second'],2),'reviews/s',flush=True)
    if len({r['page_and_membership_sha256'] for r in results})!=1:
        raise ValueError('Page contents, source membership or token counts changed')
    save(output/'verification.json',{'status':'passed','identical_pages_and_membership':True,
        'modes':len(modes),'repeats':args.repeats,'source_database_readonly':True,
        'weights_loaded':False,'target_tokens':512,'seed':0})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--per-group',type=int,default=24)
    p.add_argument('--uniform-games',type=int,default=0)
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--run',type=Path)
    p.add_argument('--legacy',type=Path)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--token-batch-size',type=int,default=128)
    a=p.parse_args()
    if a.uniform_games<0 or a.per_group<1 or a.repeats<1 or a.token_batch_size<1 or not 1<=a.workers<=8:
        p.error('Positive panel/repeat/batch sizes and 1–8 workers required')
    if not a.run and (a.output is None or (a.prepare and a.source_run is None)):
        p.error('Supply --output and, when preparing, --source-run')
    measure(a) if a.run else benchmark(a)
