#!/usr/bin/env python3
"""Report-only whole-catalogue compression screening; never apply input decisions."""
import argparse
from array import array
import collections
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time
import zlib

from tqdm import tqdm
from common import connect, digest, dumps, meta, save, writer, ProgressFile

ALGORITHM = {'version': 1, 'encoding': 'UTF-8', 'normalization': 'none',
             'compressor': 'zlib', 'level': 1, 'zlib_runtime': zlib.ZLIB_RUNTIME_VERSION,
             'ratio': 'compressed bytes / UTF-8 input bytes, including zlib wrapper'}
UPPER_THRESHOLDS = [.65, .70, .75, .80, .85, .90, .95]
LOWER_THRESHOLDS = [.05, .10, .15]
LENGTH_BINS = [1024, 2048, 4096, 8192, 16384, 32768]


def measure(text):
    data = text.encode('utf-8')
    return len(data), len(zlib.compress(data, 1))


def flag(nbytes, compressed, minimum=1024, low=.1, high=None):
    if nbytes < minimum:
        return None
    ratio = compressed / nbytes
    return 'very_compressible' if ratio < low else 'poorly_compressible' if high is not None and ratio > high else None


def distribution(values):
    if not values:
        return {'reviews': 0}
    ordered = sorted(values)
    def quantile(p):
        position = (len(ordered)-1)*p
        lo = int(position)
        hi = min(lo+1, len(ordered)-1)
        return ordered[lo] + (position-lo)*(ordered[hi]-ordered[lo])
    return {'reviews': len(values), 'mean': sum(values)/len(values),
            'quantiles': {str(p): quantile(p) for p in [0, .01, .1, .5, .9, .95, .99, .999, 1]}}


def summarize(cache, scan, minimum, low, high):
    bins = collections.defaultdict(lambda: array('d'))
    uppers = collections.Counter(); lowers = collections.Counter()
    reasons = collections.Counter(); apps = collections.defaultdict(collections.Counter)
    unique_flags = collections.defaultdict(set)
    total_bytes = total_compressed = 0
    for rid, app, sha, size, compressed in cache.execute('''SELECT r.id,r.appid,r.sha,c.nbytes,c.compressed
      FROM reviewed r JOIN checks c ON c.sha=r.sha WHERE r.scan=?''', (scan,)):
        ratio = compressed / size
        start = max((n for n in LENGTH_BINS if n <= size), default=minimum)
        bins[start].append(ratio)
        total_bytes += size; total_compressed += compressed
        for cutoff in UPPER_THRESHOLDS:
            if ratio > cutoff: uppers[str(cutoff)] += 1
        for cutoff in LOWER_THRESHOLDS:
            if ratio < cutoff: lowers[str(cutoff)] += 1
        found = flag(size, compressed, minimum, low, high)
        if found:
            reasons[found] += 1; apps[app][found] += 1; unique_flags[found].add(sha)
    return {'eligible_utf8_bytes': total_bytes, 'eligible_compressed_bytes': total_compressed,
            'length_distributions': [{'minimum_utf8_bytes': k,
                'maximum_utf8_bytes_exclusive': next((n for n in LENGTH_BINS if n > k), None),
                **distribution(v)} for k,v in sorted(bins.items())],
            'above_upper_threshold': {str(c): uppers[str(c)] for c in UPPER_THRESHOLDS},
            'below_lower_threshold': {str(c): lowers[str(c)] for c in LOWER_THRESHOLDS},
            'reason_counts': dict(reasons), 'flagged_reviews': sum(reasons.values()),
            'unique_flagged_texts': {k: len(v) for k,v in unique_flags.items()},
            'affected_games': len(apps),
            'top_games': [{'appid': app, 'counts': dict(counts), 'flagged': sum(counts.values())}
                          for app,counts in sorted(apps.items(),key=lambda x:(-sum(x[1].values()),x[0]))[:30]]}


def _audit(run, output=None, minimum=1024, low=.1, high=None, batch_size=5000):
    run = Path(run).resolve()
    output = Path(output).resolve() if output else run/'compression-audit-v1'
    if minimum < 1 or batch_size < 1 or low<=0 or (high is not None and not low<high):
        raise ValueError('Positive length/batch/low limits and optional high > low required')
    # Keep this report/cache separate from production tables and frozen assets.
    if output == run or output == run/'assets' or run/'assets' in output.parents:
        raise ValueError('Use a dedicated report directory outside the dataset root/assets')
    output.mkdir(parents=True, exist_ok=True)
    marker = output/'.compression-audit.json'
    if marker.exists():
        if json.loads(marker.read_text())['run'] != str(run):
            raise ValueError('Compression report belongs to another dataset')
    elif any(p.name != '.compression.writer.lock' for p in output.iterdir()):
        raise ValueError('Compression output must be empty or an existing compression report')
    summary = {'status': 'running', 'run': str(run), 'scope': 'all current primary review occurrences; raw text',
               'algorithm': ALGORITHM, 'rule': {'minimum_utf8_bytes': minimum, 'ratio_below': low, 'ratio_above': high},
               'scanned_reviews': 0, 'eligible_reviews': 0, 'short_reviews': 0,
               'new_unique_measurements': 0, 'reused_measurements': 0,
               'quarantine_applied': False, 'production_writes': 0, 'model_weights_loaded': False}
    progress = ProgressFile(output/'progress.json'); started = time.monotonic()
    labels = {}; failure = None
    with writer(output, 'compression'):
        save(marker, {'run': str(run)})
        progress.update(summary, force=True)
        with closing(connect(run, readonly=True)) as source, closing(sqlite3.connect(output/'measurements.sqlite3')) as cache:
            source.execute('PRAGMA query_only=ON')
            cache.executescript('''PRAGMA journal_mode=WAL;
              CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
              CREATE TABLE IF NOT EXISTS checks(sha TEXT PRIMARY KEY,nbytes INTEGER,compressed INTEGER) WITHOUT ROWID;
              CREATE TABLE IF NOT EXISTS reviewed(id TEXT PRIMARY KEY,appid INTEGER,sha TEXT,scan INTEGER) WITHOUT ROWID;''')
            prior = cache.execute('SELECT value FROM meta WHERE key="algorithm"').fetchone()
            if prior is not None and json.loads(prior[0]) != ALGORITHM:
                raise ValueError('Compression algorithm/runtime changed; use another output directory')
            scan = int(time.time_ns())
            cache.execute('INSERT OR REPLACE INTO meta VALUES ("algorithm",?)', (dumps(ALGORITHM),)); cache.commit()
            summary.update(source_revision_start=meta(source,'source_revision'),
                quarantine_revision_start=meta(source,'quarantine_revision',0), scan=scan,
                total_reviews_at_start=source.execute('SELECT COUNT(*) FROM primary_reviews').fetchone()[0])
            cursor = 0
            try:
                with (output/'candidates.jsonl.tmp').open('w') as evidence, (output/'upper-comparison.jsonl.tmp').open('w') as comparison, tqdm(total=summary['total_reviews_at_start'], desc='Audit review compression', smoothing=0) as bar:
                    while True:
                        # Rowid walks the source table's physical order. Each bounded
                        # fetch ends its read statement before compression/output work.
                        rows = source.execute('''SELECT r.rowid AS position,r.id,r.appid,r.text,r.sha FROM reviews r
                          WHERE r.rowid>? AND NOT EXISTS(SELECT 1 FROM review_quarantine q
                            WHERE q.review_id=r.id AND q.text_sha256=r.sha)
                          ORDER BY r.rowid LIMIT ?''', (cursor,batch_size)).fetchall()
                        if not rows: break
                        eligible = []
                        for r in rows:
                            data = r['text'].encode('utf-8')
                            if len(data) >= minimum:
                                if digest(data) != r['sha']: raise ValueError('Source checksum differs: '+r['id'])
                                eligible.append((r,data))
                        hashes = list({r['sha'] for r,data in eligible}); saved = {}
                        for start in range(0,len(hashes),400):
                            part = hashes[start:start+400]
                            saved.update((sha,(size,comp)) for sha,size,comp in cache.execute(
                                'SELECT sha,nbytes,compressed FROM checks WHERE sha IN ('+','.join('?' for _ in part)+')',part))
                        pending = {}; seen = []
                        for r,data in eligible:
                            sha = r['sha']
                            if sha in saved:
                                size,comp = saved[sha]; summary['reused_measurements'] += 1
                            elif sha in pending:
                                size,comp = pending[sha]; summary['reused_measurements'] += 1
                            else:
                                size,comp = len(data),len(zlib.compress(data,1)); pending[sha]=(size,comp)
                                summary['new_unique_measurements'] += 1
                            if size != len(data): raise ValueError('Compression cache length mismatch')
                            seen.append((r['id'],r['appid'],sha,scan))
                            ratio = comp/size; reason = flag(size,comp,minimum,low,high)
                            # Retain a comparison band below 70% as well as the
                            # upper candidates to inspect the boundary, not just extremes.
                            if reason or ratio >= .60:
                                if r['appid'] not in labels:
                                    labels[r['appid']] = source.execute('SELECT label FROM games WHERE appid=?',(r['appid'],)).fetchone()[0]
                                item={'id':r['id'],'appid':r['appid'],'label':labels[r['appid']],
                                    'text_sha256':sha,'text':r['text'],'metrics':{'characters':len(r['text']),
                                    'utf8_bytes':size,'compressed_bytes':comp,'ratio':ratio},'reasons':[reason] if reason else []}
                                if reason: evidence.write(dumps(item)+'\n')
                                if ratio >= .60: comparison.write(dumps(item)+'\n')
                        cache.executemany('INSERT OR IGNORE INTO checks VALUES (?,?,?)',[(k,*v) for k,v in pending.items()])
                        cache.executemany('INSERT OR REPLACE INTO reviewed VALUES (?,?,?,?)',seen)
                        cache.commit()
                        evidence.flush(); comparison.flush()
                        summary['scanned_reviews'] += len(rows); summary['eligible_reviews'] += len(eligible)
                        summary['short_reviews'] += len(rows)-len(eligible); cursor=rows[-1]['position']
                        bar.update(len(rows)); progress.update({**summary,'seconds':time.monotonic()-started})
                summary['status']='complete'
            except BaseException as error:
                cache.rollback(); failure=error
                summary.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=f'{type(error).__name__}: {error}')
            finally:
                suffix = '' if summary['status']=='complete' else '.partial'
                for name in ['candidates','upper-comparison']:
                    path=output/(name+'.jsonl.tmp')
                    if path.exists():path.replace(output/(name+suffix+'.jsonl'))
                summary.update(candidate_file='candidates'+suffix+'.jsonl', comparison_file='upper-comparison'+suffix+'.jsonl',
                    seconds=time.monotonic()-started,source_revision_end=meta(source,'source_revision'),
                    quarantine_revision_end=meta(source,'quarantine_revision',0))
                summary['source_changed_during_scan']=(summary['source_revision_start']!=summary['source_revision_end'] or summary['quarantine_revision_start']!=summary['quarantine_revision_end'])
                if summary['status']=='complete':
                    summary.update(summarize(cache,scan,minimum,low,high))
                    for item in summary['top_games']:
                        item['label']=labels.get(item['appid']) or source.execute('SELECT label FROM games WHERE appid=?',(item['appid'],)).fetchone()[0]
                summary['seconds']=time.monotonic()-started
                save(output/'summary.json',summary); progress.update(summary,force=True)
        if failure: raise failure
        from compression_report import render
        render(output,summary)
    print(dumps({k:v for k,v in summary.items() if k not in ['top_games','length_distributions']}))
    return summary


def audit(run, output=None, minimum=1024, low=.1, high=None, batch_size=5000):
    run=Path(run).resolve()
    output=Path(output).resolve() if output else run/'compression-audit-v1'
    try:
        return _audit(run,output,minimum,low,high,batch_size)
    except BaseException as error:
        marker=output/'.compression-audit.json'
        # Do not overwrite a foreign report or another live invocation's status.
        if (marker.exists() and json.loads(marker.read_text()).get('run')==str(run)
                and not (isinstance(error,RuntimeError) and 'already running' in str(error))):
            path=output/'progress.json';previous=json.loads(path.read_text()) if path.exists() else {}
            terminal={**previous,'status':'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
                      'error':f'{type(error).__name__}: {error}'}
            ProgressFile(path).update(terminal,force=True)
            if (output/'summary.json').exists():
                saved=json.loads((output/'summary.json').read_text())
                save(output/'summary.json',{**saved,'status':terminal['status'],'error':terminal['error']})
        raise


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--minimum-bytes',type=int,default=1024)
    parser.add_argument('--low',type=float,default=.10)
    parser.add_argument('--high',type=float,help='Optional upper-tail report flag only; disabled by default and never approved for quarantine')
    parser.add_argument('--batch-size',type=int,default=5000)
    args=parser.parse_args()
    audit(args.run,args.output,args.minimum_bytes,args.low,args.high,args.batch_size)
