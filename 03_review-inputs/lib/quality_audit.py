#!/usr/bin/env python3
"""Incremental report-only input checks, with a separate content-addressed cache."""
import collections
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time
from tqdm import tqdm
from common import connect, digest, dumps, meta, primary_tables, save, writer, ProgressFile
from input_quality import metrics, reasons, policy_record
from quality_report import render, render_sanitization
from text_sanitization import sanitize_excessive_marks, record as sanitizer_record


def recover_partial(path):
    """Recount complete evidence rows; discard only an interrupted final write."""
    reason_counts, games, labels = collections.Counter(), collections.Counter(), {}
    with Path(path).open('rb+') as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            try:
                row = json.loads(line)
            except (json.JSONDecodeError,UnicodeDecodeError):
                if stream.read(1):
                    raise ValueError('Invalid non-final candidate record')
                stream.truncate(start)
                break
            reason_counts.update(row['reasons'])
            games[row['appid']] += 1
            labels[row['appid']] = row['label']
    return reason_counts,games,labels


def _audit(run, include_quarantined=False, output=None, batch_size=1000):
    run = Path(run).resolve()
    if batch_size < 1:
        raise ValueError('Quality batch size must be positive')
    output = Path(output).resolve() if output else run/('input-quality-audit-all' if include_quarantined else 'input-quality-audit')
    # Reports must not overwrite frozen assets or the source dataset itself.
    if output == run or output == run/'assets' or run/'assets' in output.parents:
        raise ValueError('Use a separate quality report directory, outside assets')
    output.mkdir(parents=True,exist_ok=True)
    marker = output/'.input-quality-audit.json'
    if marker.exists():
        if json.loads(marker.read_text())['run'] != str(run):
            raise ValueError('Quality report belongs to another dataset')
    elif any(p.name != '.quality.writer.lock' for p in output.iterdir()):
        raise ValueError('Quality output is not empty or an existing input-quality audit')
    save(marker,{'run':str(run)})
    policy = {**policy_record(),
              'sanitization_drafts':sanitizer_record()}
    policy_sha = digest(dumps(policy))
    cache_dir = run/'input-quality-cache'
    cache_dir.mkdir(exist_ok=True)
    cache_path = cache_dir/(policy_sha+'.sqlite3')
    started = time.monotonic()
    summary = {'status':'running','scope':'all stored reviews' if include_quarantined else 'primary reviews',
        'policy':policy,'policy_sha256':policy_sha,'run':str(run),'scanned_reviews':0,'flagged_reviews':0,
        'evaluated_unique_texts':0,'reused_review_checks':0,'reason_counts':{},'affected_games':0,
        'model_weights_loaded':False,'quarantine_applied':False,'cache_path':str(cache_path),
        'sanitization_candidates':0,'empty_sanitization_drafts':0}
    progress = ProgressFile(output/'progress.json')
    tmp = output/'candidates.jsonl.tmp'
    draft_tmp = output/'sanitized-reviews.jsonl.tmp'
    draft_path = output/'sanitized-reviews.jsonl'
    reason_counts = collections.Counter()
    games = collections.Counter()
    labels = {}
    failure = None
    candidate_path = output/'candidates.jsonl'
    with writer(output,'quality'):
        progress.update(summary,force=True)
        with closing(connect(run,readonly=True)) as source:
            cache = sqlite3.connect(cache_path,timeout=30)
            cache.execute('PRAGMA journal_mode=WAL')
            cache.execute('PRAGMA synchronous=FULL')
            cache.execute('CREATE TABLE IF NOT EXISTS checks(text_sha TEXT PRIMARY KEY,result TEXT NOT NULL) WITHOUT ROWID')
            cache.execute('CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
            record = cache.execute('SELECT value FROM meta WHERE key="policy"').fetchone()
            if record and record[0] != dumps(policy):
                cache.close()
                raise ValueError('Quality cache policy mismatch')
            cache.execute('INSERT OR IGNORE INTO meta VALUES ("policy",?)',(dumps(policy),))
            cache.commit()
            table = 'reviews' if include_quarantined else primary_tables(source)[0]
            summary['source_revision_start'] = meta(source,'source_revision')
            summary['quarantine_revision_start'] = meta(source,'quarantine_revision',0)
            summary['total_reviews_at_start'] = source.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
            cursor = ''
            try:
                with tmp.open('w') as evidence, draft_tmp.open('w') as drafts, tqdm(total=summary['total_reviews_at_start'],desc='Audit Unicode input quality',smoothing=0) as bar:
                    while True:
                        # Fetching a bounded page ends this read statement. Inference/import
                        # writers are not held behind a catalogue-wide read transaction.
                        rows = source.execute(f'SELECT id,appid,text,sha FROM {table} WHERE id>? ORDER BY id LIMIT ?',
                                              (cursor,batch_size)).fetchall()
                        if not rows:
                            break
                        hashes = list({r['sha'] for r in rows})
                        saved = {}
                        for start in range(0,len(hashes),400):
                            part = hashes[start:start+400]
                            sql = ','.join('?' for _ in part)
                            saved.update(cache.execute(f'SELECT text_sha,result FROM checks WHERE text_sha IN ({sql})',part))
                        pending = {}
                        candidates = []
                        draft_rows = []
                        for row in rows:
                            if digest(row['text']) != row['sha']:
                                raise ValueError('Source checksum differs: '+row['id'])
                            checksum = row['sha']
                            if checksum in saved:
                                encoded = saved[checksum]
                                summary['reused_review_checks'] += 1
                            elif checksum in pending:
                                encoded = pending[checksum]
                                summary['reused_review_checks'] += 1
                            else:
                                measured = metrics(row['text'])
                                found = reasons(measured)
                                sanitized = sanitize_excessive_marks(row['text']) if not row['text'].isascii() else None
                                if sanitized:
                                    sanitized['metrics_after'] = metrics(sanitized['sanitized_text'])
                                    sanitized['quality_reasons_after'] = reasons(sanitized['metrics_after'])
                                encoded = dumps({'metrics':measured,'reasons':found,'sanitization':sanitized}) if found or sanitized else ''
                                pending[checksum] = encoded
                                summary['evaluated_unique_texts'] += 1
                            if encoded:
                                data = json.loads(encoded)
                                app = row['appid']
                                if app not in labels:
                                    labels[app] = source.execute('SELECT label FROM games WHERE appid=?',(app,)).fetchone()[0]
                                item = {'id':row['id'],'appid':app,'label':labels[app],
                                    'text_sha256':checksum,'text':row['text'],'policy_sha256':policy_sha,
                                    'policy_version':policy['version'],**data}
                                if data['reasons']:
                                    candidates.append(item)
                                if data.get('sanitization'):
                                    draft_rows.append(item)
                        cache.executemany('INSERT OR IGNORE INTO checks VALUES (?,?)',pending.items())
                        cache.commit()
                        for row in candidates:
                            evidence.write(dumps(row)+'\n')
                            reason_counts.update(row['reasons'])
                            games[row['appid']] += 1
                        for row in draft_rows:
                            drafts.write(dumps(row)+'\n')
                        evidence.flush()
                        drafts.flush()
                        summary['sanitization_candidates'] += len(draft_rows)
                        summary['empty_sanitization_drafts'] += sum(r['sanitization']['status']=='empty_after_sanitization' for r in draft_rows)
                        cursor = rows[-1]['id']
                        summary['scanned_reviews'] += len(rows)
                        summary['flagged_reviews'] += len(candidates)
                        summary['reason_counts'] = dict(reason_counts)
                        summary['affected_games'] = len(games)
                        summary['last_review_id'] = cursor
                        bar.update(len(rows))
                        progress.update({**summary,'seconds':time.monotonic()-started})
                tmp.replace(candidate_path)
                draft_tmp.replace(draft_path)
                summary['status'] = 'complete'
            except BaseException as error:
                failure = error
                summary['status'] = 'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed'
                summary['error'] = f'{type(error).__name__}: {error}'
                candidate_path = output/'candidates.partial.jsonl'
                if tmp.exists():
                    tmp.replace(candidate_path)
                else:
                    candidate_path.write_text('')
                # Ctrl-C may land during evidence publication after a cache commit.
                # Reconstruct counters from the valid, complete rows actually saved.
                reason_counts,games,recovered_labels = recover_partial(candidate_path)
                labels.update(recovered_labels)
                summary['flagged_reviews'] = sum(games.values())
                summary['reason_counts'] = dict(reason_counts)
                summary['affected_games'] = len(games)
                draft_path = output/'sanitized-reviews.partial.jsonl'
                if draft_tmp.exists():
                    draft_tmp.replace(draft_path)
                else:
                    draft_path.write_text('')
                _,draft_games,_ = recover_partial(draft_path)
                summary['sanitization_candidates'] = sum(draft_games.values())
                with draft_path.open() as f:
                    summary['empty_sanitization_drafts'] = sum(json.loads(line)['sanitization']['status']=='empty_after_sanitization' for line in f)
            finally:
                cache.rollback()
                cache.close()
                summary['seconds'] = time.monotonic()-started
                summary['source_revision_end'] = meta(source,'source_revision')
                summary['quarantine_revision_end'] = meta(source,'quarantine_revision',0)
                summary['source_changed_during_scan'] = (summary['source_revision_start'] != summary['source_revision_end'] or
                    summary['quarantine_revision_start'] != summary['quarantine_revision_end'])
                summary['consistency'] = 'Committed batches with exact raw-text hashes, not a long source snapshot. Rerun after imports/edits to refresh earlier IDs; quarantine validates current hashes.'
                summary['candidate_file'] = candidate_path.name
                summary['sanitized_review_file'] = draft_path.name
                summary['top_games'] = [{'appid':app,'label':labels[app],'flagged_reviews':n} for app,n in games.most_common(30)]
                save(output/'summary.json',summary)
                progress.update(summary,force=True)
        # Render after closing the source; keep the output lock until publication.
        if candidate_path.exists():
            render(output,summary,candidate_path)
            render_sanitization(output,summary,draft_path)
    print(dumps(summary))
    if failure:
        raise failure
    return summary


def audit(run, include_quarantined=False, output=None, batch_size=1000):
    run = Path(run).resolve()
    output = Path(output).resolve() if output else run/('input-quality-audit-all' if include_quarantined else 'input-quality-audit')
    try:
        return _audit(run,include_quarantined,output,batch_size)
    except BaseException as error:
        # Setup/render failures also get terminal progress. Do not write into a
        # rejected foreign directory or overwrite another invocation's status.
        marker = output/'.input-quality-audit.json'
        if marker.exists() and json.loads(marker.read_text()).get('run') == str(run):
            path = output/'progress.json'
            latest = json.loads(path.read_text()) if path.exists() else {}
            if not isinstance(error,RuntimeError) or 'already running' not in str(error):
                status = 'interrupted' if isinstance(error,KeyboardInterrupt) else 'failed'
                terminal = {**latest,'status':status,'error':f'{type(error).__name__}: {error}'}
                ProgressFile(path).update(terminal,force=True)
                report = output/'summary.json'
                if report.exists():
                    saved = json.loads(report.read_text())
                    save(report,{**saved,'status':status,'error':terminal['error']})
        raise
