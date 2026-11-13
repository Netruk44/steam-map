"""CPU-only page preparation; the coordinator alone owns SQLite writes."""
import copy
import json
from pathlib import Path
import sqlite3
import threading
import time

from common import digest, dumps, meta


class TokenCounts:
    def __init__(self, model, batch_size):
        self.model, self.batch_size = model, batch_size

    def clone(self):
        # No weights are loaded by pack.py. Each worker needs only a private
        # tokenizer; do not share its mutable padding/truncation state or lock.
        model = copy.copy(self.model)
        if hasattr(model, 'tokenizer'):
            model.tokenizer = copy.deepcopy(model.tokenizer)
            model._tokenizer_lock = threading.Lock()
        return TokenCounts(model, self.batch_size)

    def counts(self, texts, content):
        result = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start:start + self.batch_size]
            if self.batch_size == 1 or not hasattr(self.model, 'tokenizer'):
                count = (lambda s: len(self.model.tokenize_content(s))) if content else self.model.count_document_tokens
                result.extend(count(s) for s in chunk)
            else:
                with self.model._tokenizer_lock:
                    encoded = self.model.tokenizer(chunk, add_special_tokens=not content,
                        truncation=False, padding=False, return_attention_mask=False,
                        return_token_type_ids=False)['input_ids']
                if len(encoded) != len(chunk):
                    raise ValueError('Tokenizer changed batch membership')
                result.extend(len(ids) for ids in encoded)
        return result


def read_sources(db, app, metadata_only=False):
    active=meta(db,'input_policy')
    if active is None:
        columns="r.id,r.sha,s.offsets" if metadata_only else "r.id,r.text,r.sha,s.offsets"
        return db.execute(f"SELECT {columns} FROM primary_reviews r JOIN segments s ON s.review_id=r.id WHERE r.appid=? AND s.outcome IN ('accepted','unresolved') ORDER BY r.recommendationid", (app,)).fetchall()
    columns="r.id,r.sha,s.offsets,t.sha AS derived_sha" if metadata_only else "r.id,r.text,r.sha,s.offsets,t.text AS derived_text,t.sha AS derived_sha,t.data AS transform_data"
    return db.execute(f"""SELECT {columns}
      FROM primary_reviews r JOIN segments s ON s.review_id=r.id
      LEFT JOIN review_input_transforms t ON t.review_id=r.id AND t.source_sha=r.sha AND t.policy_sha=?
      WHERE r.appid=? AND s.outcome IN ('accepted','unresolved') ORDER BY r.recommendationid""",
      (active['sha'],app)).fetchall()


def input_signature(sources, policy_sha=None):
    payload=[]
    for r in sources:
        item=[r['id'],r['sha'],r['offsets']]
        if 'derived_sha' in r.keys():item.append(r['derived_sha'])
        payload.append(item)
    return digest(dumps(payload if policy_sha is None else [policy_sha,payload]))


def current_signature(db, app):
    active=meta(db,'input_policy')
    return input_signature(read_sources(db,app,metadata_only=True),active['sha'] if active else None)


def prepare_game(app, sources, counter, target, seed, template, *, policy_sha=None):
    from paging_math import order_snippets, pack, validate_sources
    started = time.monotonic()
    cases, rows = {}, []
    sanitized_reviews=empty_reviews=0
    for c in sources:
        raw = c['text']
        if digest(raw) != c['sha']:
            raise ValueError('Source checksum mismatch: ' + c['id'])
        points = [0, *json.loads(c['offsets']), len(raw)]
        if points != sorted(set(points)) or points[0] != 0 or points[-1] != len(raw):
            raise ValueError('Invalid source offsets: ' + c['id'])
        transformed='derived_text' in c.keys() and c['derived_text'] is not None
        if transformed:
            from text_sanitization import project_partition
            draft=json.loads(c['transform_data'])
            text=c['derived_text']
            if (digest(text)!=c['derived_sha'] or text!=draft['sanitized_text'] or
                draft['source_text_sha256']!=c['sha']):raise ValueError('Derived input checksum mismatch: '+c['id'])
            sanitized_reviews+=1
            if not text.strip():
                empty_reviews+=1
                continue
            projected=project_partition(raw,points[1:-1],draft)
        else:
            text=raw
            projected=[{'source_start':a,'source_end':b,'sanitized_start':a,'sanitized_end':b,'text':raw[a:b]}
                       for a,b in zip(points,points[1:])]
        cases[c['id']] = {'text': text}
        source_indices={start:i for i,start in enumerate(points[:-1])}
        for part in projected:
            i=source_indices[part['source_start']]
            row={'id':f'{c["id"]}:{i}','case_id':c['id'],'start':part['sanitized_start'],
                 'end':part['sanitized_end'],'text':part['text']}
            if transformed:
                row['provenance']={'start':part['source_start'],'end':part['source_end'],
                    'derived_start':part['sanitized_start'],'derived_end':part['sanitized_end'],
                    'source_text_sha256':c['sha'],'derived_text_sha256':c['derived_sha'],
                    'input_policy_sha256':policy_sha,'text_kind':'sanitized'}
            rows.append(row)
    before_tokens = time.monotonic()
    sizes = counter.counts([r['text'] for r in rows], content=True)
    for row, size in zip(rows, sizes):
        row['content_tokens'] = size
    after_tokens = time.monotonic()
    order, _ = order_snippets(rows, range(len(rows)), 'shuffle', seed, app)
    pages = pack(rows, order, target)
    validate_sources(cases, rows, pages)
    if not rows:
        return [], {'reviews':len(sources),'snippets':0,'pages':0,'prepare_seconds':time.monotonic()-started,
                    'sanitized_reviews':sanitized_reviews,'empty_sanitized_reviews':empty_reviews,
                    'tokenize_seconds':0.,'input_sha256':input_signature(sources,policy_sha)}
    if not pages or sum(p['source_tokens'] for p in pages) <= 0:
        raise ValueError('Zero source-token mass for app ' + str(app))
    by_id = {r['id']: r for r in rows}
    rendered = [template.replace('{content}', page['body']) for page in pages]
    before_page_tokens = time.monotonic()
    counts = counter.counts(rendered, content=False)
    after_page_tokens = time.monotonic()
    records = []
    for i, (page, text, count) in enumerate(zip(pages, rendered, counts)):
        if count > counter.model.max_length:
            raise ValueError(f'App {app}, page {i}: {count} tokens exceeds context {counter.model.max_length}; no truncation. Revise its segmentation and rerun packing.')
        members=[]
        for key in page['snippet_ids']:
            row=by_id[key]
            member={k:row[k] for k in ['id','case_id','start','end','content_tokens']}
            if 'provenance' in row:member.update(row['provenance'])
            members.append(member)
        records.append((f'{app}:{i}', app, i, page['body'], page['source_tokens'], count,
                        int(page['oversize']), dumps(members), digest(text)))
    return records, {'reviews': len(sources),'sanitized_reviews':sanitized_reviews,'empty_sanitized_reviews':empty_reviews, 'snippets': len(rows), 'pages': len(pages),
        'prepare_seconds': time.monotonic() - started,
        'tokenize_seconds': after_tokens-before_tokens+after_page_tokens-before_page_tokens,
        'input_sha256': input_signature(sources,policy_sha)}


def prepare_from_database(path, app, counter, target, seed, template):
    started = time.monotonic()
    db = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True, timeout=30)
    try:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA query_only=ON')
        db.execute('BEGIN')
        sources = read_sources(db, app)
        active=meta(db,'input_policy')
    finally:
        db.close()
    read_seconds = time.monotonic() - started
    records, stats = prepare_game(app, sources, counter, target, seed, template,policy_sha=active['sha'] if active else None)
    stats['read_seconds'] = read_seconds
    return records, stats


def commit_game(db, app, records, stats):
    started = time.monotonic()
    try:
        db.execute('BEGIN IMMEDIATE')
        if (current_signature(db, app) != stats['input_sha256']
                or db.execute('SELECT 1 FROM packed_games WHERE appid=?', (app,)).fetchone()):
            db.rollback()
            return False
        db.executemany('INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?)', records)
        db.execute('INSERT INTO packed_games VALUES (?,?,?)', (app, stats['snippets'], len(records)))
        db.commit()
    except BaseException:
        db.rollback()
        raise
    stats['write_seconds'] = time.monotonic() - started
    return True
