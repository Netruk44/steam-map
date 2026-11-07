"""CPU-only page preparation; the coordinator alone owns SQLite writes."""
import copy
import json
from pathlib import Path
import sqlite3
import threading
import time

from common import digest, dumps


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


def read_sources(db, app):
    return db.execute("SELECT r.id,r.text,r.sha,s.offsets FROM primary_reviews r JOIN segments s ON s.review_id=r.id WHERE r.appid=? AND s.outcome IN ('accepted','unresolved') ORDER BY r.recommendationid", (app,)).fetchall()


def input_signature(sources):
    return digest(dumps([[r['id'], r['sha'], r['offsets']] for r in sources]))


def current_signature(db, app):
    rows = db.execute("SELECT r.id,r.sha,s.offsets FROM primary_reviews r JOIN segments s ON s.review_id=r.id WHERE r.appid=? AND s.outcome IN ('accepted','unresolved') ORDER BY r.recommendationid", (app,)).fetchall()
    return input_signature(rows)


def prepare_game(app, sources, counter, target, seed, template):
    from paging_math import order_snippets, pack, validate_sources
    started = time.monotonic()
    cases, rows = {}, []
    for c in sources:
        text = c['text']
        if digest(text) != c['sha']:
            raise ValueError('Source checksum mismatch: ' + c['id'])
        cases[c['id']] = {'text': text}
        points = [0, *json.loads(c['offsets']), len(text)]
        if points != sorted(set(points)) or points[0] != 0 or points[-1] != len(text):
            raise ValueError('Invalid source offsets: ' + c['id'])
        for i, (a, b) in enumerate(zip(points, points[1:])):
            rows.append({'id': f'{c["id"]}:{i}', 'case_id': c['id'], 'start': a, 'end': b,
                         'text': text[a:b]})
    before_tokens = time.monotonic()
    sizes = counter.counts([r['text'] for r in rows], content=True)
    for row, size in zip(rows, sizes):
        row['content_tokens'] = size
    after_tokens = time.monotonic()
    order, _ = order_snippets(rows, range(len(rows)), 'shuffle', seed, app)
    pages = pack(rows, order, target)
    validate_sources(cases, rows, pages)
    if not sources:
        return [], {'reviews': 0, 'snippets': 0, 'pages': 0, 'prepare_seconds': time.monotonic()-started,
                    'tokenize_seconds': 0., 'input_sha256': input_signature(sources)}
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
        members = [{k: by_id[key][k] for k in ['id', 'case_id', 'start', 'end', 'content_tokens']} for key in page['snippet_ids']]
        records.append((f'{app}:{i}', app, i, page['body'], page['source_tokens'], count,
                        int(page['oversize']), dumps(members), digest(text)))
    return records, {'reviews': len(cases), 'snippets': len(rows), 'pages': len(pages),
        'prepare_seconds': time.monotonic() - started,
        'tokenize_seconds': after_tokens-before_tokens+after_page_tokens-before_page_tokens,
        'input_sha256': input_signature(sources)}


def prepare_from_database(path, app, counter, target, seed, template):
    started = time.monotonic()
    db = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True, timeout=30)
    try:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA query_only=ON')
        sources = read_sources(db, app)
    finally:
        db.close()
    read_seconds = time.monotonic() - started
    records, stats = prepare_game(app, sources, counter, target, seed, template)
    stats['read_seconds'] = read_seconds
    return records, stats


def commit_game(db, app, records, stats):
    started = time.monotonic()
    try:
        db.execute('BEGIN IMMEDIATE')
        if (not records or current_signature(db, app) != stats['input_sha256']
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
