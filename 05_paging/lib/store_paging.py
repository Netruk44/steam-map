"""Prepare store pages and adopt exact one-page legacy embeddings."""
from bisect import bisect_right
from contextlib import ExitStack
from pathlib import Path
import re

from tqdm import tqdm

from common import GAME_PREDICATE, check_vectors, digest, meta, put, table_exists, writer
from page_template import choose_local
from shared.store_embeddings import TEMPLATE, description_text, ensure_store_page_schema, recipe_sha


TEMPLATE_PATH = Path(__file__).resolve().parents[1] / 'store-template.txt'


def description_pages(text, template, model):
    """Partition exact text, preferring line breaks, then sentences, then hard cuts."""
    def count(body):
        return model.count_document_tokens(template.replace('{content}', body))

    paragraphs = [match.end() for match in re.finditer(r'\n+', text)]
    sentences = [match.end() for match in re.finditer(r'(?<=[.!?。！？])[^\S\n]+|[。！？]', text)]
    start = 0
    whole_tokens = count(text)
    while start < len(text):
        end = len(text) if start == 0 else min(len(text), start + model.max_length)
        tokens = whole_tokens if start == 0 else count(text[start:end])
        while tokens <= model.max_length and end < len(text):
            end = min(len(text), start + 2*(end-start))
            tokens = count(text[start:end])
        if tokens > model.max_length:
            # Find a fitting character span using actual rendered token counts.
            low, high = start, end
            while high - low > 1:
                middle = (low + high) // 2
                if count(text[start:middle]) <= model.max_length:
                    low = middle
                else:
                    high = middle
            if low == start:
                raise ValueError('Store template leaves no room for the next source character')
            end = low
            for boundaries in (paragraphs, sentences):
                index = bisect_right(boundaries, low) - 1
                if index >= 0 and boundaries[index] > start + (low-start)//2 and count(text[start:boundaries[index]]) <= model.max_length:
                    end = boundaries[index]
                    break
            tokens = count(text[start:end])
        body = text[start:end]
        content_tokens = len(model.tokenize_content(body))
        if not 0 < tokens <= model.max_length or content_tokens <= 0:
            raise ValueError('Store template cannot produce usable pages within the embedding context')
        yield body, content_tokens, tokens, digest(template.replace('{content}', body))
        start = end


def select_store_template(db, run, model_factory):
    legacy = meta(db, 'store_embedding_config')
    stored = meta(db, 'store_page_template', legacy['recipe']['template_text'] if legacy else TEMPLATE)
    local = TEMPLATE_PATH.read_bytes().decode('utf-8')
    if local == stored:
        return stored
    with ExitStack() as stack:
        for phase in ('store-embedding', 'pooling'):
            stack.enter_context(writer(run, phase))
        has_legacy = table_exists(db, 'store_vectors')
        count = db.execute('SELECT count(*) FROM store_page_vectors').fetchone()[0]
        if has_legacy:
            count += db.execute('SELECT count(*) FROM store_vectors').fetchone()[0]
        fresh = not count and legacy is None and meta(db, 'store_page_template') is None
        if not fresh and not choose_local(TEMPLATE_PATH, local, stored, count, source='store'):
            return stored
        if local.count('{content}') != 1:
            raise ValueError(f'{TEMPLATE_PATH} must contain exactly one {{content}} placeholder')
        model = model_factory()
        if model.count_document_tokens(local.replace('{content}', '')) >= model.max_length:
            raise ValueError('Store template leaves no usable embedding context; old vectors retained')
        if count:
            rows = db.execute(f'SELECT g.details FROM games g WHERE {GAME_PREDICATE}')
            with tqdm(rows, desc='Validate changed store template', unit='game', smoothing=0) as progress:
                for row in progress:
                    for _ in description_pages(description_text(row['details']), local, model):
                        pass
        db.execute('BEGIN IMMEDIATE')
        with db:
            for table in ('store_profile_inputs', 'store_profiles', 'store_pages', 'store_page_sources', 'store_page_vectors'):
                db.execute(f'DELETE FROM {table}')
            if has_legacy:
                db.execute('DELETE FROM store_vectors')
            prior = meta(db, 'store_page_embedding_config')
            if prior:
                put(db, 'store_page_embedding_config', {**prior, 'recipe': {**prior['recipe'], 'template_text': local}})
            db.execute("DELETE FROM meta WHERE key='store_pooling_config'")
            put(db, 'store_page_template', local)
            put(db, 'store-embedding_status', 'pending')
            put(db, 'store_pooling_status', 'pending')
    return local


def pack_store(db, run, recipe, model_factory):
    ensure_store_page_schema(db)
    template = select_store_template(db, run, model_factory)
    put(db, 'store_page_template', template)
    db.commit()
    legacy = meta(db, 'store_embedding_config')
    expected = {**recipe, 'template_text': template}
    legacy_runtime = meta(db, 'store_embedding_runtime')
    can_adopt = (legacy and legacy_runtime and legacy['recipe'] == expected
                 and table_exists(db, 'store_vectors'))
    db.execute('BEGIN IMMEDIATE')
    with db:
        for table in ('store_profile_inputs', 'store_profiles', 'store_pages', 'store_page_sources'):
            db.execute(f'DELETE FROM {table} WHERE appid NOT IN (SELECT g.appid FROM games g WHERE {GAME_PREDICATE})')
    counts = dict(prepared=0, unchanged=0, no_description=0, split=0, reused_vectors=0)
    total = db.execute(f'SELECT count(*) FROM games g WHERE {GAME_PREDICATE}').fetchone()[0]
    after = -1
    model = None
    tokenizer_runtime = None
    pin_config = {'version': 1, 'device': legacy['device'], 'recipe': expected} if can_adopt else None
    with tqdm(total=total, desc='Pack store descriptions', unit='game', smoothing=0) as progress:
        while True:
            rows = db.execute(f'''SELECT g.appid,g.details,s.source_sha FROM games g
                LEFT JOIN store_page_sources s USING(appid)
                WHERE g.appid>? AND {GAME_PREDICATE} ORDER BY g.appid LIMIT 128''', (after,)).fetchall()
            if not rows:
                break
            after = rows[-1]['appid']
            for row in rows:
                app = row['appid']
                text = description_text(row['details'])
                source_sha = digest(text)
                if row['source_sha'] == source_sha:
                    counts['unchanged'] += 1
                    continue
                pages = []
                if text:
                    if model is None:
                        model = model_factory()
                        if can_adopt:
                            tokenizer_runtime = model.get_provenance()
                    pages = list(description_pages(text, template, model))
                db.execute('BEGIN IMMEDIATE')
                with db:
                    now = db.execute(f'SELECT g.details FROM games g WHERE g.appid=? AND {GAME_PREDICATE}', (app,)).fetchone()
                    if now is None or digest(description_text(now['details'])) != source_sha:
                        continue
                    for table in ('store_profile_inputs', 'store_profiles', 'store_pages'):
                        db.execute(f'DELETE FROM {table} WHERE appid=?', (app,))
                    db.executemany('INSERT INTO store_pages VALUES (?,?,?,?,?,?,?)',
                                   [(f'{app}:{number}', app, number, *page) for number, page in enumerate(pages)])
                    db.execute('INSERT OR REPLACE INTO store_page_sources VALUES (?,?)', (app, source_sha))
                    if can_adopt and len(pages) == 1 and legacy_runtime == tokenizer_runtime:
                        old = db.execute('SELECT * FROM store_vectors WHERE appid=?', (app,)).fetchone()
                        _, _, tokens, document_sha = pages[0]
                        if (old and old['source_sha'] == source_sha and old['text'] == text
                                and old['document_sha'] == document_sha and old['input_tokens'] == tokens
                                and old['recipe_sha'] == recipe_sha(legacy)):
                            check_vectors(old['vector'], old['dimension'], old['sha'])
                            current = meta(db, 'store_page_embedding_config')
                            runtime = meta(db, 'store_page_embedding_runtime')
                            if current in (None, pin_config) and runtime in (None, legacy_runtime):
                                if current is None:
                                    put(db, 'store_page_embedding_config', pin_config)
                                if runtime is None:
                                    put(db, 'store_page_embedding_runtime', legacy_runtime)
                                counts['reused_vectors'] += db.execute('INSERT OR IGNORE INTO store_page_vectors VALUES (?,?,?,?)',
                                    (document_sha, old['dimension'], old['vector'], old['sha'])).rowcount
                    counts['prepared'] += bool(pages)
                    counts['split'] += len(pages) > 1
                    counts['no_description'] += not pages
            progress.update(len(rows))
    print('Store paging:', counts, flush=True)
    return counts
