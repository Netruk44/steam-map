"""Fresh, side-by-side individual/page experiments using the sequential runner."""

import contextlib
import hashlib
import json
from pathlib import Path
import sys
import threading

from tqdm import tqdm

import document_preparation as preparation
import embedding_provenance as provenance
from embedding_templates import game_values, load_template
import sqlite_helpers


# This runner is single-process. Progress needs a thread lock, not a
# multiprocessing semaphore (which can trigger cleanup warnings on macOS).
tqdm.set_lock(threading.RLock())


def select_games(conn, appids=(), cohort_path=None, limit=None, require_tags=False):
    if sum((bool(appids), cohort_path is not None, limit is not None)) != 1:
        raise ValueError('Experiments require exactly one of --appid, --cohort or --limit')
    frozen = None
    if cohort_path:
        data = json.loads(Path(cohort_path).read_text(encoding='utf-8'))
        if isinstance(data,dict) and 'games' in data:
            if data.get('status','complete') != 'complete':
                raise ValueError('Frozen cohort must be complete')
            records = data['games']
            if (not isinstance(records,list) or not records
                    or any(not isinstance(record,dict) or type(record.get('appid')) is not int
                           or record['appid'] <= 0 or not isinstance(record.get('review_ids'),list) for record in records)):
                raise ValueError('Frozen cohort must contain games with positive app IDs and review-ID lists')
            frozen = {record['appid']: record['review_ids'] for record in records}
            if len(frozen) != len(records):
                raise ValueError('Frozen cohort contains duplicate app IDs')
            requested = sorted(frozen)
            for ids in frozen.values():
                if not ids or any(type(rid) is not int or rid <= 0 for rid in ids) or sorted(set(ids)) != ids:
                    raise ValueError('Frozen review IDs must be positive, sorted and unique')
        elif isinstance(data,list):
            requested = data
        elif isinstance(data,dict) and isinstance(data.get('appids'),list):
            requested = data['appids']
        else:
            raise ValueError('Cohort must contain frozen games or a list of appids')
    else:
        requested = list(appids)
    if any(type(appid) is not int or appid <= 0 for appid in requested):
        raise ValueError('App IDs must be positive integers')
    eligible = []
    query = '''SELECT DISTINCT d.appid,d.content_descriptors FROM appdetails d
               JOIN appreviews r USING(appid) WHERE d.type='game' ORDER BY d.appid'''
    for appid, descriptors in conn.execute(query):
        if any(value in sqlite_helpers.banned_descriptors for value in json.loads(descriptors or '[]')):
            continue
        if require_tags and not conn.execute('SELECT 1 FROM app_tags WHERE appid=? LIMIT 1',(appid,)).fetchone():
            continue
        eligible.append(appid)
    if limit is not None:
        if limit > len(eligible):
            raise ValueError(f'Requested {limit} games, but only {len(eligible)} are eligible')
        requested = eligible[:limit]
    missing = sorted(set(requested) - set(eligible))
    if missing:
        raise ValueError(f'Requested games are missing reviews, tags, or are excluded by the existing eligibility rules: {missing}')
    if not requested:
        raise ValueError('No games selected')
    return sorted(set(requested)), frozen


def source_snapshot(conn, appid, review_ids=None):
    # One per-game SQLite snapshot; no write transaction is held during inference.
    conn.execute('BEGIN')
    try:
        app = sqlite_helpers.get_json_for_appid(conn, appid)
        tags = sqlite_helpers.get_tags_for_appid(conn, appid)
        raw = sqlite_helpers.get_input_reviews_for_appid(conn, appid)
        if review_ids is not None:
            if not set(review_ids).issubset(raw):
                raise ValueError(f'App {appid}: frozen review IDs missing from source')
            raw = {rid: raw[rid] for rid in review_ids}
        if not app or not raw:
            raise ValueError(f'App {appid}: missing game metadata or reviews')
        if any(text is not None and not isinstance(text,str) for text in raw.values()):
            raise ValueError(f'App {appid}: review text must be a string or NULL')
        values = game_values(app,tags)
        source = {'variables':values,'reviews':[{'review_id':rid,'text':text,'was_null':text is None} for rid,text in sorted(raw.items())]}
    finally:
        conn.rollback()
    return source, {rid:text if text is not None else '' for rid,text in raw.items()}


def run_experiment(db, model, *, target=None, seeds=None, appids=(), cohort_path=None,
                   limit=None, require_tags=False, prepare_only=False, template_path=None):
    template = load_template('reviews', template_path)
    seeds = tuple(seeds or (0,1,2)) if target is not None else (None,)
    summary = {'games':0,'prepared_batches':0,'generated_batches':0,'cached_batches':0,'pages':0,'batches':[]}
    with contextlib.closing(sqlite_helpers.create_connection(db)) as conn:
        selected, frozen = select_games(conn,appids,cohort_path,limit,require_tags)
        description = 'Preparing experiment games' if prepare_only else 'Embedding experiment games'
        with tqdm(selected,desc=description,unit='game',position=0,dynamic_ncols=True,disable=None) as games_bar:
            for appid in games_bar:
                games_bar.set_postfix(appid=appid,stage='preparing')
                source, reviews = source_snapshot(conn,appid,frozen[appid] if frozen is not None else None)
                for review in source['reviews']:
                    review['text_token_count'] = preparation.content_tokens(model,reviews[review['review_id']])
                prefix = template.prefix(source['variables'])
                for seed in dict.fromkeys(seeds):
                    config = {'mode':'review_pages' if target is not None else 'individual_review_control',
                        'target_review_text_tokens':target,'order_seed':seed,
                        'algorithm':preparation.ALGORITHM,'review_framing':'Raw source spans; separator '+repr(preparation.SEPARATOR)+'; review IDs are provenance only',
                        'weight':'Sum of content-only token counts of source spans; excludes prefix, review IDs, separators and model special tokens',
                        'implementation_sha256':{name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                            for name in ('document_preparation.py','embedding_templates.py','review_experiments.py')}}
                    record = provenance.make_record(template,model,config,appid,'batch',{})
                    pages = preparation.prepare_review_pages(reviews,prefix,model,target,seed or 0,appid)
                    if not pages:
                        raise ValueError(f'App {appid}: no pages prepared')
                    with conn:
                        recipe_id = provenance.register_recipe(conn,record)
                    batch_id = provenance.batch_identity(recipe_id,appid,source,pages)
                    state = provenance.cached_batch(conn,batch_id,recipe_id,appid,source,pages)
                    if state == 'complete':
                        summary['cached_batches'] += 1
                    else:
                        # Retain the exact planned inputs even if inference fails.
                        provenance.store_batch(conn,record,source,pages)
                        if prepare_only:
                            summary['prepared_batches'] += 1
                        else:
                            vectors = []
                            order = f' · seed {seed}' if seed is not None else ''
                            games_bar.set_postfix(appid=appid,seed=seed,stage='embedding')
                            try:
                                with tqdm(pages,desc=f'App {appid}{order}',unit='doc',position=1,
                                          leave=False,dynamic_ncols=True,disable=None) as documents_bar:
                                    for page in documents_bar:
                                        vectors.append(model.generate_embedding_for_document(page['text']))
                                games_bar.set_postfix(appid=appid,seed=seed,stage='saving')
                                provenance.store_batch(conn,record,source,pages,vectors)
                                summary['generated_batches'] += 1
                            finally:
                                clear = getattr(model,'clear_cache',None)
                                if callable(clear):
                                    clear()
                    status = 'cached' if state == 'complete' else 'prepared' if prepare_only else 'generated'
                    games_bar.set_postfix(appid=appid,seed=seed,status=status)
                    summary['pages'] += len(pages)
                    summary['batches'].append({'appid':appid,'seed':seed,'recipe_id':recipe_id,'batch_id':batch_id,'page_count':len(pages)})
                    tqdm.write(f'App {appid} · seed {seed} · {len(pages)} documents · {status}',file=sys.stderr)
                summary['games'] += 1
    return summary
