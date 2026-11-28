"""Reusable map representations and bounded snapshots of current embeddings."""
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from tqdm import tqdm
from common import GAME_PREDICATE, check_vectors, digest, dumps, meta, table_exists
from shared.store_embeddings import current_store, description_text


REVIEW_ONLY = {'id': 'reviews', 'label': 'Review pages', 'review_weight': 1., 'store_weight': 0.}


def load_settings(path, selected=None):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or set(data) != {'version', 'datasets'} or type(data['version']) is not int or data['version'] != 1:
        raise ValueError('Map settings require version 1 and a datasets list')
    if not isinstance(data['datasets'], list) or not data['datasets']:
        raise ValueError('Map settings datasets must be a nonempty list')
    seen = set()
    for item in data['datasets']:
        if not isinstance(item, dict) or set(item) != set(REVIEW_ONLY):
            raise ValueError('Each dataset requires id, label, review_weight and store_weight')
        name = item['id']
        if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9-]{0,63}', name) or name in seen:
            raise ValueError('Dataset IDs must be unique lowercase names, using letters, digits and hyphens')
        seen.add(name)
        if not isinstance(item['label'], str) or not item['label'].strip():
            raise ValueError('Dataset labels must be nonempty strings')
        for key in ('review_weight', 'store_weight'):
            value = item[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError('Embedding weights must be finite nonnegative numbers')
        if not any(item[k] > 0 for k in ('review_weight', 'store_weight')):
            raise ValueError('At least one embedding weight must be positive')
    if selected is not None:
        if not selected or len(set(selected)) != len(selected) or not set(selected) <= seen:
            raise ValueError('Selected dataset IDs must be unique and present in the settings')
        data['datasets'] = [item for item in data['datasets'] if item['id'] in selected]
    return data


def combine(review, store, definition):
    parts = [(v, definition[k]) for v, k in [(review, 'review_weight'), (store, 'store_weight')]
             if v is not None and definition[k] > 0]
    if not parts:
        return None
    # Preserve existing review-only profile bytes and checkpoint identities.
    if len(parts) == 1 and parts[0][0] is review:
        return review
    dimension = len(parts[0][0])
    if any(len(v) != dimension for v, _ in parts):
        raise ValueError('Store and review embedding dimensions differ')
    # Scaling weights by their maximum avoids overflow for large JSON values.
    scale = max(w for _, w in parts)
    vector = np.zeros(dimension, dtype=np.float64)
    for value, weight in parts:
        value = np.asarray(value, dtype=np.float64)
        norm = np.sqrt(np.dot(value, value))
        if not np.isfinite(value).all() or not np.isfinite(norm) or norm <= 0:
            raise ValueError('Invalid component embedding')
        vector += (weight / scale) * value / norm
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError('Weighted embeddings cancel or are invalid')
    return (vector / norm).astype('<f4')


def membership_policy(definition):
    if not definition['store_weight']:
        return 'review'
    if not definition['review_weight']:
        return 'store'
    return 'both' if definition.get('require_both') else 'either'


def snapshot_profiles(db, definition, output, fallback_dimension=0, metadata=None):
    return snapshot_profiles_many(db, [(definition, output, fallback_dimension, metadata)])[0]


def snapshot_profiles_many(db, targets, check_cancel=lambda: None):
    """Read each component once and stream all requested profile banks."""
    wants_review = any(definition['review_weight'] > 0 for definition, *_ in targets)
    wants_store = any(definition['store_weight'] > 0 for definition, *_ in targets)
    legacy_config = meta(db, 'store_embedding_config')
    paged_config = meta(db, 'store_page_embedding_config')
    store_config = paged_config or legacy_config
    review_config = meta(db, 'embedding_config')
    use_paged = wants_store and paged_config is not None and table_exists(db, 'store_profiles')
    use_legacy = (wants_store and legacy_config is not None and table_exists(db, 'store_vectors')
                  and (paged_config is None or (paged_config['recipe'], paged_config['device']) ==
                       (legacy_config['recipe'], legacy_config['device'])))
    use_store = use_paged or use_legacy
    if use_store and any(d['review_weight'] and d['store_weight'] for d, *_ in targets) and review_config is not None:
        if store_config['recipe']['model'] != review_config['recipe']['model']:
            raise ValueError('Store and review embeddings use incompatible model recipes')
    joins = 'LEFT JOIN profiles p USING(appid)'
    columns = 'p.dimension,p.vector,p.sha'
    if use_paged:
        joins += ' LEFT JOIN store_profiles sp USING(appid) LEFT JOIN store_page_sources ss USING(appid)'
        columns += ',sp.appid AS paged_appid,ss.source_sha AS paged_source_sha,sp.dimension AS paged_dimension,sp.vector AS paged_vector,sp.sha AS paged_sha'
    if use_legacy:
        joins += ' LEFT JOIN store_vectors s USING(appid)'
        columns += ',s.appid AS store_appid,s.source_sha,s.document_sha,s.text,s.input_tokens,s.recipe_sha,s.dimension AS store_dimension,s.vector AS store_vector,s.sha AS store_sha'
    candidates = []
    if wants_review:
        candidates.append('p.appid IS NOT NULL')
    if use_paged:
        candidates.append('sp.appid IS NOT NULL')
    if use_legacy:
        candidates.append('s.appid IS NOT NULL')
    query = f'SELECT g.*, {columns} FROM games g {joins} WHERE ({" OR ".join(candidates) or "0"}) AND {GAME_PREDICATE} ORDER BY g.appid'
    states = [dict(appids=[], shared={}, coverage=dict(review_only=0, store_only=0, both=0, stale_store=0),
                   dimension=None, identity=hashlib.sha256()) for _ in targets]
    policies = [membership_policy(definition) for definition, *_ in targets]
    raw_paths = [output / 'profiles.raw.tmp' for _, output, *_ in targets]
    try:
        with ExitStack() as stack:
            streams = [stack.enter_context(path.open('wb')) for path in raw_paths]
            label = targets[0][0]['id'] if len(targets) == 1 else f'{len(targets)} weight settings'
            for row in tqdm(db.execute(query), desc=f'Snapshot {label}', smoothing=0):
                check_cancel()
                review = store = None
                if wants_review and row['vector'] is not None:
                    review = check_vectors(row['vector'], row['dimension'], row['sha'])
                had_store = False
                if use_paged and row['paged_appid'] is not None:
                    had_store = True
                    if digest(description_text(row['details'])) == row['paged_source_sha']:
                        store = check_vectors(row['paged_vector'], row['paged_dimension'], row['paged_sha'])
                if store is None and use_legacy and row['store_appid'] is not None:
                    had_store = True
                    if current_store(row, row['details'], legacy_config):
                        if (digest(row['text']) != row['source_sha'] or
                                digest(legacy_config['recipe']['template_text'].replace('{content}', row['text'])) != row['document_sha']):
                            raise ValueError('Store input checksum mismatch')
                        store = check_vectors(row['store_vector'], row['store_dimension'], row['store_sha'])
                app = row['appid']
                app_key = str(app)
                summary = {'label': row['label'], 'total_reviews': row['total_reviews'], 'review_score': row['review_score']}
                for (definition, _, _, metadata), state, stream, policy in zip(targets, states, streams, policies):
                    review_part = review if definition['review_weight'] else None
                    store_part = store if definition['store_weight'] else None
                    if definition['store_weight'] and had_store and store is None:
                        state['coverage']['stale_store'] += 1
                    if policy == 'both' and (review_part is None or store_part is None):
                        continue
                    value = combine(review_part, store_part, definition)
                    if value is None:
                        continue
                    if state['dimension'] is None:
                        state['dimension'] = len(value)
                    if len(value) != state['dimension']:
                        raise ValueError('Map embedding dimension changed within a dataset')
                    blob = np.asarray(value, dtype='<f4').tobytes()
                    stream.write(blob)
                    state['appids'].append(app)
                    state['identity'].update(dumps([app, digest(blob)]).encode())
                    kind = 'both' if review_part is not None and store_part is not None else ('review_only' if review_part is not None else 'store_only')
                    state['coverage'][kind] += 1
                    state['shared'][app_key] = summary.copy()
                    if metadata is not None:
                        metadata(app, row['details'])
        for (definition, output, fallback, _), raw, state in zip(targets, raw_paths, states):
            check_cancel()
            size = len(state['appids'])
            dimension = state['dimension'] = state['dimension'] or fallback
            values = np.lib.format.open_memmap(output / 'profiles.tmp.npy', mode='w+', dtype='<f4', shape=(size, dimension))
            if size:
                source = np.memmap(raw, mode='r', dtype='<f4', shape=(size, dimension))
                for start in range(0, size, 1024):
                    check_cancel()
                    values[start:start+1024] = source[start:start+1024]
                del source
            values.flush()
            del values
            raw.unlink()
            state['profiles_sha256'] = state.pop('identity').hexdigest()
            state['recipes'] = {}
            if definition['review_weight'] > 0:
                state['recipes']['review'] = review_config
            if definition['store_weight'] > 0:
                state['recipes']['store'] = store_config
        return states
    finally:
        for raw in raw_paths:
            raw.unlink(missing_ok=True)
