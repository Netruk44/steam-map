"""Additive provenance and experiment storage. Historical rows stay unlinked."""

from datetime import datetime, timezone
import hashlib
import json
import math
import pickle
import platform
import sqlite3


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def create_schema(conn):
    conn.executescript('''
        CREATE TABLE IF NOT EXISTS embedding_templates (
            template_id TEXT PRIMARY KEY, name TEXT NOT NULL, template_text TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS embedding_recipes (
            recipe_id TEXT PRIMARY KEY, template_id TEXT NOT NULL REFERENCES embedding_templates(template_id),
            model_json TEXT NOT NULL, configuration_json TEXT NOT NULL, created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS embedding_batches (
            batch_id TEXT PRIMARY KEY, recipe_id TEXT NOT NULL REFERENCES embedding_recipes(recipe_id),
            appid INTEGER NOT NULL, source_json TEXT NOT NULL, document_count INTEGER NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('prepared','complete')), created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS embedding_batches_recipe_app ON embedding_batches(recipe_id, appid);
        CREATE TABLE IF NOT EXISTS embedding_inputs (
            input_id TEXT PRIMARY KEY, recipe_id TEXT NOT NULL REFERENCES embedding_recipes(recipe_id),
            batch_id TEXT REFERENCES embedding_batches(batch_id), appid INTEGER NOT NULL,
            logical_id TEXT NOT NULL, input_json TEXT NOT NULL, embedding BLOB,
            embedding_sha256 TEXT, dimensions INTEGER, created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS embedding_inputs_batch ON embedding_inputs(batch_id);
        CREATE TABLE IF NOT EXISTS embedding_legacy_links (
            table_name TEXT NOT NULL CHECK(table_name IN ('description_embeddings','review_embeddings','review_singledocument_embeddings')),
            entity_id INTEGER NOT NULL, input_id TEXT NOT NULL REFERENCES embedding_inputs(input_id),
            PRIMARY KEY(table_name, entity_id)
        );
    ''')


def model_identity(model):
    identity = getattr(model, 'get_provenance', None)
    if not callable(identity):
        raise ValueError('Embedding model must expose get_provenance()')
    return {**identity(), 'python_version':platform.python_version(), 'sqlite_version':sqlite3.sqlite_version}


def make_record(template, model, configuration, appid, logical_id, payload):
    return {'template': template, 'model': model_identity(model), 'configuration': configuration,
            'appid': appid, 'logical_id': logical_id, 'payload': payload}


def register_recipe(conn, record):
    template = record['template']
    recipe = {'template_id': template.sha256, 'model': record['model'], 'configuration': record['configuration']}
    recipe_id = digest(recipe)
    conn.execute('INSERT OR IGNORE INTO embedding_templates VALUES (?,?,?,?)',
                 (template.sha256, template.name, template.text, now()))
    if conn.execute('SELECT template_text FROM embedding_templates WHERE template_id=?',(template.sha256,)).fetchone()[0] != template.text:
        raise ValueError('Stored template differs from its identity')
    conn.execute('INSERT OR IGNORE INTO embedding_recipes VALUES (?,?,?,?,?)',
                 (recipe_id, template.sha256, canonical(record['model']), canonical(record['configuration']), now()))
    expected = (template.sha256, canonical(record['model']), canonical(record['configuration']))
    if conn.execute('SELECT template_id,model_json,configuration_json FROM embedding_recipes WHERE recipe_id=?',(recipe_id,)).fetchone() != expected:
        raise ValueError('Stored recipe differs from its identity')
    return recipe_id


def serialize_embedding(embeddings):
    if not embeddings or not embeddings[0]:
        raise ValueError('Embedding result must contain at least one nonempty vector')
    width = len(embeddings[0])
    if any(len(row) != width or any(not math.isfinite(value) for value in row) for row in embeddings):
        raise ValueError('Embedding result has inconsistent dimensions or non-finite values')
    blob = pickle.dumps(embeddings)
    return blob, hashlib.sha256(blob).hexdigest(), width


def record_legacy(conn, table_name, entity_id, embeddings, record):
    """Called in the same transaction as a NEW legacy row's INSERT, never a backfill."""
    actual_appid = (conn.execute('SELECT appid FROM review_embeddings WHERE recommendationid=?',(entity_id,)).fetchone()[0]
                    if table_name == 'review_embeddings' else entity_id)
    if record['appid'] != actual_appid:
        raise ValueError('Embedding provenance belongs to a different game')
    recipe_id = register_recipe(conn, record)
    _, embedding_sha, width = serialize_embedding(embeddings)
    payload = canonical(record['payload'])
    input_id = digest([recipe_id, record['appid'], record['logical_id'], payload])
    conn.execute('INSERT INTO embedding_inputs VALUES (?,?,?,?,?,?,?,?,?,?)',
        (input_id, recipe_id, None, record['appid'], record['logical_id'], payload, None, embedding_sha, width, now()))
    conn.execute('INSERT INTO embedding_legacy_links VALUES (?,?,?)',(table_name, entity_id, input_id))


def batch_identity(recipe_id, appid, source, pages):
    return digest([recipe_id, appid, source, pages])


def cached_batch(conn, batch_id, recipe_id, appid, source, pages):
    row = conn.execute('SELECT recipe_id,appid,source_json,document_count,status FROM embedding_batches WHERE batch_id=?',(batch_id,)).fetchone()
    if row is None:
        return None
    if row[:4] != (recipe_id, appid, canonical(source), len(pages)):
        raise ValueError('Stored batch differs from planned source inputs')
    stored = list(conn.execute('SELECT input_id,logical_id,input_json,embedding,embedding_sha256 FROM embedding_inputs WHERE batch_id=?',(batch_id,)))
    by_id = {item[1]: item for item in stored}
    if len(stored) != len(pages) or len(by_id) != len(pages):
        raise ValueError('Stored batch has missing or duplicate inputs')
    for page in pages:
        logical = f'page:{page["page_index"]}'
        item = by_id.get(logical)
        payload = canonical(page)
        if item is None or item[2] != payload or item[0] != digest([batch_id, logical, payload]):
            raise ValueError('Stored page differs from planned input')
        if row[4] == 'complete' and (item[3] is None or hashlib.sha256(item[3]).hexdigest() != item[4]):
            raise ValueError('Stored embedding checksum mismatch')
    return row[4]


def store_batch(conn, record, source, pages, vectors=None):
    """One game/recipe is atomic. Prepared plans can later acquire real vectors."""
    if not pages:
        raise ValueError('Cannot save an empty review batch')
    if vectors is not None and len(vectors) != len(pages):
        raise ValueError('Need exactly one vector per page')
    with conn:
        recipe_id = register_recipe(conn, record)
        batch_id = batch_identity(recipe_id, record['appid'], source, pages)
        state = cached_batch(conn,batch_id,recipe_id,record['appid'],source,pages)
        if state == 'complete':
            return batch_id
        if state is None:
            conn.execute('INSERT INTO embedding_batches VALUES (?,?,?,?,?,?,?)',
                (batch_id,recipe_id,record['appid'],canonical(source),len(pages),'prepared',now()))
            for page in pages:
                logical, payload = f'page:{page["page_index"]}', canonical(page)
                conn.execute('INSERT INTO embedding_inputs VALUES (?,?,?,?,?,?,?,?,?,?)',
                    (digest([batch_id,logical,payload]),recipe_id,batch_id,record['appid'],logical,payload,None,None,None,now()))
        if vectors is not None:
            dimensions = set()
            for page, vector in zip(pages,vectors):
                blob, checksum, width = serialize_embedding([vector])
                dimensions.add(width)
                conn.execute('UPDATE embedding_inputs SET embedding=?,embedding_sha256=?,dimensions=? WHERE batch_id=? AND logical_id=?',
                    (blob,checksum,width,batch_id,f'page:{page["page_index"]}'))
            if len(dimensions) != 1:
                raise ValueError('Page vector dimensions differ within a batch')
            conn.execute("UPDATE embedding_batches SET status='complete' WHERE batch_id=?",(batch_id,))
    return batch_id
