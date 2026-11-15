#!/usr/bin/env python3
"""Export verified individual-review experiment batches into analysis caches."""

import argparse
import contextlib
import copy
import hashlib
import json
from pathlib import Path
import platform
from string import Formatter

import numpy as np

import cohort
import sqlite_helpers
from run import ROOT, sha256_file, utc_now, write_json, write_manifest


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def load_recipe(conn, recipe_id):
    row = conn.execute('''SELECT r.template_id,r.model_json,r.configuration_json,t.template_text
        FROM embedding_recipes r JOIN embedding_templates t USING(template_id) WHERE r.recipe_id=?''',(recipe_id,)).fetchone()
    if row is None:
        raise ValueError('Experiment recipe not found')
    template_id, raw_model, raw_config, text = row
    model, config = json.loads(raw_model), json.loads(raw_config)
    if hashlib.sha256(text.encode('utf-8')).hexdigest() != template_id:
        raise ValueError('Experiment template checksum mismatch')
    if digest({'template_id':template_id,'model':model,'configuration':config}) != recipe_id:
        raise ValueError('Experiment recipe checksum mismatch')
    if config.get('mode') != 'individual_review_control' or config.get('target_review_text_tokens') is not None:
        raise ValueError('This adapter requires an individual-review experiment; grouped pages must not be presented as independent reviews')
    for _, field, spec, conversion in Formatter().parse(text):
        if field is not None and (spec or conversion or not field.isidentifier()):
            raise ValueError('Experiment template has unsupported field expressions')
    return {'recipe_id':recipe_id,'template_id':template_id,'template_text':text,'model':model,'configuration':config}


def load_batch(conn, row, recipe, frozen_game, dimensions=None):
    batch_id, recipe_id, appid, source_json, document_count, status = row
    if status != 'complete' or recipe_id != recipe['recipe_id'] or appid != frozen_game['appid']:
        raise ValueError('Expected a completed batch for the selected recipe/game')
    source = json.loads(source_json)
    sources = source['reviews']
    ids = [item['review_id'] for item in sources]
    if ids != frozen_game['review_ids']:
        raise ValueError(f'App {appid}: experiment reviews differ from the frozen selection')
    originals = {}
    for item in sources:
        raw = item['text']
        if raw is not None and not isinstance(raw,str):
            raise ValueError('Experiment source review is not text')
        originals[item['review_id']] = raw if raw is not None else ''
    rows = list(conn.execute('''SELECT input_id,recipe_id,appid,logical_id,input_json,embedding,embedding_sha256,dimensions
        FROM embedding_inputs WHERE batch_id=?''',(batch_id,)))
    if len(rows) != document_count or not rows:
        raise ValueError('Experiment batch document count mismatch')
    pages = []
    for record in rows:
        input_id, input_recipe, input_app, logical_id, raw, blob, checksum, width = record
        page = json.loads(raw)
        if (input_recipe != recipe_id or input_app != appid or type(page['page_index']) is not int
                or logical_id != f'page:{page["page_index"]}' or input_id != digest([batch_id,logical_id,canonical(page)])):
            raise ValueError('Experiment input identity mismatch')
        if blob is None or hashlib.sha256(blob).hexdigest() != checksum:
            raise ValueError('Experiment vector checksum mismatch')
        vector = sqlite_helpers.decode_embedding(blob,f'Experiment app {appid}, {logical_id}',dimensions)
        if vector.shape[0] != 1 or vector.shape[1] != width:
            raise ValueError('Expected exactly one vector per experiment document')
        dimensions = vector.shape[1]
        if page['review_count'] != 1 or len(page['spans']) != 1:
            raise ValueError('Individual-review input contains grouped reviews')
        if (type(page['input_token_count']) is not int or page['input_token_count'] <= 0
                or page['input_token_count'] > recipe['model']['max_length']):
            raise ValueError('Recorded input exceeds experiment context')
        span = page['spans'][0]
        rid, start, end = span['review_id'], span['source_start'], span['source_end']
        if rid not in originals or type(start) is not int or type(end) is not int or start < 0 or end < start or end > len(originals[rid]):
            raise ValueError('Experiment source span is outside its review')
        if span['source_text_sha256'] != hashlib.sha256(originals[rid].encode('utf-8')).hexdigest():
            raise ValueError('Experiment source-text checksum mismatch')
        if page['body'] != originals[rid][start:end] or page['text'] != recipe['template_text'].format_map({**source['variables'],'content':page['body']}):
            raise ValueError('Rendered experiment input differs from its template/source')
        pages.append((page,vector[0],input_id,checksum))
    pages.sort(key=lambda item:item[0]['page_index'])
    if [item[0]['page_index'] for item in pages] != list(range(len(pages))):
        raise ValueError('Experiment document indices are not contiguous')
    if digest([recipe_id,appid,source,[item[0] for item in pages]]) != batch_id:
        raise ValueError('Experiment batch checksum mismatch')
    by_review = {rid:[] for rid in ids}
    for page, vector, input_id, checksum in pages:
        by_review[page['spans'][0]['review_id']].append((page,vector,input_id,checksum))
    chunks, offsets, split = [], [0], []
    for rid, text in originals.items():
        position = 0
        members = by_review[rid]
        if not members:
            raise ValueError(f'Review {rid} has no experiment embedding')
        for page,vector,_,_ in members:
            span = page['spans'][0]
            if span['source_start'] != position or (span['source_end'] == position and text):
                raise ValueError('Experiment review coverage has overlaps or gaps')
            position = span['source_end']
            chunks.append(vector)
        if position != len(text) or (not text and len(members) != 1):
            raise ValueError('Experiment review coverage is incomplete')
        offsets.append(len(chunks))
        if len(members) > 1:
            split.append({'review_id':rid,'documents':len(members)})
    identity = digest({'recipe_id':recipe_id,'batch_id':batch_id,'inputs':[[item[2],item[3]] for item in pages]})
    return (np.asarray(chunks,dtype=np.float32),np.asarray(offsets,dtype=np.int64),identity,
            {'batch_id':batch_id,'document_count':len(pages),'split_reviews':split,'source':source})


def export_experiment(args):
    db = args.db.expanduser().resolve(strict=True)
    frozen = cohort.read_frozen(args.cohort.expanduser().resolve(strict=True),False)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True,exist_ok=False)
    (output/'embeddings').mkdir()
    manifest = {'format_version':1,'kind':'experiment_extraction','status':'running','started_at':utc_now(),
        'reference_cohort':{'file':str(args.cohort.resolve()),'file_sha256':sha256_file(args.cohort)},
        'configuration':{'selection':frozen['selection'],'selected_appids':[game['appid'] for game in frozen['games']],
            'include_descriptions':False,'dtype':'float32','normalization':'Preserve experiment chunk vectors; per-review pooling downstream',
            'ordering':'Frozen app IDs and review IDs; source order within each split review'},
        'software':{'python':platform.python_version(),'numpy':np.__version__,
            'implementation_sha256':{name:sha256_file(ROOT/name) for name in ('import_experiment.py','sqlite_helpers.py')}},'games':[]}
    write_manifest(output,manifest)
    try:
        with contextlib.closing(sqlite_helpers.create_connection(db,args.immutable)) as conn:
            snapshot = sqlite_helpers.snapshot_metadata(conn,db,args.immutable)
            manifest['source'] = snapshot
            recipe = load_recipe(conn,args.recipe_id)
            manifest['embedding_provenance'] = {**recipe,'source':'Verified generation recipe and saved input snapshots; historical provenance is not inferred'}
            dimensions, snapshots = None, {}
            for game in frozen['games']:
                appid = game['appid']
                records = list(conn.execute('''SELECT batch_id,recipe_id,appid,source_json,document_count,status
                    FROM embedding_batches WHERE recipe_id=? AND appid=? AND status='complete' ORDER BY batch_id''',(args.recipe_id,appid)))
                if args.batch_id:
                    records = [record for record in records if record[0] in args.batch_id]
                # Never silently choose a recent source version or intersect review sets.
                if len(records) != 1:
                    raise ValueError(f'App {appid}: expected exactly one completed batch; found {len(records)}. Select explicit --batch-id values if multiple versions exist.')
                chunks,offsets,identity,details = load_batch(conn,records[0],recipe,game,dimensions)
                dimensions = chunks.shape[1]
                original = {item['review_id']:item['text'] for item in details['source']['reviews']}
                current = dict(conn.execute('SELECT recommendationid,review FROM appreviews WHERE appid=?',(appid,)))
                changed = [rid for rid,text in original.items() if rid not in current or current[rid] != text]
                if changed:
                    raise ValueError(f'App {appid}: analysis evidence text differs from saved experiment inputs: {changed}')
                relative = f'embeddings/{appid}.npz'
                np.savez(output/relative,appid=np.asarray(appid,dtype=np.int64),review_ids=np.asarray(game['review_ids'],dtype=np.int64),
                         review_chunks=chunks,review_chunk_offsets=offsets)
                manifest['games'].append({'appid':appid,'groups':cohort.group_memberships(frozen['selection'])[appid],
                    'review_count':len(game['review_ids']),'review_chunk_count':len(chunks),'description_chunk_count':0,
                    'dimensions':dimensions,'input_embeddings_sha256':identity,'file':relative,'file_sha256':sha256_file(output/relative),
                    'experiment_batch_id':details['batch_id'],'split_reviews':details['split_reviews'],
                    'evidence_text_verified_against_generation':True})
                snapshots[str(appid)] = details['source']
                print(f'Exported app {appid}: {len(game["review_ids"])} reviews / {len(chunks)} documents',flush=True)
            snapshot['files_after'] = sqlite_helpers.source_files(db)
            snapshot['files_changed_during_run'] = snapshot['files_before'] != snapshot['files_after']
            if args.immutable and snapshot['files_changed_during_run']:
                raise ValueError('Immutable experiment database changed during export')
        result = copy.deepcopy(frozen)
        result['source'] = snapshot
        by_id = {record['appid']:record for record in manifest['games']}
        for game in result['games']:
            game['input_embeddings_sha256'] = by_id[game['appid']]['input_embeddings_sha256']
        write_json(output/'cohort.json',result)
        write_json(output/'generation-sources.json',{'recipe':recipe,'games':snapshots})
        manifest['dimensions'] = dimensions
        manifest['cohort'] = {'file':'cohort.json','file_sha256':sha256_file(output/'cohort.json')}
        manifest['generation_sources'] = {'file':'generation-sources.json','file_sha256':sha256_file(output/'generation-sources.json')}
        manifest['summary'] = {'game_count':len(manifest['games']),'review_count':sum(game['review_count'] for game in manifest['games']),
            'document_count':sum(game['review_chunk_count'] for game in manifest['games']),
            'split_reviews':[{'appid':game['appid'],**split} for game in manifest['games'] for split in game['split_reviews']]}
        manifest['status'] = 'complete'
    except BaseException as exc:
        manifest['status'],manifest['error'] = 'failed',f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest['finished_at'] = utc_now()
        write_manifest(output,manifest)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',type=Path,required=True)
    parser.add_argument('--recipe-id',required=True)
    parser.add_argument('--batch-id',action='append',help='Repeat to resolve multiple completed source versions explicitly')
    parser.add_argument('--cohort',type=Path,required=True,help='Original frozen cohort; app/review membership is preserved, embedding hashes are regenerated')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--immutable',action='store_true')
    return parser.parse_args(argv)


if __name__ == '__main__':
    print(export_experiment(parse_args()))
