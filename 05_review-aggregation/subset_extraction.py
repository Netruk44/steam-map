#!/usr/bin/env python3
"""Create an explicit review/game subset of verified caches without re-embedding."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

import pool
from run import ROOT, positive_int, sha256_file, utc_now, write_json, write_manifest


def build_subset(args):
    root = args.input.expanduser().resolve(strict=True)
    source,frozen = pool.load_inputs(root)
    if frozen['include_descriptions']:
        raise ValueError('This subset tool currently supports review-only extractions')
    selected = set(args.appid or [game['appid'] for game in frozen['games']])
    excluded = set(args.exclude_review_id or [])
    if not selected or not selected.issubset({game['appid'] for game in frozen['games']}):
        raise ValueError('Requested subset games are outside the source cohort')
    records = [game for game in frozen['games'] if game['appid'] in selected]
    available = {rid for game in records for rid in game['review_ids']}
    if not excluded.issubset(available):
        raise ValueError('Excluded review IDs must belong to the selected source games')
    if any(not (set(game['review_ids'])-excluded) for game in records):
        raise ValueError('Filtering would remove all reviews for a selected game')
    result = copy.deepcopy(frozen)
    result['selection']['groups'] = [{**group,'appids':[appid for appid in group['appids'] if appid in selected]}
        for group in frozen['selection']['groups'] if any(appid in selected for appid in group['appids'])]
    result['selection']['cache_subset'] = {'appids':sorted(selected),'excluded_review_ids':sorted(excluded)}
    result['games'] = []
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True,exist_ok=False)
    (output/'embeddings').mkdir()
    manifest = {'format_version':1,'kind':'extraction_subset','status':'running','started_at':utc_now(),
        'source':copy.deepcopy(source['source']),'dimensions':source['dimensions'],
        'configuration':{**source['configuration'],'selection':result['selection'],'selected_appids':sorted(selected)},
        'embedding_provenance':copy.deepcopy(source.get('embedding_provenance')),
        'parent':{'directory':str(root),'manifest_sha256':sha256_file(root/'manifest.json'),'excluded_review_ids':sorted(excluded)},
        'software':{'implementation_sha256':sha256_file(ROOT/'subset_extraction.py')},'games':[]}
    write_manifest(output,manifest)
    try:
        by_id = {game['appid']:game for game in source['games']}
        for game in records:
            appid = game['appid']
            original = by_id[appid]
            chunks,offsets = pool.load_cache(root,original,game)
            keep = [index for index,rid in enumerate(game['review_ids']) if rid not in excluded]
            ids = [game['review_ids'][index] for index in keep]
            pieces = [chunks[offsets[index]:offsets[index+1]] for index in keep]
            values = np.concatenate(pieces,axis=0)
            starts = np.asarray([0]+np.cumsum([len(piece) for piece in pieces]).tolist(),dtype=np.int64)
            fingerprint = hashlib.sha256()
            fingerprint.update(json.dumps({'parent':original['input_embeddings_sha256'],'review_ids':ids},sort_keys=True).encode())
            fingerprint.update(values.tobytes())
            identity = fingerprint.hexdigest()
            relative = f'embeddings/{appid}.npz'
            np.savez(output/relative,appid=np.asarray(appid,dtype=np.int64),review_ids=np.asarray(ids,dtype=np.int64),
                review_chunks=values,review_chunk_offsets=starts)
            record = {**original,'review_count':len(ids),'review_chunk_count':len(values),'groups':[
                group['name'] for group in result['selection']['groups'] if appid in group['appids']],
                'input_embeddings_sha256':identity,'file':relative,'file_sha256':sha256_file(output/relative),
                'parent_input_embeddings_sha256':original['input_embeddings_sha256'],
                'split_reviews':[{'review_id':rid,'documents':int(count)} for rid,count in zip(ids,np.diff(starts)) if count>1]}
            manifest['games'].append(record)
            result['games'].append({**game,'review_ids':ids,'input_embeddings_sha256':identity})
        write_json(output/'cohort.json',result)
        manifest['cohort'] = {'file':'cohort.json','file_sha256':sha256_file(output/'cohort.json')}
        if source.get('generation_sources'):
            path = pool.input_path(root,source['generation_sources']['file'])
            if sha256_file(path) != source['generation_sources']['file_sha256']:
                raise ValueError('Generation source snapshot checksum mismatch')
            snapshots = json.loads(path.read_text())
            snapshots['games'] = {str(appid):value for appid,value in snapshots['games'].items() if int(appid) in selected}
            for value in snapshots['games'].values():
                value['reviews'] = [review for review in value['reviews'] if review['review_id'] not in excluded]
            snapshots['cache_subset'] = result['selection']['cache_subset']
            write_json(output/'generation-sources.json',snapshots)
            manifest['generation_sources'] = {'file':'generation-sources.json','file_sha256':sha256_file(output/'generation-sources.json')}
        manifest['summary'] = {'game_count':len(records),'review_count':sum(game['review_count'] for game in manifest['games']),
            'document_count':sum(game['review_chunk_count'] for game in manifest['games']),'excluded_review_ids':sorted(excluded)}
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
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--appid',type=positive_int,action='append')
    parser.add_argument('--exclude-review-id',type=positive_int,action='append')
    args = parser.parse_args(argv)
    if not args.appid and not args.exclude_review_id:
        parser.error('Provide --appid and/or --exclude-review-id')
    return args


if __name__=='__main__':
    print(build_subset(parse_args()))
