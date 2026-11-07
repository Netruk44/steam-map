#!/usr/bin/env python3
"""Fresh matched whole/segmented review embeddings, kept outside dataset databases."""
import argparse
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
import time
import warnings

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'

import numpy as np

ROOT = Path(__file__).resolve().parent
WRAPPER = ROOT.parent / '02_embeddingdataset/qwen3_model.py'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            value.update(block)
    return value.hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def load_model_class(path):
    spec = importlib.util.spec_from_file_location('split_experiment_qwen', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Qwen3Model


def prepare(base, output):
    if output.exists():
        raise FileExistsError(output)
    manifest_path = base / 'report/manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    verification = json.loads((base / 'report/verification.json').read_bytes())
    if verification['status'] != 'verified' or verification['manifest_sha256'] != digest(manifest_path):
        raise ValueError('Requires the verified completed segmentation report')
    pins = {str(manifest_path): digest(manifest_path)}
    for path, checksum in manifest['inputs'].items():
        if digest(Path(path)) != checksum:
            raise ValueError('Segmentation input changed: ' + path)
        pins[path] = checksum
    for name, checksum in manifest['files'].items():
        path = base / 'report' / name
        if digest(path) != checksum:
            raise ValueError('Segmentation report changed')
        pins[str(path)] = checksum
    data = json.loads((base / 'report/metrics.json').read_bytes())
    panel = data['panel']
    source_path = Path(panel['source_snapshot'])
    source = json.loads(source_path.read_bytes())
    if digest(source_path) != panel['source_snapshot_sha256']:
        raise ValueError('Original source snapshot changed')
    recipe = source['recipe']
    template = recipe['template_text']
    if template.count('{content}') != 1 or template.replace('{content}', '').find('{') != -1:
        raise ValueError('Expected the fixed review-only template')
    expected_model = recipe['model']
    model = load_model_class(WRAPPER)(model_name=expected_model['model_name'], revision=expected_model['resolved_revision'],
                                     max_length=expected_model['max_length'], local_files_only=True, load_weights=False)
    identity = model.get_provenance()
    for key in ('model_name', 'resolved_revision', 'model_config_sha256', 'tokenizer_sha256', 'max_length', 'pooling', 'document_instruction', 'document_special_tokens'):
        if identity[key] != expected_model[key]:
            raise ValueError('Embedding recipe control differs: ' + key)
    documents, mappings = {}, {name: {} for name in ('unsplit', 'thinking', 'no-thinking')}
    for case in panel['cases']:
        text = case['text']
        if hashlib.sha256(text.encode()).hexdigest() != case['text_sha256']:
            raise ValueError('Original review text hash differs')
        for name in mappings:
            chunks = [{'start': 0, 'end': len(text), 'text': text}] if name == 'unsplit' else data['variants'][name]['rows'][case['id']].get('chunks')
            if not chunks or (name != 'unsplit' and data['variants'][name]['rows'][case['id']]['status'] != 'complete'):
                raise ValueError('Require complete paired segmentations for every source')
            position, rows = 0, []
            for index, chunk in enumerate(chunks):
                if chunk['start'] != position or chunk['text'] != text[chunk['start']:chunk['end']] or chunk['end'] <= position:
                    raise ValueError('Segmentation omitted, altered or repeated source text')
                position = chunk['end']
                rendered = template.replace('{content}', chunk['text'])
                key = hashlib.sha256(rendered.encode()).hexdigest()
                content_tokens = len(model.tokenize_content(chunk['text']))
                input_tokens = model.count_document_tokens(rendered)
                if input_tokens > model.max_length:
                    raise ValueError('Full unsplit/section document exceeds context; no truncation or fallback: ' + case['id'])
                document = {'id': key, 'text': rendered, 'content_text': chunk['text'],
                            'input_tokens': input_tokens, 'content_tokens': content_tokens}
                if key in documents and documents[key] != document:
                    raise ValueError('Embedding document identity collision')
                documents[key] = document
                rows.append({'document_id': key, 'section_index': index, 'start': chunk['start'], 'end': chunk['end'],
                             'text': chunk['text'], 'content_tokens': content_tokens})
            if position != len(text) or sum(row['content_tokens'] for row in rows) <= 0:
                raise ValueError('Incomplete source coverage or zero source weight')
            mappings[name][case['id']] = rows
    output.mkdir(parents=True)
    (output / 'implementation').mkdir()
    (output / 'vectors').mkdir()
    for name, path in (('qwen3_model.py', WRAPPER), ('embed_split_reviews.py', Path(__file__))):
        (output / 'implementation' / name).write_bytes(path.read_bytes())
    save(output / 'cohort.json', panel)
    plan = {'kind': 'matched_split_review_embeddings', 'status': 'prepared',
            'upstream': str(base), 'upstream_pins': pins, 'panel': panel, 'template_text': template,
            'model': identity, 'source_recipe': recipe, 'documents': sorted(documents.values(), key=lambda d: d['id']),
            'mappings': mappings, 'implementation_sha256': {name: digest(output / 'implementation' / name) for name in ('qwen3_model.py', 'embed_split_reviews.py')},
            'scope': 'All embeddings fresh under one current execution policy; identical rendered inputs share a cached vector, but source ownership and weights remain separate. No database writes.'}
    save(output / 'plan.json', plan)
    save(output / 'progress.json', {'status': 'prepared', 'unique_documents': len(documents), 'completed': 0})
    return plan


def run(output, limit_gib):
    import torch
    from tqdm import tqdm
    plan = json.loads((output / 'plan.json').read_bytes())
    for name, checksum in plan['implementation_sha256'].items():
        if digest(output / 'implementation' / name) != checksum:
            raise ValueError('Frozen embedding implementation changed')
    for path, checksum in plan['upstream_pins'].items():
        if digest(Path(path)) != checksum:
            raise ValueError('Frozen segmentation input changed')
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable; use Metal access for this experiment')
    torch.mps.set_per_process_memory_fraction(min(limit_gib * 1024 ** 3 / torch.mps.recommended_max_memory(), 1.0))
    identity = plan['model']
    model = load_model_class(output / 'implementation/qwen3_model.py')(
        model_name=identity['model_name'], revision=identity['resolved_revision'], max_length=identity['max_length'],
        local_files_only=True, mps_pad_multiple=128, memory_log_every=25)
    if model.model.device.type != 'mps' or model.get_provenance() != identity:
        raise ValueError('Embedding runtime/recipe differs from the prepared control')
    from huggingface_hub import snapshot_download
    cached = Path(snapshot_download(identity['model_name'], revision=identity['resolved_revision'], local_files_only=True))
    assets = {p.name: {'bytes': p.stat().st_size, 'sha256': digest(p)} for p in cached.iterdir() if p.is_file() and p.suffix in ('.json', '.safetensors')}
    runtime_path = output / 'runtime.json'
    runtime = {'model': model.get_provenance(), 'cached_checkpoint': str(cached), 'assets': assets,
               'device': str(model.model.device), 'dtype': str(next(model.model.parameters()).dtype),
               'driver_cap_bytes': int(limit_gib * 1024 ** 3), 'python': sys.version}
    if runtime_path.exists() and json.loads(runtime_path.read_bytes()) != runtime:
        raise ValueError('Resume checkpoint/runtime differs')
    save(runtime_path, runtime)
    plan['status'] = 'running'; save(output / 'plan.json', plan)
    documents = plan['documents']
    vectors = []
    try:
        with tqdm(documents, desc='Embedding matched review inputs', unit='doc', disable=None, dynamic_ncols=True) as bar:
            for index, doc in enumerate(bar):
                path = output / 'vectors' / (doc['id'] + '.npy')
                metadata_path = path.with_suffix('.json')
                if path.exists() or metadata_path.exists():
                    metadata = json.loads(metadata_path.read_bytes())
                    if metadata['input_id'] != doc['id'] or metadata['vector_sha256'] != digest(path):
                        raise ValueError('Cached vector identity differs')
                    vector = np.load(path, allow_pickle=False)
                else:
                    start = time.perf_counter()
                    vector = np.asarray(model.generate_embedding_for_document(doc['text']), dtype=np.float32)
                    if vector.ndim != 1 or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector), 1, atol=1e-4):
                        raise ValueError('Embedding is not a finite unit vector')
                    with path.with_suffix('.tmp').open('wb') as stream:
                        np.save(stream, vector, allow_pickle=False)
                    path.with_suffix('.tmp').replace(path)
                    save(metadata_path, {'input_id': doc['id'], 'vector_sha256': digest(path),
                                         'seconds': time.perf_counter() - start, 'memory': model.memory_stats()})
                if vector.dtype != np.float32 or vector.ndim != 1 or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector), 1, atol=1e-4):
                    raise ValueError('Invalid cached vector')
                vectors.append(vector)
                save(output / 'progress.json', {'status': 'running', 'completed': index + 1, 'unique_documents': len(documents)})
                if (index + 1) % 25 == 0 or index == 0:
                    print('Embedded/cached', index + 1, '/', len(documents), model.memory_stats(), flush=True)
        matrix = np.stack(vectors)
        np.savez(output / 'embeddings.npz', document_ids=np.asarray([d['id'] for d in documents]), embeddings=matrix)
        plan['status'] = 'complete'
        plan['embeddings'] = {'file': 'embeddings.npz', 'sha256': digest(output / 'embeddings.npz'), 'shape': list(matrix.shape)}
        save(output / 'progress.json', {'status': 'complete', 'completed': len(documents), 'unique_documents': len(documents)})
    except BaseException as exc:
        plan['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        plan['error'] = '{}: {}'.format(type(exc).__name__, exc)
        raise
    finally:
        save(output / 'plan.json', plan)
        model.clear_cache()
    return plan


if __name__ == '__main__':
    warnings.filterwarnings('ignore', message='urllib3 v2 only supports OpenSSL')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run'))
    parser.add_argument('--base', type=Path, default=ROOT / 'outputs/id-validation-v1')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit-gib', type=float, default=32)
    args = parser.parse_args()
    if not 20 <= args.limit_gib <= 40:
        parser.error('Use a 20–40 GiB embedding driver cap')
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    result = prepare(args.base.resolve(), args.output.resolve()) if args.action == 'prepare' else run(args.output.resolve(), args.limit_gib)
    print(json.dumps({'status': result['status'], 'unique_documents': len(result['documents']),
                      'occurrences': {name: sum(map(len, rows.values())) for name, rows in result['mappings'].items()}}, indent=2))
