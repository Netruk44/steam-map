#!/usr/bin/env python3
"""Maintainer-only fixture export; benchmark.py itself needs no repository or DB."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def export():
    import numpy as np
    bank = REPO / '12_plotly-map/outputs/bounded-map-all'
    frozen = bank / 'frozen-inputs'
    record = json.loads((bank / 'segmentation/results.json').read_bytes())
    panel = json.loads((bank / 'panel.json').read_bytes())
    tokens = json.loads((bank / 'token-preflight.json').read_bytes())['rows']
    results = {row['id']: row['results']['ids'] for row in record['cases']}
    cases = panel['cases']
    # Hash ordering gives a reproducible uniform sample without length selection.
    ordered = sorted(cases, key=lambda c: sha(('throughput-v1:' + c['id']).encode()))
    primary = ordered[:512]
    seen = {c['id'] for c in primary}
    long = sorted((c for c in cases if c['id'] not in seen),
                  key=lambda c: (-tokens[c['id']]['content_tokens'], c['id']))[:24]
    seen.update(c['id'] for c in long)
    unicode = sorted((c for c in cases if c['id'] not in seen),
                     key=lambda c: (-sum(ord(ch) > 127 for ch in c['text']), c['id']))[:8]
    selected = [(c, 'primary') for c in primary] + [(c, 'stress') for c in long + unicode]
    rows = []
    for c, role in selected:
        r = results[c['id']]
        rows.append({k: c[k] for k in ['id', 'appid', 'review_id', 'title', 'text', 'text_sha256']} |
                    {'role': role, 'source_tokens': tokens[c['id']]['content_tokens'],
                     'reference_boundary_offsets': r['boundary_offsets'],
                     'reference_prompt_sha256': sha(r['prompt_text'].encode()),
                     'reference_prompt_ids_sha256': sha(json.dumps(r['prompt_token_ids'], separators=(',', ':')).encode())})
    data = ROOT / 'data'
    data.mkdir(exist_ok=True)
    (data / 'reviews.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))

    pages_base = REPO / '07_review-paging/outputs/ordered-pages-v1/embeddings'
    ep = json.loads((pages_base / 'plan.json').read_bytes())
    ids = {r['document_id'] for entries in ep['mappings']['shuffle-0'].values() for r in entries}
    documents = sorted((d for d in ep['documents'] if d['id'] in ids),
                       key=lambda d: sha(('page-throughput-v1:' + d['id']).encode()))[:512]
    (data / 'pages.jsonl').write_text(''.join(json.dumps(d, ensure_ascii=False) + '\n' for d in documents))
    with np.load(pages_base / 'embeddings.npz', allow_pickle=False) as vectors:
        lookup = {str(k): v for k, v in zip(vectors['document_ids'], vectors['embeddings'])}
        np.save(data / 'reference-page-vectors.npy', np.stack([lookup[d['id']] for d in documents]).astype('float32'))

    for name in ['llm_segment_reviews.py', 'llm_constraints.py', 'llm_demonstrations.py', 'qwen3_model.py']:
        target = ROOT / 'vendor' / name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(frozen / name, target)
    for name in ['system', 'ids', 'copy']:
        target = ROOT / 'templates' / f'llm-section-{name}.txt'
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(frozen / 'templates' / target.name, target)
    (ROOT / 'examples').mkdir(exist_ok=True)
    shutil.copyfile(frozen / 'examples/llm-sections-v1.json', ROOT / 'examples/llm-sections-v1.json')
    checkpoint = record['checkpoint']
    for name in ['tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja']:
        target = data / 'segment-tokenizer' / name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(Path(checkpoint['directory']) / name, target)
    write_json(ROOT / 'models.json', {
        'segmentation-mlx': {k: checkpoint[k] for k in ['repository', 'revision', 'files']},
        'segmentation-cuda': {'repository': 'Qwen/Qwen3.8-27B',
                              'revision': '1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0',
                              'quantization': 'bitsandbytes NF4, double quantization, bf16 compute (default)'},
        'embedding': {'repository': ep['model']['model_name'], 'revision': ep['model']['resolved_revision']}})
    write_json(data / 'source.json', {
        'kind': 'review-throughput-fixture-v1', 'primary_reviews': 512, 'stress_reviews': 32,
        'embedding_pages': len(documents), 'source_bank_games': 63, 'source_bank_reviews': len(cases),
        'selection': 'SHA256 ordering of fixed IDs; primary reviews uniformly sampled from the existing 63-game bank, not the full catalog. Stress: 24 longest remaining reviews + 8 most non-ASCII remaining reviews. Never pool stress timings into primary.',
        'pages': 'Fixed already-embedded shuffle-0 snippet pages; identical inputs independently of benchmark segmentation outputs.',
        'source_hashes': {str(p.relative_to(REPO)): sha(p.read_bytes()) for p in [bank / 'panel.json', bank / 'segmentation/results.json', pages_base / 'plan.json']},
        'settings': record['configuration'], 'shots': 1, 'page_target_source_tokens': 512,
        'reference_embedding_dtype': 'float32', 'reference_embedding_pooling': 'Last real token, L2 normalized'})
    print('Exported', len(rows), 'reviews and', len(documents), 'pages.')


if __name__ == '__main__':
    export()
