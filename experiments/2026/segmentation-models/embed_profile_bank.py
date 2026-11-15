#!/usr/bin/env python3
"""Matched profile-bank embeddings and fixed passage-query embeddings, resumable by input."""
import argparse
import hashlib
import json
from pathlib import Path

from embed_split_reviews import ROOT, WRAPPER, digest, load_model_class, run, save


def collect(base, output, include_thinking=False):
    experiment = json.loads((base / 'plan.json').read_bytes())
    for name, checksum in experiment['files'].items():
        if digest(base / name) != checksum: raise ValueError('Frozen source/analysis plan changed')
    for name, checksum in experiment['frozen_files'].items():
        if digest(base / 'frozen-inputs' / name) != checksum: raise ValueError('Frozen segmentation implementation changed')
    panel = json.loads((base / 'all-cheap.json').read_bytes())
    primary = json.loads((base / 'primary.json').read_bytes())
    source_path = Path(panel['source_snapshot']); source = json.loads(source_path.read_bytes())
    if digest(source_path) != experiment['source_sha256']: raise ValueError('Original source snapshot changed')
    source_recipe = source['recipe']; expected = source_recipe['model']; template = source_recipe['template_text']
    if template.count('{content}') != 1: raise ValueError('Expected a single source-content field')
    if not output.exists():
        (output / 'implementation').mkdir(parents=True); (output / 'vectors').mkdir()
        for name, path in [('qwen3_model.py', WRAPPER), ('embed_split_reviews.py', ROOT / 'embed_split_reviews.py'), ('embed_profile_bank.py', Path(__file__))]:
            (output / 'implementation' / name).write_bytes(path.read_bytes())
    else:
        old = json.loads((output / 'plan.json').read_bytes())
        for name, checksum in old['implementation_sha256'].items():
            if digest(output / 'implementation' / name) != checksum: raise ValueError('Embedding implementation changed')
        if digest(Path(__file__)) != old['implementation_sha256']['embed_profile_bank.py']:
            raise ValueError('Embedding collector changed between passes')
    model = load_model_class(output / 'implementation/qwen3_model.py')(
        model_name=expected['model_name'], revision=expected['resolved_revision'], max_length=8192,
        local_files_only=True, load_weights=False)
    identity = model.get_provenance()
    for key in ('model_name', 'resolved_revision', 'model_config_sha256', 'tokenizer_sha256', 'pooling', 'document_instruction', 'document_special_tokens'):
        if identity[key] != expected[key]: raise ValueError('Embedding identity changed: ' + key)
    pins = {str(base / name): checksum for name, checksum in experiment['files'].items()}
    pins.update({str(base / 'frozen-inputs' / name): checksum for name, checksum in experiment['frozen_files'].items()})
    pins[str(source_path)] = experiment['source_sha256']
    records = {}; successful = {}
    for condition in (['cheap', 'thinking'] if include_thinking else ['cheap']):
        path = base / condition / 'results.json'; record = json.loads(path.read_bytes())
        if record['status'] not in ('complete', 'complete_with_failures'): raise ValueError('Segmentation still incomplete: ' + condition)
        expected_panel = base / ('all-cheap.json' if condition == 'cheap' else 'thinking-subset.json')
        if record['panel_sha256'] != digest(expected_panel): raise ValueError('Segmentation membership changed')
        records[condition] = record; pins[str(path)] = digest(path)
        successful[condition] = {row['id']: row['results']['ids'] for row in record['cases'] if row['results']['ids']['status'] == 'complete'}
    missing_primary = [c['id'] for c in primary['cases'] if c['id'] not in successful['cheap']]
    if missing_primary: raise ValueError('Primary source failed segmentation; no silent membership reduction: ' + str(missing_primary))
    documents = {}; mappings = {'unsplit': {}, 'cheap': {}, 'thinking': {}}
    def document(text, content, kind):
        key = hashlib.sha256(text.encode()).hexdigest()
        row = {'id': key, 'text': text, 'content_text': content, 'content_tokens': len(model.tokenize_content(content)),
               'input_tokens': model.count_document_tokens(text), 'input_kind': kind}
        if row['input_tokens'] > 8192: raise ValueError('Full source/query exceeds context; refusing truncation')
        if key in documents and documents[key] != row: raise ValueError('Input identity collision')
        documents[key] = row
        return key, row['content_tokens']
    for case in panel['cases']:
        cid = case['id']; text = case['text']
        for condition in mappings:
            if condition == 'unsplit': chunks = [{'start': 0, 'end': len(text), 'text': text}]
            elif cid in successful.get(condition, {}): chunks = successful[condition][cid]['chunks']
            else: continue
            end = 0; rows = []
            for i, chunk in enumerate(chunks):
                if chunk['start'] != end or chunk['text'] != text[chunk['start']:chunk['end']]: raise ValueError('Source coverage differs')
                end = chunk['end']; key, tokens = document(template.replace('{content}', chunk['text']), chunk['text'], 'review_document')
                rows.append({'document_id': key, 'section_index': i, 'start': chunk['start'], 'end': end, 'text': chunk['text'], 'content_tokens': tokens})
            if end != len(text) or not rows or sum(r['content_tokens'] for r in rows) <= 0: raise ValueError('Incomplete or zero-weight source')
            mappings[condition][cid] = rows
    queries = json.loads((base / 'queries.json').read_bytes()); query_rows = []
    for q in queries['queries']:
        rendered = 'Instruct: ' + queries['instruction'] + '\nQuery:' + q['text']
        identifier, _ = document(rendered, q['text'], 'retrieval_query')
        query_rows.append({**q, 'document_id': identifier, 'rendered_input': rendered})
    impl = {name: digest(output / 'implementation' / name) for name in ('qwen3_model.py', 'embed_split_reviews.py', 'embed_profile_bank.py')}
    result = {'kind': 'expanded_profile_embeddings', 'status': 'prepared', 'model': identity, 'template_text': template,
              'source_recipe': source_recipe, 'panel': panel, 'primary_case_ids': [c['id'] for c in primary['cases']],
              'mappings': mappings, 'documents': sorted(documents.values(), key=lambda r: r['id']),
              'queries': {'instruction': queries['instruction'], 'rows': query_rows}, 'upstream_pins': pins,
              'implementation_sha256': impl, 'include_thinking': include_thinking,
              'thinking_failed_ids': [row['id'] for row in records.get('thinking', {}).get('cases', []) if row['results']['ids']['status'] != 'complete'],
              'scope': 'Common 8192-token embedding recipe for primary, diagnostics and thinking subset; exact source ownership retained; queries use a separately recorded fixed instruction.'}
    if (output / 'plan.json').exists():
        old = json.loads((output / 'plan.json').read_bytes())
        for key in ('model', 'template_text', 'panel', 'primary_case_ids', 'implementation_sha256'):
            if result[key] != old[key]: raise ValueError('Matched embedding recipe or membership changed: ' + key)
    save(output / 'plan.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--base', type=Path, required=True); p.add_argument('--include-thinking', action='store_true')
    args = p.parse_args(); base = args.base.resolve(); output = base / 'embeddings'
    plan = collect(base, output, args.include_thinking)
    print('Prepared', len(plan['documents']), 'unique inputs', flush=True)
    print(run(output, 32)['status'])
