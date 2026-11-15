#!/usr/bin/env python3
"""Download tokenizer/config files at resolved immutable model revisions; no backbone weights."""
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
FILES = ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'vocab.txt', 'vocab.json', 'merges.txt')


def get(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'steam-review-segmentation/1.0'})
    with urllib.request.urlopen(request, timeout=60) as response: return response.read()


if __name__ == '__main__':
    recorded = json.loads((ROOT/'tokenizers.json').read_text()) if (ROOT/'tokenizers.json').exists() else {}
    records = {}
    for repository in ('google-bert/bert-base-cased', 'google-bert/bert-base-uncased', 'facebook/bart-base'):
        directory = ROOT/'checkpoints'/repository.split('/')[-1]
        old = recorded.get(directory.name)
        metadata = json.loads(get('https://huggingface.co/api/models/'+repository)) if old is None else None
        revision = old['revision'] if old else metadata['sha']
        directory.mkdir(exist_ok=True)
        record = {'repository': repository, 'revision': revision, 'files': {}}
        available = set(old['files']) if old else {item['rfilename'] for item in metadata['siblings']}
        for name in FILES:
            if name not in available: continue
            path = directory/name
            raw = get(f'https://huggingface.co/{repository}/resolve/{revision}/{name}')
            if old and hashlib.sha256(raw).hexdigest()!=old['files'][name]:
                raise ValueError('Tokenizer file differs from recorded identity')
            path.write_bytes(raw)
            record['files'][name] = hashlib.sha256(raw).hexdigest()
        records[directory.name] = record
        print('Fetched tokenizer/config:', repository, revision, flush=True)
    (ROOT/'tokenizers.json').write_text(json.dumps(records, indent=2)+'\n')
