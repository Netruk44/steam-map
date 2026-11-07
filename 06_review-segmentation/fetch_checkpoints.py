#!/usr/bin/env python3
"""Fetch named public checkpoints, retaining byte counts and SHA-256 identities."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent
ASSETS = {
    'segbot': ('patrialyx/edu-segmentation-models', 'model_segbot.torchsave', 87418518),
    'bert-edu': ('patrialyx/edu-segmentation-models', 'BERT_token_classification_final_cased.pth', 430977899),
    'bart-edu': ('patrialyx/edu-segmentation-models', 'model_segbot_bart.torchsave', 675962473),
    'span-aste': ('chiayewken/Span-ASTE', 'pretrained_14lap.tar', 408453120),
}


def fetch(name):
    repository, filename, size = ASSETS[name]
    url = f'https://github.com/{repository}/releases/download/v1.0.0/{filename}'
    path = ROOT/'checkpoints'/filename
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        request = urllib.request.Request(url, headers={'User-Agent': 'steam-review-segmentation/1.0'})
        temporary = path.with_suffix(path.suffix+'.part')
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open('wb') as stream:
            while chunk := response.read(4*1024*1024): stream.write(chunk)
        if temporary.stat().st_size != size:
            raise ValueError(f'{name}: byte count differs from published release metadata')
        temporary.rename(path)
    if path.stat().st_size != size: raise ValueError(f'{name}: unexpected existing checkpoint size')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(4*1024*1024): digest.update(chunk)
    previous_path = ROOT/'checkpoints.json'
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
    if name in previous and previous[name]['sha256'] != digest.hexdigest():
        raise ValueError(f'{name}: checkpoint differs from previously recorded SHA-256')
    print(f'{name}: verified {size:,} bytes', flush=True)
    return name, {'url': url, 'file': str(path.relative_to(ROOT)), 'bytes': size, 'sha256': digest.hexdigest(),
        'verification': 'Size matches public release metadata; SHA-256 recorded locally, not an upstream published checksum'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', choices=list(ASSETS), nargs='+')
    args = parser.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        records = dict(executor.map(fetch, args.models))
    destination = ROOT/'checkpoints.json'
    previous = json.loads(destination.read_text()) if destination.exists() else {}
    destination.write_text(json.dumps({**previous, **records}, indent=2)+'\n')
