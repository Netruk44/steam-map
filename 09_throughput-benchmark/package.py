#!/usr/bin/env python3
"""Seal fixture/code hashes and build the standalone transferable archive."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent
EXCLUDED = {'.venv-segment', '.venv-embed', 'outputs', 'dist', 'models', '__pycache__', '.pytest_cache'}


def build():
    paths = sorted(p for p in ROOT.rglob('*') if p.is_file() and not set(p.relative_to(ROOT).parts) & EXCLUDED
                   and p.name != 'manifest.json' and p.suffix != '.pyc')
    if not (ROOT / 'data/reference-page-vectors.npy').exists():
        raise ValueError('Export the fixture first with prepare_fixture.py')
    manifest = {'kind': 'review-throughput-package-v1', 'files': {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    (ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (ROOT / 'dist').mkdir(exist_ok=True)
    target = ROOT / 'dist/review-throughput-v1.tar.gz'
    with tarfile.open(target, 'w:gz') as out:
        for path in paths + [ROOT / 'manifest.json']:
            out.add(path, arcname=str(Path('review-throughput-v1') / path.relative_to(ROOT)), recursive=False)
    print(target)
    print('Bytes:', target.stat().st_size)
    print('SHA256:', hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == '__main__':
    build()
