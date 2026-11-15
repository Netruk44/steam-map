"""Standard-library-only fixture validation and benchmark accounting."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def verify():
    manifest = json.loads((ROOT / 'manifest.json').read_bytes())
    for name, expected in manifest['files'].items():
        if sha((ROOT / name).read_bytes()) != expected:
            raise ValueError('Package file changed: ' + name)
    for row in load_rows('reviews'):
        if sha(row['text'].encode()) != row['text_sha256']:
            raise ValueError('Source text changed: ' + row['id'])
    return manifest


def load_rows(name):
    return [json.loads(line) for line in (ROOT / 'data' / (name + '.jsonl')).read_text().splitlines()]


def environment():
    packages = {}
    for name in ['torch', 'transformers', 'tokenizers', 'mlx', 'mlx-lm', 'bitsandbytes', 'accelerate', 'numpy', 'huggingface-hub',
                 'causal-conv1d', 'flash-linear-attention', 'fla-core', 'triton']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {'python': sys.version, 'system': platform.platform(), 'machine': platform.machine(),
            'processor': platform.processor(), 'packages': packages,
            'installed_packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions() if d.metadata['Name']}}


def band(n):
    for upper in [32, 128, 512, 2048, 8192]:
        if n <= upper:
            return str(upper)
    return 'over8192'


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    return values[round((len(values) - 1) * p)]


def aggregate(rows, elapsed):
    success = [r for r in rows if r['status'] == 'complete']
    count = sum(r.get('items', 1) for r in success)
    seconds = sum(r['seconds'] for r in rows)
    return {'attempted_items': sum(r.get('items', 1) for r in rows), 'successful_items': count,
            'failed_items': sum(r.get('items', 1) for r in rows if r['status'] != 'complete'),
            'loop_wall_seconds': elapsed, 'summed_item_or_batch_seconds': seconds,
            'successful_items_per_second_wall': count / elapsed if elapsed else None,
            'mean_success_seconds_per_item': sum(r['seconds'] for r in success) / count if count else None,
            'median_seconds_per_item': statistics.median([r['seconds'] / r.get('items', 1) for r in success]) if success else None,
            'p95_seconds_per_item': percentile([r['seconds'] / r.get('items', 1) for r in success], .95),
            'input_tokens_per_second_wall': sum(r.get('input_tokens', 0) for r in success) / elapsed if elapsed else None,
            'generated_tokens_per_second_wall': sum(r.get('generated_tokens', 0) for r in success) / elapsed if elapsed else None}


def journal(path, row):
    with path.open('a') as out:
        out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        out.flush()


def timed_attempt(fn, metadata):
    start = time.perf_counter()
    try:
        return {**metadata, **fn(), 'status': 'complete', 'seconds': time.perf_counter() - start}
    except Exception as exc:
        return {**metadata, 'status': 'failed', 'seconds': time.perf_counter() - start,
                'error': f'{type(exc).__name__}: {exc}'}
