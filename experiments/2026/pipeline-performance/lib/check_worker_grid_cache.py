#!/usr/bin/env python3
"""Persistent-cache check for a worker/batch configuration from the grid."""
import argparse
import json
from pathlib import Path
import shutil
from benchmark_worker_grid import parse_mode, register_modes
from check_worker_cache import check
from common import file_sha, save


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True);p.add_argument('--panel', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True);p.add_argument('--mode', required=True)
    p.add_argument('--passes', type=int, default=3)
    a = p.parse_args()
    if a.passes < 2:p.error('At least two traversals required')
    workers, batch = parse_mode(a.mode)
    register_modes([a.mode]);check(a)
    record = json.loads((a.output/'manifest.json').read_text())
    record['workers'] = workers;record['batch_size'] = batch
    for name in ['check_worker_grid_cache.py', 'benchmark_worker_grid.py']:
        shutil.copyfile(Path(__file__).with_name(name), a.output/'implementation'/name)
        record['implementation_sha256'][name] = file_sha(a.output/'implementation'/name)
    save(a.output/'manifest.json', record)
