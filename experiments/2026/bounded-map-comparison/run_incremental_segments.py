#!/usr/bin/env python3
"""Resume the frozen segmenter with incremental checkpoint I/O; inference code is unchanged."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys

from incremental_checkpoints import JournalCheckpoint, atomic_json, recover

ROOT = Path(__file__).resolve().parent


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def check_stopped(base):
    result = subprocess.run(['/bin/ps', '-axo', 'pid,command'], capture_output=True, text=True, check=True)
    for line in result.stdout.splitlines()[1:]:
        fields = line.strip().split(None, 1)
        if len(fields) != 2 or int(fields[0]) == os.getpid():
            continue
        try:
            arguments = shlex.split(fields[1])
            target = Path(arguments[arguments.index('--base') + 1])
        except (ValueError, IndexError):
            continue
        if not target.is_absolute():
            target = ROOT / target
        if target.resolve() != base.resolve():
            continue
        scripts = {Path(arg).name for arg in arguments}
        if 'run_bounded_segments.py' in scripts or 'run_incremental_segments.py' in scripts:
            raise RuntimeError('Another segmenter is still running; stop it gracefully before resuming: ' + line.strip())


def run(base):
    import fcntl
    check_stopped(base)
    output = base / 'segmentation'; results = output / 'results.json'
    lock = (output / 'incremental-writer.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    record = json.loads(results.read_bytes()); panel = json.loads((base / 'panel.json').read_bytes())
    ordered = [case['id'] for case in panel['cases']]
    if record['selected_case_ids'] != ordered:
        raise ValueError('Source membership changed')
    if record['status'] == 'complete':
        print('Segmentation already complete; no inference needed.', flush=True)
        return record
    if [row['id'] for row in record['cases']] != ordered[:len(record['cases'])]:
        raise ValueError('Completed source ordering differs')
    directory = output / 'checkpoint-writer'; directory.mkdir(exist_ok=True)
    sources = {'run_incremental_segments.py': Path(__file__), 'incremental_checkpoints.py': ROOT / 'incremental_checkpoints.py'}
    identities = {name: digest(path) for name, path in sources.items()}
    prior = record.get('checkpoint_io')
    if prior and prior['implementation_sha256'] != identities:
        raise ValueError('Incremental writer changed since its last run')
    for name, path in sources.items():
        target = directory / name
        if target.exists() and digest(target) != identities[name]:
            raise ValueError('Saved checkpoint-writer implementation changed')
        if not target.exists():
            shutil.copyfile(path, target)
    history = directory / 'original-results.json'
    if not history.exists():
        shutil.copyfile(results, history)
    protocol = {'format': 'append-journal-v1', 'implementation_sha256': identities,
                'original_snapshot': str(history), 'original_snapshot_sha256': digest(history),
                'frozen_inference_runner_sha256': digest(base / 'frozen-inputs/run_bounded_segments.py'),
                'scope': 'Only checkpoint storage changes. Frozen engine, prompt, candidate grammar, model, seed and review results are unchanged.'}
    recovered = recover(record, output / 'results.journal.jsonl', ordered)
    record['status'] = 'running'; record.pop('error', None); record['checkpoint_io'] = protocol
    atomic_json(results, record)
    print('Resuming', len(record['cases']), 'completed reviews;', recovered, 'journal rows recovered.', flush=True)
    frozen = base / 'frozen-inputs'; sys.path.insert(0, str(frozen))
    spec = importlib.util.spec_from_file_location('frozen_bounded_segmenter', frozen / 'run_bounded_segments.py')
    driver = importlib.util.module_from_spec(spec); spec.loader.exec_module(driver)
    writer = JournalCheckpoint(results, record, driver.save, protocol)
    driver.save = writer.save
    try:
        result = driver.run(base)
    finally:
        writer.close(); fcntl.flock(lock.fileno(), fcntl.LOCK_UN); lock.close()
    print('Incremental checkpoint writes:', writer.appended, 'rows;', writer.snapshots, 'full snapshots.', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    args = parser.parse_args()
    run(args.base.absolute())
