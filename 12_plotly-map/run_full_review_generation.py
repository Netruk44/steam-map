#!/usr/bin/env python3
"""Prepare, segment and embed the frozen full review population; no map analysis or monitoring."""
import argparse
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def run(base, reuse, incremental_checkpoints=False):
    repo = ROOT.parent
    llm = repo / '06_review-segmentation/.venv-llm/bin/python'
    embedding = repo / '02_embeddingdataset/.venv/bin/python'
    if (base / 'segmentation/results.journal.jsonl').exists():
        incremental_checkpoints = True
    state = {'status': 'running', 'started_at_utc': datetime.now(timezone.utc).isoformat(),
             'reuse_from': str(reuse), 'stages': {}}
    previous = base / 'generation.json'
    if previous.exists():
        history = base / 'generation-history'
        history.mkdir(exist_ok=True)
        raw = previous.read_bytes()
        archived = history / ('generation-' + str(time.time_ns()) + '.json')
        archived.write_bytes(raw)
        state['previous_run'] = {'path': str(archived), 'sha256': hashlib.sha256(raw).hexdigest()}
    state['incremental_checkpoints'] = incremental_checkpoints

    def stage(name, command, log_path=None):
        state['phase'] = name
        if base.exists():
            write_json(base / 'generation.json', state)
        print('Starting', name, flush=True)
        started = time.monotonic()
        if log_path is None:
            result = subprocess.run([str(x) for x in command], cwd=ROOT)
        else:
            with log_path.open('a') as log:
                result = subprocess.run([str(x) for x in command], cwd=ROOT,
                                        stdout=log, stderr=subprocess.STDOUT)
        state['stages'][name] = {'returncode': result.returncode,
                                 'wall_seconds': time.monotonic() - started}
        if base.exists():
            write_json(base / 'generation.json', state)
        if result.returncode:
            raise RuntimeError(name + ' failed; see generation/stage logs')
        print('Finished', name, flush=True)

    try:
        if not (base / 'plan.json').exists():
            stage('preparation', [llm, ROOT / 'prepare_bounded_map.py', '--output', base,
                                 '--reviews-per-game', '0', '--population-from', reuse / 'population.json',
                                 '--reuse-from', reuse])
        segmenter = ROOT / 'run_incremental_segments.py' if incremental_checkpoints else base / 'frozen-inputs/run_bounded_segments.py'
        stage('segmentation', [llm, '-u', segmenter, '--base', base], base / 'segmentation.log')
        stage('embedding', [embedding, '-u', ROOT / 'embed_bounded_map.py', '--base', base],
              base / 'embedding.log')
        state.update(status='complete', phase='complete',
                     completed_at_utc=datetime.now(timezone.utc).isoformat())
        write_json(base / 'generation.json', state)
        print('Full-review segmentation and embedding complete.', flush=True)
    except BaseException as exc:
        state.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=str(exc))
        if base.exists():
            write_json(base / 'generation.json', state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=ROOT / 'outputs/bounded-map-all')
    parser.add_argument('--reuse-from', type=Path, default=ROOT / 'outputs/bounded-map-v1')
    parser.add_argument('--incremental-checkpoints', action='store_true', help='Resume an existing checkpoint with incremental storage and unchanged frozen inference')
    parser.add_argument('--launch', action='store_true', help='Detach and return the PID without monitoring')
    args = parser.parse_args()
    base = args.base.absolute()
    reuse = args.reuse_from.absolute()
    if args.incremental_checkpoints and not (base / 'segmentation/results.json').exists():
        parser.error('--incremental-checkpoints requires an existing segmentation checkpoint')
    if args.launch:
        if base.exists():
            raise FileExistsError('Refusing to launch a duplicate over an existing output directory: ' + str(base))
        base.parent.mkdir(parents=True, exist_ok=True)
        log_path = base.with_suffix('.log')
        pid_path = base.with_suffix('.pid')
        if pid_path.exists():
            raise FileExistsError('Launch receipt already exists: ' + str(pid_path))
        with log_path.open('x') as log:
            child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).absolute()),
                                      '--base', str(base), '--reuse-from', str(reuse)],
                                     cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        pid_path.write_text(str(child.pid) + '\n')
        print(json.dumps({'started_pid': child.pid, 'log': str(log_path), 'output': str(base)}))
    else:
        run(base, reuse, args.incremental_checkpoints)


if __name__ == '__main__':
    main()
