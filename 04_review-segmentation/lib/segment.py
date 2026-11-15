#!/usr/bin/env python3
"""Temperature-zero segmentation with bounded gated target-rate retries."""
import argparse
from shared.storage.runtime import ACTIVE
import json
from pathlib import Path
import shlex
import sys
from tqdm import tqdm
from common import (connect, digest, dumps, invalidate_selection, meta, pin, put, stage, writer, Progress,
                    StaleReview, assert_current_review, assert_pending_review, review_transaction)


def process(db, run, generate, args, second_pass=False):
    sys.path.insert(0, str(run / 'assets/vendor'))
    from llm_constraints import candidates
    from moe_target_math import prediction, target_retry
    fit = json.loads((run / 'assets/config/calibration.json').read_text())['fit']
    tokenizer = None
    if args.target_mode == 'length':
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(run / 'assets/config/embedding-tokenizer', local_files_only=True)
    phase = '27b' if second_pass else 'moe'
    if second_pass:
        sql = "SELECT r.*,s.offsets AS prior_offsets,s.data AS prior_data,s.outcome AS prior_outcome FROM primary_reviews r JOIN segments s ON s.review_id=r.id LEFT JOIN resolved x ON x.review_id=r.id WHERE s.outcome IN ('unresolved','failed') AND x.review_id IS NULL ORDER BY r.id"
        total = db.execute("SELECT COUNT(*) FROM primary_segments WHERE outcome IN ('unresolved','failed') AND review_id NOT IN (SELECT review_id FROM resolved)").fetchone()[0]
        done = 0
    else:
        sql = "SELECT r.* FROM primary_reviews r LEFT JOIN segments s ON s.review_id=r.id WHERE s.review_id IS NULL" + (" OR s.outcome='failed'" if args.retry_errors else '') + ' ORDER BY r.id'
        total = db.execute('SELECT COUNT(*) FROM primary_reviews').fetchone()[0]
        pending = db.execute('SELECT COUNT(*) FROM primary_reviews r LEFT JOIN segments s ON s.review_id=r.id WHERE s.review_id IS NULL' + (" OR s.outcome='failed'" if args.retry_errors else '')).fetchone()[0]
        done = total - pending
    def pending_rows():
        last = ''
        base_sql = sql.rsplit(' ORDER BY r.id', 1)[0]
        while True:
            batch = db.execute('SELECT * FROM (' + base_sql + ') WHERE id>? ORDER BY id LIMIT 128', (last,)).fetchall()
            if not batch:
                break
            for row in batch:
                yield row
            last = batch[-1]['id']
    rows = pending_rows()
    progress = Progress(run, 'resolve' if second_pass else 'segmentation')
    with tqdm(total=total, initial=done, desc='27B second pass' if second_pass else 'Segment reviews', smoothing=0) as bar:
        for source in rows:
            case = dict(source)
            try:
                if digest(case['text']) != case['sha']:
                    raise ValueError('Frozen source text checksum mismatch')
                possible = len(candidates(case['text'], 'punctuation-lines'))
                tokens = len(tokenizer.encode(case['text'], add_special_tokens=False)) if tokenizer else 0
                target = prediction(fit, tokens, possible, args.target_mode)
                if args.target_mode == 'global':
                    target['outside_training_length_range'] = None  # Length is not a feature of this target.
                def call(name, temp, seed):
                    assert_current_review(db, case)
                    saved = db.execute('SELECT data FROM attempts WHERE review_id=? AND pass=? AND name=?', (case['id'], phase, name)).fetchone()
                    if saved:
                        return json.loads(saved[0])
                    result = ({'offsets': [], 'seconds': 0., 'status': 'complete',
                               'derivation': 'No candidate boundaries; the whole review is the only allowed partition'}
                              if possible == 0 else generate(case, temp, seed, args.save_traces))
                    with review_transaction(db, case):
                        db.execute('INSERT INTO attempts VALUES (?,?,?,?)', (case['id'], phase, name, dumps(result)))
                    return result
                if second_pass:
                    prior = json.loads(case['prior_data'])
                    baseline = {'offsets': json.loads(case['prior_offsets']), 'seconds': 0}
                    teacher = call('greedy', 0., 0)
                    values = {'greedy': baseline, '27b': teacher}
                    # Budget 1: compares prior with the actual 27B partition, never an invented count.
                    decision = target_retry(values, target, ['27b'], budget=1,
                        relative_tolerance=args.relative_tolerance, absolute_tolerance=args.absolute_tolerance, require_within_band=True)
                    # A failed first pass has no valid generated baseline; accept a valid in-band teacher only.
                    if case['prior_outcome'] == 'failed' and abs(len(teacher['offsets']) - target['expected_cuts']) <= decision['tolerance_cuts']:
                        decision.update(selected_condition='27b', offsets=teacher['offsets'], still_flagged=False, changed=True)
                    decision['previous'] = prior
                    selected = '27b:greedy' if decision['selected_condition'] == '27b' else prior.get('selected_attempt')
                else:
                    baseline = call('greedy', 0., 0)
                    values = {'greedy': baseline}
                    expected = target['expected_cuts']
                    if abs(len(baseline['offsets']) - expected) > max(args.absolute_tolerance, args.relative_tolerance * expected):
                        for seed in range(args.retries):
                            values[f'retry-{seed}'] = call(f'retry-{seed}', .7, seed)
                    decision = target_retry(values, target, [f'retry-{s}' for s in range(args.retries)], budget=args.retries,
                        relative_tolerance=args.relative_tolerance, absolute_tolerance=args.absolute_tolerance, require_within_band=True)
                    selected = 'moe:' + decision['selected_condition']
                outcome = 'unresolved' if decision['still_flagged'] else 'accepted'
                if second_pass and case['prior_outcome'] == 'failed' and selected != '27b:greedy':
                    outcome = 'failed'
                decision['selected_attempt'] = selected
                with review_transaction(db, case):
                    if second_pass:
                        current = db.execute('SELECT offsets,data FROM segments WHERE review_id=?', (case['id'],)).fetchone()
                        if current is None or current['offsets'] != case['prior_offsets'] or current['data'] != case['prior_data']:
                            raise StaleReview('Prior segmentation changed during resolution')
                    else:
                        assert_pending_review(db, case)
                    invalidate_selection(db, case['id'], decision['offsets'])
                    if not second_pass:
                        db.execute('DELETE FROM resolved WHERE review_id=?', (case['id'],))
                    db.execute('INSERT OR REPLACE INTO segments VALUES (?,?,?,?,?)', (case['id'], dumps(decision['offsets']), outcome, selected, dumps(decision)))
                    if second_pass:
                        db.execute('INSERT INTO resolved VALUES (?)', (case['id'],))
            except StaleReview:
                db.rollback()  # The current source/selection is processed on a rerun.
            except Exception as e:
                db.rollback()
                if not second_pass:
                    try:
                        with review_transaction(db, case):
                            assert_pending_review(db, case)
                            saved = db.execute('SELECT data FROM attempts WHERE review_id=? AND pass="moe" AND name="greedy"', (case['id'],)).fetchone()
                            if saved and digest(case['text']) == case['sha']:
                                baseline = json.loads(saved[0])
                                data = {'fallback_error': f'{type(e).__name__}: {e}', 'selected_attempt': 'moe:greedy', 'still_flagged': True}
                                invalidate_selection(db, case['id'], baseline['offsets'])
                                db.execute('INSERT OR REPLACE INTO segments VALUES (?,?,?,?,?)', (case['id'], dumps(baseline['offsets']), 'unresolved', 'moe:greedy', dumps(data)))
                            else:
                                db.execute('INSERT OR REPLACE INTO segments VALUES (?,?,?,?,?)', (case['id'], '[]', 'failed', None, dumps({'error': f'{type(e).__name__}: {e}'})))
                    except StaleReview:
                        pass
                tqdm.write(f"FAILED {case['id']}: {type(e).__name__}: {e}")
                if isinstance(e, (RuntimeError, MemoryError)) or second_pass:
                    raise
            bar.update()
            progress.update(bar, review_id=case['id'])


def run(args, second_pass=False):
    run = args.run.resolve()
    workers, batch_size = getattr(args, 'workers', 1), getattr(args, 'batch_size', 1)
    if workers not in range(1, 9) or batch_size not in [1, 2, 4, 8, 16]:
        raise ValueError('Use 1–8 workers and batch size 1/2/4/8/16')
    batched = workers != 1 or batch_size != 1
    if second_pass and batched:
        raise ValueError('Worker batching is supported for the MoE first pass; resolve.py remains serial')
    if getattr(args, 'db', None) is not None:
        from source_sync import synchronize
        synchronize(args.db, run)
    with writer(run, 'resolve' if second_pass else 'segmentation'), connect(run) as db:
        from inference import configuration, load_backend, Generator
        record, recipe = configuration(run, '27b' if second_pass else 'moe', args)
        if second_pass:
            original = meta(db, 'segmentation_config')
            for key in ['target_mode', 'relative_tolerance', 'absolute_tolerance']:
                if original is not None and original[key] != recipe[key]:
                    raise ValueError('Use the same target settings as the first pass: ' + key)
            recipe.update(retry_budget=0, retry_temperature=None, retry_seeds=[], selection='Prior plus greedy 27B, gated closest-target selection')
        pin(db, 'resolve_config' if second_pass else 'segmentation_config', recipe)
        pending = db.execute('SELECT 1 FROM primary_reviews r LEFT JOIN segments s ON s.review_id=r.id WHERE s.review_id IS NULL' + (" OR s.outcome='failed'" if args.retry_errors else '') + ' LIMIT 1').fetchone()
        if not second_pass and not pending:
            if db.execute('SELECT COUNT(*) FROM primary_segments WHERE outcome="failed"').fetchone()[0]:
                raise SystemExit('Failed reviews remain; use --retry-errors or resolve.py')
            with stage(db, run, 'segmentation'):
                print(f'No pending segmentation in the working catalogue: {run}')
                print('Unresolved reviews are retained for resolve.py')
                if getattr(args, 'db', None) is None and ACTIVE.get() is None:
                    source = meta(db, 'latest_source_path') or meta(db, 'snapshot', {}).get('source_path')
                    print('Source changes are not imported by --run alone. Use --db with segment.py, or refresh separately:')
                    if source:
                        print(f'Last imported source: {source}')
                        print('  ' + shlex.join([sys.executable, str(Path(__file__).with_name('sync.py')),
                                               '--run', str(run)]))
                    else:
                        print('  sync.py --run <catalogue-directory> --db <source-file-or-directory>')
            return
        if second_pass and not db.execute("SELECT 1 FROM primary_segments s LEFT JOIN resolved x ON x.review_id=s.review_id WHERE s.outcome IN ('unresolved','failed') AND x.review_id IS NULL LIMIT 1").fetchone():
            with stage(db, run, 'resolve'):
                print('No unprocessed second-pass reviews')
            if db.execute('SELECT COUNT(*) FROM primary_segments WHERE outcome="failed"').fetchone()[0]:
                raise SystemExit('Failed reviews remain; inspect them before packing')
            return
        with stage(db, run, 'resolve' if second_pass else 'segmentation'):
            generator = Generator(run, load_backend(run, record, args.memory_gib))
            execution = getattr(args, 'execution', 'baseline')
            execution_record = {'mode': 'baseline', 'implementation_sha256': recipe.get('sampler_sha256')}
            if batched:
                from worker_segmentation import execution_record as worker_execution_record
                execution_record = worker_execution_record(workers, batch_size)
            elif execution != 'baseline':
                from fast_inference import ExecutionGenerator
                generator = ExecutionGenerator(generator, execution)
                execution_record = generator.record
            # Execution optimizations are separate from the fixed semantic recipe.
            # Keep earlier attempts and explicitly identify the decoder for new ones.
            key = 'resolve_execution_history' if second_pass else 'segmentation_execution_history'
            history = meta(db, key, [])
            if not history or history[-1]['execution'] != execution_record:
                import time
                history.append({'started_unix': time.time(), 'execution': execution_record})
                put(db, key, history)
                db.commit()
            if batched:
                from worker_segmentation import process_workers
                print(f'Shared-weight segmentation: {workers} workers × batch {batch_size}; constrained decoding, same-worker retries', flush=True)
                process_workers(db, run, generator, args)
            else:
                process(db, run, generator, args, second_pass)
            counts = dict(db.execute('SELECT outcome,COUNT(*) FROM primary_segments GROUP BY outcome'))
            put(db, 'segmentation_counts', counts)
            print(dumps(counts))
    if counts.get('failed', 0):
        raise SystemExit('Some reviews failed; see status.py. Retry with --retry-errors or use the optional 27B pass.')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--db', type=Path, help='Import new/edited reviews from this source file/directory before segmentation; --run alone uses the existing catalogue')
    p.add_argument('--checkpoint-dir', type=Path)
    p.add_argument('--target-mode', choices=['global', 'length'], default='global')
    p.add_argument('--relative-tolerance', type=float, default=.75)
    p.add_argument('--absolute-tolerance', type=float, default=2.)
    p.add_argument('--retries', type=int, choices=[1, 2], default=2, help='MoE pass only; resolve.py uses one greedy 27B opinion')
    p.add_argument('--memory-gib', type=float, default=72)
    p.add_argument('--save-traces', action='store_true', help='Large: also persist prompt tokens and full decode traces')
    p.add_argument('--retry-errors', action='store_true')
    p.add_argument('--execution', choices=['baseline', 'prefix', 'prefix-retry'], default='baseline',
                   help='Serial decoder choice; worker/batch mode always uses the tested prefix/retry-cache batch decoder')
    p.add_argument('--workers', type=int, choices=range(1, 9), default=1,
                   help='MoE submitting threads sharing one model; counts can change on resume')
    p.add_argument('--batch-size', type=int, choices=[1, 2, 4, 8, 16], default=1,
                   help='Reviews per worker batch; using workers>1 or batch-size>1 selects optimized batches')
    return p


if __name__ == '__main__':
    p = parser()
    a = p.parse_args()
    if a.relative_tolerance < 0 or a.absolute_tolerance < 0 or a.memory_gib <= 0:
        p.error('Tolerances must be nonnegative and memory limit positive')
    run(a)
