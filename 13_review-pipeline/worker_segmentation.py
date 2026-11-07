"""Streaming production batches: persistent shared weights, one durable writer.

Only the coordinator touches SQLite. A worker has one bounded GPU call in
flight; its next retry call is dispatched only after returned attempts commit.
SIGINT stops dispatch, drains current calls, and leaves partial reviews resumable.
"""
from contextlib import contextmanager
import json
from pathlib import Path
import queue
import signal
import sys
import threading
import time
from tqdm import tqdm
from common import (Progress, digest, dumps, file_sha, invalidate_selection, StaleReview,
                    assert_current_review, assert_pending_review, review_transaction)


def is_metal_command_error(error):
    """A discarded GPU command is an execution failure, not a review verdict."""
    return isinstance(error, RuntimeError) and '[METAL] Command buffer execution failed:' in str(error)


def execution_record(workers, batch_size):
    directory = Path(__file__).parent
    return {'mode': 'shared-weight-batch', 'workers': workers, 'batch_size': batch_size,
        'prefill_step': 1024, 'async_forward': True, 'snapshot_eval': 'group',
        'ordering': 'Exact marked-prompt length within 128 pending sources',
        'retry_schedule': 'Same-worker, source-batch inline retries; per-job seeds',
        'implementation_sha256': file_sha(__file__),
        'batch_implementation_sha256': file_sha(directory/'batch_inference.py'),
        'prefix_implementation_sha256': file_sha(directory/'fast_inference.py')}


def private_engine(base):
    # Mutable methods must bind to the private adapter, never another worker.
    import copy
    local = copy.copy(base)
    for name in ['generate', '_baseline_generate']:
        local.__dict__.pop(name, None)
    local.tokenizer = copy.deepcopy(base.tokenizer)
    local.lexical = dict(base.lexical)
    return local


def model_factory(base_generator, run, args, record):
    """Initialize and release all private MLX state in its owning thread."""
    from batch_inference import BatchGenerator
    from inference import Generator
    initialize = threading.Lock()
    base = base_generator.engine
    base.mx.eval(base.model.parameters())
    base.mx.synchronize()

    @contextmanager
    def create(index):
        mx = base.mx
        stream = mx.new_thread_local_stream(mx.gpu)
        with mx.stream(stream):
            with initialize:
                local = private_engine(base)
                if local.model is not base.model:
                    raise RuntimeError('Worker duplicated model weights')
                active = BatchGenerator(Generator(run, local), run, args.batch_size,
                    prefill_step=1024, async_forward=True, snapshot_eval='group')
                active.record.update(record, worker=index)
                mx.synchronize(stream)
            try:
                yield active
            finally:
                active.prompts.clear()
                local.generate = local._baseline_generate
                del active, local
                mx.synchronize(stream)
    return create


class BatchWorkers:
    """One mailbox per persistent worker, keeping retries beside their cache."""
    def __init__(self, count, factory):
        self.mailboxes = [queue.Queue(maxsize=1) for _ in range(count)]
        self.results = queue.Queue(maxsize=count*2)
        self.ready = queue.Queue()
        self.cleanup_errors = []
        self.threads = [threading.Thread(target=self._work, args=(i, factory),
                        name=f'segmentation-{i}') for i in range(count)]
        for thread in self.threads:
            thread.start()
        try:
            failures = [error for _, error in (self.ready.get() for _ in self.threads) if error is not None]
            if failures:
                raise failures[0]
        except BaseException:
            self.close()
            raise

    @staticmethod
    def call(active, jobs):
        """Isolate ordinary bad-input errors; stop on runtime/allocator errors."""
        try:
            rows = active.generate_jobs(jobs)
            if len(rows) != len(jobs):
                raise RuntimeError('Incomplete batch result membership')
            return list(zip(jobs, rows)), None
        except (RuntimeError, MemoryError, KeyboardInterrupt, SystemExit) as error:
            return [(job, error) for job in jobs], error
        except Exception:
            # A single invalid review must not discard its valid batch peers.
            outcomes = []
            for offset, job in enumerate(jobs):
                try:
                    rows = active.generate_jobs([job])
                    if len(rows) != 1:
                        raise RuntimeError('Incomplete single-review batch result')
                    outcomes.append((job, rows[0]))
                except BaseException as error:
                    outcomes.append((job, error))
                    if isinstance(error, (RuntimeError, MemoryError, KeyboardInterrupt, SystemExit)):
                        return outcomes + [(j, error) for j in jobs[offset+1:]], error
            return outcomes, None

    def _work(self, index, factory):
        reported = False
        try:
            with factory(index) as active:
                self.ready.put((index, None))
                reported = True
                while True:
                    jobs = self.mailboxes[index].get()
                    if jobs is None:
                        break
                    outcomes, fatal = self.call(active, jobs)
                    self.results.put((index, outcomes, fatal))
        except BaseException as error:
            if not reported:
                self.ready.put((index, error))
            else:
                self.cleanup_errors.append(error)

    def submit(self, index, jobs):
        self.mailboxes[index].put_nowait(jobs)

    def close(self):
        for mailbox, thread in zip(self.mailboxes, self.threads):
            if thread.is_alive():
                mailbox.put(None)
        for thread in self.threads:
            thread.join()


def process_workers(db, run, generator, args, factory=None, stop_event=None):
    sys.path.insert(0, str(run/'assets/vendor'))
    from llm_constraints import candidates, ids_to_offsets, marked_source, reconstruct
    from moe_target_math import prediction, target_retry
    fit = json.loads((run/'assets/config/calibration.json').read_text())['fit']
    tokenizer = None
    if args.target_mode == 'length':
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(run/'assets/config/embedding-tokenizer', local_files_only=True)
    where = 's.review_id IS NULL' + (" OR s.outcome='failed'" if args.retry_errors else '')
    base = 'SELECT r.* FROM primary_reviews r LEFT JOIN segments s ON s.review_id=r.id WHERE ('+where+')'
    total = db.execute('SELECT COUNT(*) FROM primary_reviews').fetchone()[0]
    pending = db.execute('SELECT COUNT(*) FROM ('+base+')').fetchone()[0]
    record = execution_record(args.workers, args.batch_size)
    factory = factory or model_factory(generator, run, args, record)
    stopping = stop_event if stop_event is not None else threading.Event()
    progress = Progress(run, 'segmentation')
    state = [None]*args.workers
    inflight = set()
    exhausted = False
    fatal_error = None
    stop_notified = False
    ready_count = 0

    def sources():
        last = ''
        while True:
            window = db.execute(base+' AND r.id>? ORDER BY r.id LIMIT 128', (last,)).fetchall()
            if not window:
                return
            last = window[-1]['id']
            prepared = []
            for source in window:
                case = dict(source)
                try:
                    if digest(case['text']) != case['sha']:
                        raise ValueError('Frozen source text checksum mismatch')
                    positions = candidates(case['text'], 'punctuation-lines')
                    tokens = len(tokenizer.encode(case['text'], add_special_tokens=False)) if tokenizer else 0
                    target = prediction(fit, tokens, len(positions), args.target_mode)
                    if args.target_mode == 'global':
                        target['outside_training_length_range'] = None
                    length = 0
                    if generator is not None and positions:
                        user = generator.templates['ids'].replace('__MARKED_SOURCE__', marked_source(case['text'], positions))
                        length = len(generator.engine.prompt(generator.templates['system'], user, generator.demo, 'ids')[1])
                    prepared.append((length, case['id'], case, positions, target, None))
                except Exception as error:
                    prepared.append((0, case['id'], case, [], None, error))
            for _, _, case, positions, target, error in sorted(prepared, key=lambda row: row[:2]):
                yield {'case': case, 'positions': positions, 'target': target, 'error': error, 'values': {}}

    source_iter = iter(sources())

    def finished(case):
        nonlocal ready_count
        ready_count += 1
        bar.update()
        progress.update(bar, review_id=case['id'], workers=args.workers,
                        batch_size=args.batch_size, active_batches=len(inflight))

    def fail(item, error):
        case = item['case']
        if isinstance(error, StaleReview):
            item['failed'] = True
            finished(case)
            return
        try:
            with review_transaction(db, case):
                assert_pending_review(db, case)
                baseline = item['values'].get('greedy')
                if baseline is not None and digest(case['text']) == case['sha']:
                    data = {'fallback_error': f'{type(error).__name__}: {error}',
                            'selected_attempt': 'moe:greedy', 'still_flagged': True}
                    invalidate_selection(db, case['id'], baseline['offsets'])
                    db.execute('INSERT OR REPLACE INTO segments VALUES (?,?,?,?,?)',
                        (case['id'], dumps(baseline['offsets']), 'unresolved', 'moe:greedy', dumps(data)))
                else:
                    db.execute('INSERT OR REPLACE INTO segments VALUES (?,?,?,?,?)',
                        (case['id'], '[]', 'failed', None, dumps({'error': f'{type(error).__name__}: {error}'})))
        except StaleReview:
            item['failed'] = True
            finished(case)
            return
        item['failed'] = True
        tqdm.write(f"FAILED {case['id']}: {type(error).__name__}: {error}")
        finished(case)

    def save_attempt(item, job, result):
        # Independently check the worker result before it becomes durable evidence.
        offsets = result['offsets']
        if 'raw_response' in result and ids_to_offsets(result['raw_response'], item['positions']) != offsets:
            raise ValueError('Invalid candidate IDs returned by worker')
        legal = {p['offset'] for p in item['positions']}
        if offsets != sorted(set(offsets)) or any(type(o) is not int or o not in legal for o in offsets):
            raise ValueError('Invalid worker source boundaries')
        if ''.join(c['text'] for c in reconstruct(item['case']['text'], offsets)).encode() != item['case']['text'].encode():
            raise ValueError('Worker changed source bytes')
        with review_transaction(db, item['case']):
            db.execute('INSERT INTO attempts VALUES (?,?,?,?)',
                (item['case']['id'], 'moe', job['name'], dumps(result)))
        item['values'][job['name']] = result

    def job(item, name):
        return {'case': item['case'], 'name': name,
                'temperature': 0. if name == 'greedy' else .7,
                'seed': 0 if name == 'greedy' else int(name.split('-')[1]),
                'trace': args.save_traces}

    def select(item):
        decision = target_retry(item['values'], item['target'], [f'retry-{i}' for i in range(args.retries)],
            budget=args.retries, relative_tolerance=args.relative_tolerance,
            absolute_tolerance=args.absolute_tolerance, require_within_band=True)
        selected = 'moe:'+decision['selected_condition']
        decision['selected_attempt'] = selected
        case = item['case']
        try:
            with review_transaction(db, case):
                assert_pending_review(db, case)
                invalidate_selection(db, case['id'], decision['offsets'])
                db.execute('DELETE FROM resolved WHERE review_id=?', (case['id'],))
                db.execute('INSERT OR REPLACE INTO segments VALUES (?,?,?,?,?)',
                    (case['id'], dumps(decision['offsets']), 'unresolved' if decision['still_flagged'] else 'accepted', selected, dumps(decision)))
        except StaleReview:
            item['failed'] = True
        finished(case)

    def advance(index):
        current = state[index]
        items = [item for item in current['items'] if not item.get('failed')]
        if current['phase'] == 'greedy':
            missing = [job(item, 'greedy') for item in items if 'greedy' not in item['values']]
            if missing:
                if not stopping.is_set():
                    pool.submit(index, missing)
                    inflight.add(index)
                return
            current['phase'] = 'retry'
        retry_jobs = []
        for item in items:
            expected = item['target']['expected_cuts']
            if abs(len(item['values']['greedy']['offsets'])-expected) > max(args.absolute_tolerance, args.relative_tolerance*expected):
                retry_jobs.extend(job(item, f'retry-{seed}') for seed in range(args.retries)
                                  if f'retry-{seed}' not in item['values'])
        current['pending'] = retry_jobs
        if current['pending']:
            if not stopping.is_set():
                jobs = current['pending'][:args.batch_size]
                pool.submit(index, jobs)
                inflight.add(index)
            return
        for item in items:
            select(item)
        state[index] = None

    def fill(index):
        nonlocal exhausted
        items = []
        while len(items) < args.batch_size and not stopping.is_set():
            try:
                item = next(source_iter)
            except StopIteration:
                exhausted = True
                break
            case = item['case']
            try:
                assert_current_review(db, case)
                item['values'] = {row['name']: json.loads(row['data']) for row in db.execute(
                    'SELECT name,data FROM attempts WHERE review_id=? AND pass="moe"', (case['id'],))}
                if item['error'] is not None:
                    fail(item, item['error'])
                    continue
                if not item['positions'] and 'greedy' not in item['values']:
                    save_attempt(item, job(item, 'greedy'), {'offsets': [], 'seconds': 0., 'status': 'complete',
                        'derivation': 'No candidate boundaries; the whole review is the only allowed partition'})
            except StaleReview as error:
                fail(item, error)
                continue
            items.append(item)
        if items:
            state[index] = {'items': items, 'phase': 'greedy', 'pending': []}
            advance(index)

    def interrupt(signum, frame):
        stopping.set()

    old_handler = None
    with tqdm(total=total, initial=total-pending, desc=f'Segment {args.workers}w × {args.batch_size}', smoothing=0) as bar:
        pool = BatchWorkers(args.workers, factory)
        try:
            if threading.current_thread() is threading.main_thread():
                old_handler = signal.signal(signal.SIGINT, interrupt)
            while True:
                if stopping.is_set() and not stop_notified:
                    tqdm.write('Stopping dispatch; saving attempts returned by active GPU batches before exiting.')
                    stop_notified = True
                if not stopping.is_set():
                    for index in range(args.workers):
                        if state[index] is None and not exhausted:
                            fill(index)
                if not inflight:
                    if stopping.is_set() or exhausted:
                        break
                    continue
                try:
                    index, outcomes, fatal = pool.results.get(timeout=.2)
                except queue.Empty:
                    continue
                inflight.remove(index)
                items = {item['case']['id']: item for item in state[index]['items']}
                device_errors = []
                for request, result in outcomes:
                    item = items[request['case']['id']]
                    if isinstance(result, BaseException):
                        if is_metal_command_error(result):
                            # Leave the selection absent. In particular, a saved
                            # greedy result must not become a final unresolved
                            # selection just because its retry lost the GPU.
                            device_errors.append({'review_id': request['case']['id'],
                                'source_sha256': request['case']['sha'], 'attempt': request['name'],
                                'temperature': request['temperature'], 'seed': request['seed'],
                                'error': f'{type(result).__name__}: {result}'})
                        elif not isinstance(result, (KeyboardInterrupt, SystemExit)) and not item.get('failed'):
                            fail(item, result)
                        continue
                    if item.get('failed'):
                        continue
                    try:
                        save_attempt(item, request, result)
                    except Exception as error:
                        db.rollback()
                        fail(item, error)
                if device_errors:
                    with (run/'segmentation-device-errors.jsonl').open('a') as evidence:
                        evidence.write(dumps({'recorded_unix': time.time(), 'worker': index,
                            'workers': args.workers, 'batch_size': args.batch_size,
                            'action': 'Stop process; keep affected reviews pending for fresh-process resume',
                            'attempts': device_errors})+'\n')
                if fatal is not None:
                    stopping.set()
                    if fatal_error is None:
                        fatal_error = fatal
                advance(index)
            if fatal_error is not None:
                raise fatal_error
            if stopping.is_set():
                raise KeyboardInterrupt()
        finally:
            pool.close()
            progress.last = 0
            progress.update(bar, workers=args.workers, batch_size=args.batch_size, active_batches=0)
            if old_handler is not None:
                signal.signal(signal.SIGINT, old_handler)
        if pool.cleanup_errors:
            raise pool.cleanup_errors[0]
    return {'completed_this_invocation': ready_count}
