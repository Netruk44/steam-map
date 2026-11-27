"""One restartable inference process; the parent alone owns dataset writes.

Process exit releases Metal/MPSGraph allocations that empty_cache may retain.
No device model or live GPU tensor is ever sent across the process boundary.
"""
import multiprocessing
import os
from pathlib import Path
import time
import traceback

from common import digest, dumps


def is_mps_oom(error):
    return isinstance(error, RuntimeError) and 'MPS backend out of memory' in str(error)


def embedding_worker(connection, config):
    try:
        from embed import load_encoder
        model, encoder = load_encoder(Path(config['run']), config['device'], config['memory_gib'])
        connection.send({'kind': 'ready', 'runtime': model.get_provenance(),
            'multiple': encoder.multiple, 'memory': model.memory_stats(), 'pid': os.getpid()})
        while True:
            request = connection.recv()
            if request is None:
                return
            texts, counts = request
            result = encoder(texts, counts)
            connection.send({'kind': 'result', 'vectors': result,
                'memory': model.memory_stats(), 'batch': encoder.last_batch})
    except BaseException as error:
        try:
            connection.send({'kind': 'error', 'type': type(error).__name__, 'message': str(error),
                'oom': is_mps_oom(error), 'traceback': traceback.format_exc()})
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


class IsolatedPageEncoder:
    """Sequential IPC, proactive recycling and one fresh-process MPS OOM retry."""
    def __init__(self, run, device, memory_gib, recycle_gib=32., max_batches=2000,
                 timeout_seconds=600., event_path=None, worker_target=embedding_worker):
        import math
        if (not math.isfinite(recycle_gib) or not 0 < recycle_gib < memory_gib
                or max_batches < 0 or not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
            raise ValueError('Use 0 < worker recycle < memory cap, nonnegative batch limit and positive timeout')
        self.config = {'run': str(Path(run).resolve()), 'device': device, 'memory_gib': memory_gib}
        self.recycle_gib, self.max_batches, self.timeout = recycle_gib, max_batches, timeout_seconds
        self.event_path, self.target = Path(event_path) if event_path else None, worker_target
        self.connection = self.process = None
        self.runtime = self.multiple = None
        self.last_memory, self.last_batch = {}, None
        self.forwards = self.generation = 0
        self.pending_recycle = None
        try:
            self._start()
        except BaseException:
            self.close()
            raise

    def event(self, kind, **values):
        if self.event_path is not None:
            # Lifecycle/error events only, never one disk write per forward.
            with self.event_path.open('a') as output:
                output.write(dumps({'event': kind, 'unix': time.time(),
                    'generation': self.generation, **values}) + '\n')

    def _receive(self):
        try:
            if not self.connection.poll(self.timeout):
                raise RuntimeError(f'Embedding worker timed out after {self.timeout:g} seconds')
            return self.connection.recv()
        except (EOFError, BrokenPipeError, OSError) as error:
            raise RuntimeError('Embedding worker exited without a complete response; committed vectors are retained') from error

    def _start(self):
        context = multiprocessing.get_context('spawn')
        parent, child = context.Pipe()
        self.connection = parent
        self.process = context.Process(target=self.target, args=(child, self.config), daemon=True,
                                       name='page-embedding')
        self.process.start()
        child.close()
        ready = self._receive()
        if ready.get('kind') != 'ready':
            raise RuntimeError('Embedding worker initialization failed: ' + ready.get('message', str(ready)))
        if self.runtime is not None and (ready['runtime'] != self.runtime or ready['multiple'] != self.multiple):
            raise ValueError('Embedding worker runtime changed after recycling')
        if ready['memory'].get('driver_allocated_bytes', 0) >= self.recycle_gib*2**30:
            raise ValueError('Worker recycle threshold is below freshly loaded driver memory')
        self.runtime, self.multiple = ready['runtime'], ready['multiple']
        self.forwards = 0
        self.generation += 1
        self.pending_recycle = None
        self.last_memory = {**ready['memory'], 'worker_pid': ready['pid'],
                            'worker_generation': self.generation, 'worker_forwards': 0}
        self.event('worker_started', **self.last_memory)

    def _restart(self, reason):
        self.event('worker_recycle', reason=reason, **self.last_memory)
        self.close()
        self._start()  # The previous process has exited before weights reload.

    def __call__(self, texts, input_tokens):
        try:
            if self.pending_recycle:
                self._restart(self.pending_recycle)
            for attempt in range(2):
                self.connection.send((texts, input_tokens))
                response = self._receive()
                if response.get('kind') == 'error':
                    self.event('worker_error', **{k: v for k, v in response.items() if k != 'kind'}, input_tokens=input_tokens,
                               document_sha256=[digest(text) for text in texts])
                    if response.get('oom') and attempt == 0:
                        self._restart('mps_oom_retry')
                        continue
                    raise RuntimeError(response.get('type', 'WorkerError') + ': ' + response.get('message', 'Unknown inference failure'))
                if response.get('kind') != 'result':
                    raise RuntimeError('Unexpected embedding worker response')
                self.forwards += 1
                self.last_batch = response['batch']
                self.last_memory = {**response['memory'], 'worker_pid': self.process.pid,
                    'worker_generation': self.generation, 'worker_forwards': self.forwards}
                if self.last_memory.get('driver_allocated_bytes', 0) >= self.recycle_gib*2**30:
                    self.pending_recycle = 'driver_memory'
                elif self.max_batches and self.forwards >= self.max_batches:
                    self.pending_recycle = 'batch_limit'
                return response['vectors']
            raise AssertionError('Unreachable worker retry state')
        except BaseException:
            self.close()
            raise

    def close(self):
        process, connection = self.process, self.connection
        self.process = self.connection = None
        if process is not None:
            if connection is not None and process.is_alive():
                try:
                    connection.send(None)
                except (OSError, EOFError):
                    pass
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
            if process.is_alive():
                raise RuntimeError('Could not stop embedding worker; refusing to load another model')
            process.close()
        if connection is not None:
            connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
