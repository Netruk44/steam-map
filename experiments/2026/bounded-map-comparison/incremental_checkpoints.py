"""Append-only per-review checkpoints with periodic, backward-compatible JSON snapshots."""
import hashlib
import json
import os
from pathlib import Path
import time


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True, allow_nan=False).encode('utf-8')


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
    temporary.replace(path)


def recover(record, journal_path, ordered_case_ids):
    """Replay committed rows, tolerate only an incomplete last line, reject conflicting history."""
    journal_path = Path(journal_path)
    if not journal_path.exists():
        return 0
    count = 0
    valid_end = 0
    previous_sequence = None
    with journal_path.open('rb') as stream:
        while line := stream.readline():
            if not line.endswith(b'\n'):
                tail = journal_path.with_name(journal_path.name + '.incomplete-' + str(time.time_ns()))
                tail.write_bytes(line)
                break
            entry = json.loads(line)
            row = entry['row']; sequence = entry['sequence']
            if type(sequence) is not int or sequence < 1 or sequence > len(ordered_case_ids):
                raise ValueError('Invalid journal sequence')
            if previous_sequence is not None and sequence not in (previous_sequence, previous_sequence + 1):
                raise ValueError('Journal sequence gap')
            if row['id'] != ordered_case_ids[sequence - 1]:
                raise ValueError('Journal source membership or order changed')
            if hashlib.sha256(canonical(row)).hexdigest() != entry['sha256']:
                raise ValueError('Journal checksum differs')
            if sequence <= len(record['cases']):
                if canonical(record['cases'][sequence - 1]) != canonical(row):
                    raise ValueError('Journal conflicts with snapshot')
            elif sequence == len(record['cases']) + 1:
                record['cases'].append(row); count += 1
            else:
                raise ValueError('Journal cannot bridge a missing review')
            previous_sequence = sequence
            valid_end = stream.tell()
    if journal_path.stat().st_size != valid_end:
        with journal_path.open('r+b') as stream:
            stream.truncate(valid_end)
    return count


class JournalCheckpoint:
    """Keep the legacy save(path, value) contract; only aggregate results are intercepted."""
    def __init__(self, results_path, initial_record, ordinary_save, protocol,
                 snapshot_every=100, snapshot_seconds=60, clock=time.monotonic):
        if snapshot_every < 1 or snapshot_seconds <= 0:
            raise ValueError('Positive snapshot cadence required')
        self.results_path = Path(results_path).absolute()
        self.journal_path = self.results_path.with_name('results.journal.jsonl')
        self.ordinary_save = ordinary_save
        self.protocol = protocol
        self.clock = clock
        self.snapshot_every = snapshot_every
        self.snapshot_seconds = snapshot_seconds
        self.count = self.snapshot_count = len(initial_record['cases'])
        self.last_snapshot = clock()
        self.snapshots = self.appended = 0
        self.stream = self.journal_path.open('ab', buffering=0)

    def save(self, path, value):
        if Path(path).absolute() != self.results_path:
            return self.ordinary_save(path, value)
        count = len(value['cases'])
        if count < self.count:
            raise ValueError('Checkpoint would discard completed reviews')
        for index in range(self.count, count):
            row = value['cases'][index]
            entry = {'sequence': index + 1, 'sha256': hashlib.sha256(canonical(row)).hexdigest(), 'row': row}
            payload = canonical(entry) + b'\n'
            remaining = memoryview(payload)
            offset = self.stream.tell()
            before_count, before_appended = self.count, self.appended
            try:
                while remaining:
                    written = self.stream.write(remaining)
                    if not written:
                        raise OSError('Journal append did not complete')
                    remaining = remaining[written:]
                self.count = index + 1; self.appended = before_appended + 1
            except BaseException:
                self.stream.truncate(offset)
                self.stream.seek(0, os.SEEK_END)
                self.count, self.appended = before_count, before_appended
                raise
        # This metadata is outside review results and never enters model prompts or vectors.
        value['checkpoint_io'] = {**self.protocol, 'journaled_case_count': self.count,
                                  'snapshot_every_reviews': self.snapshot_every,
                                  'snapshot_max_seconds': self.snapshot_seconds}
        final = value['status'] != 'running'
        due = count - self.snapshot_count >= self.snapshot_every or self.clock() - self.last_snapshot >= self.snapshot_seconds
        if final or due:
            self.stream.flush()
            atomic_json(self.results_path, value)
            self.snapshot_count = count; self.last_snapshot = self.clock(); self.snapshots += 1

    def close(self):
        self.stream.close()
