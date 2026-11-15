import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from incremental_checkpoints import JournalCheckpoint, atomic_json, canonical, recover


def row(i):
    return {'id': str(i), 'text_sha256': 'source-' + str(i),
            'results': {'ids': {'status': 'complete', 'chunks': [{'text': '猫\n' + str(i)}]}}}


def entry(i, value):
    return canonical({'sequence': i, 'row': value, 'sha256': hashlib.sha256(canonical(value)).hexdigest()}) + b'\n'


class IncrementalCheckpointTests(unittest.TestCase):
    def test_appends_without_rewriting_growing_snapshot_and_finishes_legacy_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'results.json'; record = {'status': 'running', 'cases': [row(1)]}
            atomic_json(path, record); initial = path.read_bytes()
            writer = JournalCheckpoint(path, record, atomic_json, {'format': 'test'}, snapshot_every=3, snapshot_seconds=1000)
            for i in [2, 3]:
                record['cases'].append(row(i)); writer.save(path, record)
            self.assertEqual(path.read_bytes(), initial)
            self.assertEqual(len(writer.journal_path.read_bytes().splitlines()), 2)
            # A source result still gets its own immediate atomic checkpoint.
            source = Path(tmp) / 'source.json'; writer.save(source, record['cases'][-1]); self.assertEqual(json.loads(source.read_bytes()), row(3))
            record['cases'].append(row(4)); writer.save(path, record); self.assertEqual(writer.snapshots, 1)
            record['cases'].append(row(5)); record['status'] = 'complete'; writer.save(path, record); writer.close()
            saved = json.loads(path.read_bytes()); self.assertEqual(saved['cases'], [row(i) for i in range(1,6)]); self.assertEqual(saved['status'], 'complete')

    def test_recovers_only_uncheckpointed_reviews_after_process_interruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'results.json'; record = {'status': 'running', 'cases': [row(1)]}; atomic_json(path, record)
            writer = JournalCheckpoint(path, record, atomic_json, {}, snapshot_every=100, snapshot_seconds=1000)
            record['cases'].extend([row(2), row(3)]); writer.save(path, record); writer.close()
            old = json.loads(path.read_bytes()); self.assertEqual(recover(old, path.with_name('results.journal.jsonl'), ['1','2','3']), 2)
            self.assertEqual(old['cases'], record['cases'])
            atomic_json(path, old); self.assertEqual(recover(old, path.with_name('results.journal.jsonl'), ['1','2','3']), 0)

    def test_torn_last_line_is_archived_and_truncated_but_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'journal'; p.write_bytes(entry(2, row(2)) + b'{"partial":')
            record = {'cases':[row(1)]}; self.assertEqual(recover(record,p,['1','2']),1)
            self.assertEqual(p.read_bytes(), entry(2,row(2))); self.assertEqual(len(list(p.parent.glob('journal.incomplete-*'))),1)
            p.write_bytes(b'corrupt\n')
            with self.assertRaises(ValueError): recover({'cases':[row(1)]},p,['1','2'])

    def test_duplicate_committed_row_is_idempotent_but_conflicting_history_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'journal';p.write_bytes(entry(2,row(2))*2);r={'cases':[row(1)]};self.assertEqual(recover(r,p,['1','2']),1)
            bad=row(2);bad['text_sha256']='changed';p.write_bytes(entry(2,row(2))+entry(2,bad))
            with self.assertRaises(ValueError):recover({'cases':[row(1)]},p,['1','2'])

    def test_membership_gaps_checksums_and_discarded_progress_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'journal';p.write_bytes(entry(3,row(3)))
            with self.assertRaises(ValueError):recover({'cases':[row(1)]},p,['1','2','3'])
            p.write_bytes(entry(2,row(2)).replace(b'source-2',b'source-X'))
            with self.assertRaises(ValueError):recover({'cases':[row(1)]},p,['1','2'])
            writer=JournalCheckpoint(Path(tmp)/'results.json',{'cases':[row(1)]},atomic_json,{})
            with self.assertRaises(ValueError):writer.save(Path(tmp)/'results.json',{'status':'running','cases':[]})
            writer.close()

    def test_time_cadence_and_graceful_interrupt_force_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'results.json';r={'status':'running','cases':[]};clock=[0];writer=JournalCheckpoint(p,r,atomic_json,{},snapshot_every=100,snapshot_seconds=60,clock=lambda:clock[0])
            r['cases'].append(row(1));writer.save(p,r);self.assertFalse(p.exists())
            clock[0]=61;r['cases'].append(row(2));writer.save(p,r);self.assertTrue(p.exists())
            r['cases'].append(row(3));r['status']='interrupted';writer.save(p,r);writer.close();self.assertEqual(json.loads(p.read_bytes())['cases'],r['cases'])

    def test_interrupted_append_rolls_back_before_final_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'results.json';r={'status':'running','cases':[]};writer=JournalCheckpoint(p,r,atomic_json,{},snapshot_every=100,snapshot_seconds=1000)
            original=writer.stream
            class Interrupted:
                def tell(self):return original.tell()
                def write(self,data):original.write(bytes(data[:4]));raise KeyboardInterrupt()
                def truncate(self,n):return original.truncate(n)
                def seek(self,*a):return original.seek(*a)
            writer.stream=Interrupted();r['cases'].append(row(1))
            with self.assertRaises(KeyboardInterrupt):writer.save(p,r)
            self.assertEqual(writer.count,0);self.assertEqual(writer.journal_path.stat().st_size,0)
            writer.stream=original;r['status']='interrupted';writer.save(p,r);writer.close()
            self.assertEqual(json.loads(p.read_bytes())['cases'],[row(1)]);self.assertEqual(recover({'cases':[]},writer.journal_path,['1']),1)
