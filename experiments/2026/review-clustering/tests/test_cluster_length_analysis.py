import contextlib
import io
import json
from pathlib import Path
import pickle
import sqlite3
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cluster
import cluster_length_analysis as audit
import run


class LengthStatisticsTests(unittest.TestCase):
    def test_association_measures_scalar_variance_not_label_numbers(self):
        values = [1,1,1,5,5,5]
        labels = np.asarray([0,0,0,1,1,1])
        result = audit.association(values, labels)
        self.assertEqual(result['eta2'], 1)
        self.assertEqual(result['adjusted_eta2'], 1)
        self.assertEqual(audit.association(values, 20-labels), result)
        balanced = audit.association([1,5,1,5,1,5], np.asarray([0,0,1,1,2,2]))
        self.assertEqual(balanced['eta2'], 0)
        self.assertLess(balanced['adjusted_eta2'], 0)
        self.assertIsNone(audit.association([2]*6, labels)['eta2'])
        self.assertIsNone(audit.association([np.nan]*6, labels)['eta2'])

    def test_heldout_length_classifier_separates_ranges_and_handles_no_signal(self):
        labels = np.asarray([0]*6+[1]*6+[2]*6+[3]*6)
        lengths = np.asarray([10,11,12,13,14,15, 100,101,102,103,104,105,
                              1000,1001,1002,1003,1004,1005, 10000,10001,10002,10003,10004,10005.])
        result = audit.length_classifier(lengths, labels, 42)
        self.assertEqual(result['balanced_accuracy'], 1)
        self.assertEqual(result['chance'], .25)
        self.assertEqual(audit.length_classifier(lengths,labels,42), result)
        self.assertEqual(audit.length_classifier(np.ones(24),labels,42)['balanced_accuracy'], .25)
        self.assertFalse(audit.length_classifier(np.arange(4.), np.asarray([0,0,1,1]),42)['available'])

    def test_opposite_phrase_count_and_positive_only_length_association(self):
        labels = np.asarray([0,0,0,1,1,1])
        lengths = np.asarray([8,9,10,100,110,120.])
        votes = np.asarray([1,1,0,1,1,0.])
        metrics = audit.partition_metrics(labels,lengths,votes,np.ones(6,dtype=bool),
            np.asarray(['positive','negative','','positive','','']),42)
        self.assertEqual(metrics['opposing_literal_pairs']['total_pairs'], 2)
        self.assertEqual(metrics['opposing_literal_pairs']['same_cluster_pairs'], 1)
        self.assertGreater(metrics['recommended_only_log_chars']['adjusted_eta2'], .95)
        self.assertLess(metrics['recommendation']['adjusted_eta2'], 0)
        self.assertEqual(audit.phrase_kind('Great game!!!'), 'positive')
        self.assertEqual(audit.phrase_kind('bad game.'), 'negative')
        self.assertIsNone(audit.phrase_kind('Not a bad game'))
        self.assertIsNone(audit.phrase_kind('good game but crashes all the time'))


class LengthAuditExportTests(unittest.TestCase):
    def test_end_to_end_frozen_audit_is_read_only_and_escapes_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            db = root/'input.db'
            with contextlib.closing(sqlite3.connect(db)) as conn:
                conn.executescript('CREATE TABLE review_embeddings (recommendationid INTEGER PRIMARY KEY, embedding BLOB, appid INTEGER); CREATE TABLE appreviews (recommendationid INTEGER PRIMARY KEY, appid INTEGER, review TEXT, datajson TEXT);')
                for index, angle in enumerate([0,.02,.04,.5,.52,.54,1,1.02,1.04,1.5,1.52,1.54]):
                    rid = 100+index
                    text = ['good game','bad game','Long review </script><script>unsafe</script> ' * 8][index%3]
                    conn.execute('INSERT INTO review_embeddings VALUES (?,?,?)',(rid,pickle.dumps([[np.cos(angle),np.sin(angle)]]),10))
                    conn.execute('INSERT INTO appreviews VALUES (?,?,?,?)',(rid,10,text,json.dumps({'voted_up':index%3!=1,'language':'english'})))
                conn.execute('INSERT INTO review_embeddings VALUES (200,?,20)',(pickle.dumps([[1.,0]]),))
                conn.execute('INSERT INTO appreviews VALUES (200,20,?,?)',('missing metadata', '{}'))
                conn.commit()
            before = db.read_bytes()
            extraction, clusters, output = root/'extracted', root/'clusters', root/'audit'
            panel = root/'panel.json'
            run.write_json(panel,{'appids':[10]})
            with contextlib.redirect_stdout(io.StringIO()):
                run.extract(run.parse_args(['--db',str(db),'--output',str(extraction),'--appid','10','--appid','20']))
                cluster.build_clusters(cluster.parse_args(['--input',str(extraction),'--output',str(clusters),
                    '--backend','spherical-kmeans','--clusters','2','4','--proposal-only','--min-reviews','5','--min-cluster-size','2']))
                args = audit.parse_args(['--input',str(clusters),'--output',str(output),'--panel',str(panel)])
                audit.build_analysis(args)
            manifest = json.loads((output/'manifest.json').read_text())
            data = json.loads((output/'metrics.json').read_text())
            self.assertEqual(manifest['status'],'complete')
            self.assertEqual(data['review_count'],13)
            self.assertEqual(data['summary']['4']['all_proposals']['game_count'],1)
            self.assertEqual(db.read_bytes(),before)
            self.assertIn('&lt;/script&gt;', (output/'index.html').read_text())
            self.assertNotIn('<script>unsafe', (output/'index.html').read_text())
            for filename,digest in manifest['files'].items():
                self.assertEqual(run.sha256_file(output/filename),digest)
            with self.assertRaises(FileExistsError):
                audit.build_analysis(args)
            cut = next(iter(json.loads((clusters/'manifest.json').read_text())['games'][0]['cuts'].values()))
            with (clusters/cut['file']).open('ab') as file:
                file.write(b'changed')
            args.output = root/'corrupt-audit'
            with self.assertRaisesRegex(ValueError,'checksum mismatch'):
                audit.build_analysis(args)
            self.assertEqual(json.loads((args.output/'manifest.json').read_text())['status'],'failed')


if __name__ == '__main__':
    unittest.main()
