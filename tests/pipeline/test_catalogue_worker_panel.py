"""Catalogue sampling includes pending reviews and respects exact exclusions."""
import test_paths
import argparse
import json
import unittest
import test_pipeline as fixtures
from common import connect, save
from prepare_catalogue_worker_panel import prepare


class CatalogueWorkerPanelTests(unittest.TestCase):
    setUp = fixtures.PipelineTests.setUp
    tearDown = fixtures.PipelineTests.tearDown

    def test_all_eligible_pending_sources_selected_once_with_repeatable_order(self):
        with connect(self.run) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM segments').fetchone()[0], 0)
            sha=db.execute('SELECT sha FROM reviews WHERE id="2-20"').fetchone()[0]
            db.execute('INSERT INTO quarantine_batches VALUES ("test",0,"{}")')
            db.execute('INSERT INTO review_quarantine VALUES (?,?,"test","test")', ('2-20',sha));db.commit()
        excluded=self.root/'excluded.json';save(excluded,{'cases':[{'id':'1-10'}]})
        selected=[]
        for name in ['first','second']:
            output=self.root/name
            prepare(argparse.Namespace(run=self.run,output=output,exclude_panel=[excluded],reviews=10,seed=3))
            panel=json.loads((output/'panel.json').read_text())
            ids=[c['id'] for c in panel['cases']]
            self.assertEqual(len(set(ids)),10)
            self.assertNotIn('1-10',ids);self.assertNotIn('2-20',ids)
            self.assertFalse(panel['completed_reviews_only'])
            self.assertEqual(panel['prior_segmentation_outcomes'], {'pending':10})
            self.assertFalse(panel['model_weights_loaded'])
            selected.append(ids)
        self.assertEqual(selected[0],selected[1])
        with connect(self.run) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM segments').fetchone()[0],0)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0],0)


if __name__=='__main__':unittest.main()
