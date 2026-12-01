"""Supported raw helpers preserve source roles and trigger version history."""
from contextlib import closing
from pathlib import Path
import sqlite3
import os
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared.storage import database
from tools.merge_db import merge_table
from tools.extract_table import extract_tables,main as extract_main


class DataToolTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.path=self.root/'working.db';database.initialize(self.path)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute('INSERT INTO gamelist(appid,name) VALUES(1,"Game")')
            db.execute('INSERT INTO appreviews(recommendationid,appid,review) VALUES(10,1,"Original")');db.commit()
        database.reconcile(self.path)
        self.source=self.root/'incoming.db'
        with closing(sqlite3.connect(self.source)) as db:
            db.execute('CREATE TABLE appreviews(datajson TEXT,recommendationid INTEGER NOT NULL,appid INTEGER NOT NULL,review TEXT,PRIMARY KEY(appid,recommendationid))')
            db.execute('INSERT INTO appreviews VALUES(NULL,10,1,"Edited")');db.commit()

    def tearDown(self):self.temp.cleanup()

    def test_ignore_replace_and_raw_extraction_keep_source_unchanged(self):
        before=self.source.read_bytes()
        self.assertEqual(merge_table(self.path,self.source,'appreviews'),0)
        with closing(database.connect(self.path)) as db:
            self.assertEqual(db.execute('SELECT text FROM reviews').fetchone()[0],'Original')
            db.execute('INSERT INTO segments VALUES(?,?,?,?,?)',('1-10','[]','accepted','first','{}'));db.commit()
        self.assertEqual(merge_table(self.path,self.source,'appreviews',replace=True),1)
        database.reconcile(self.path)
        with closing(database.connect(self.path,readonly=True)) as db:
            self.assertEqual(db.execute('SELECT text FROM reviews').fetchone()[0],'Edited')
            self.assertEqual(db.execute('SELECT COUNT(*) FROM review_history').fetchone()[0],1)
        self.assertEqual(self.source.read_bytes(),before)
        output=self.root/'raw-only.db';extract_tables(output,self.path,['appreviews'])
        with closing(sqlite3.connect(output)) as db:
            self.assertEqual(db.execute('SELECT review FROM appreviews').fetchone()[0],'Edited')
            self.assertFalse(db.execute("SELECT 1 FROM sqlite_master WHERE name GLOB 'rp_*'").fetchone())

    def test_overwrite_rejects_source_alias_before_unlink(self):
        alias=self.root/'alias.db';os.link(self.source,alias)
        before=self.source.read_bytes()
        self.assertEqual(extract_main([str(self.source),str(alias),'appreviews','--overwrite']),2)
        self.assertTrue(alias.exists());self.assertEqual(self.source.read_bytes(),before)
        with self.assertRaises(ValueError):merge_table(self.path,self.source,'RP_META')
        with self.assertRaises(ValueError):extract_tables(self.root/'rejected.db',self.path,['RP_META'])
        self.assertFalse((self.root/'rejected.db').exists())

    def test_source_database_is_protected_as_an_unrelated_destination(self):
        before = self.source.read_bytes()
        with self.assertRaisesRegex(ValueError, 'source database'):
            merge_table(self.source, self.path, 'appreviews', replace=True)
        self.assertEqual(extract_main([str(self.path), str(self.source), 'appreviews', '--overwrite']), 2)
        self.assertEqual(self.source.read_bytes(), before)


if __name__=='__main__':unittest.main()
