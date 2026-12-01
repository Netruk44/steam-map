"""Real SQLite source-edit/rollback/alias contracts, with no inference imports."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shared.storage import database as storage
from shared.storage.paths import validate_destination,connect_readonly


class DirectStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.path=self.root/'arbitrary.db'
        storage.initialize(self.path)
        with sqlite3.connect(self.path) as db:
            db.execute('INSERT INTO gamelist(appid,name) VALUES(1,"A game")')
            db.execute('INSERT INTO appdetails(appid,datajson) VALUES(1,?)',('{"type":"game"}',))
            db.execute('INSERT INTO appreviews(recommendationid,appid,review) VALUES(10,1,"Original review")')
        storage.reconcile(self.path)

    def tearDown(self):
        self.temp.cleanup()

    def test_direct_raw_view_no_source_clone_and_idempotent_initialize(self):
        storage.initialize(self.path)
        with closing(storage.connect(self.path)) as db:
            before=db.execute('SELECT identity FROM rp_dataset').fetchone()[0]
            review=dict(db.execute('SELECT * FROM reviews').fetchone())
            self.assertEqual(review['text'],'Original review')
            self.assertEqual(review['sha'],hashlib.sha256(b'Original review').hexdigest())
            self.assertEqual(db.execute("SELECT type FROM sqlite_master WHERE name='rp_reviews'").fetchone()[0],'view')
            self.assertEqual(json.loads(db.execute('SELECT details FROM games').fetchone()[0])['type'],'game')
        self.assertEqual(storage.reconcile(self.path)['added_reviews'],0)
        with closing(storage.connect(self.path)) as db:
            self.assertEqual(db.execute('SELECT identity FROM rp_dataset').fetchone()[0],before)

    def test_null_review_summary_is_preserved_separately_from_missing_summary(self):
        with sqlite3.connect(self.path) as raw:
            raw.execute('INSERT INTO appdetails_reviewsummary(appid,review_score_desc) VALUES(1,NULL)')
        with closing(storage.connect(self.path)) as db:
            self.assertIsNone(json.loads(db.execute('SELECT details FROM games').fetchone()[0])['_review_description'])
        with sqlite3.connect(self.path) as raw:raw.execute('DELETE FROM appdetails_reviewsummary')
        with closing(storage.connect(self.path)) as db:
            self.assertEqual(json.loads(db.execute('SELECT details FROM games').fetchone()[0])['_review_description'],'unknown')

    def populate(self):
        with closing(storage.connect(self.path)) as db:
            db.execute('INSERT INTO attempts VALUES(?,?,?,?)',('1-10','moe','first','{}'))
            db.execute('INSERT INTO segments VALUES(?,?,?,?,?)',('1-10','[]','accepted','first','{}'))
            db.execute('INSERT INTO packed_games VALUES(1,1,1)')
            db.execute('INSERT INTO pages VALUES(?,?,?,?,?,?,?,?,?)',('1:0',1,0,'Original review',10,12,0,'[]','doc'))
            db.execute('INSERT INTO profiles VALUES(?,?,?,?)',(1,1,b'blob','sha'))
            db.commit()

    def test_external_replace_archives_evidence_and_rejects_stale_versions(self):
        self.populate()
        with sqlite3.connect(self.path) as external:
            self.assertEqual(external.execute('PRAGMA recursive_triggers').fetchone()[0],0)
            external.execute('INSERT OR REPLACE INTO appreviews(recommendationid,appid,review) VALUES(10,1,"Edited review")')
        with closing(storage.connect(self.path)) as db:
            self.assertIsNone(db.execute('SELECT * FROM reviews').fetchone())
            self.assertEqual(db.execute('SELECT COUNT(*) FROM pages').fetchone()[0],0)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM profiles').fetchone()[0],0)
        self.assertEqual(storage.reconcile(self.path)['edited_reviews'],1)
        with closing(storage.connect(self.path)) as db:
            self.assertEqual(db.execute('SELECT text FROM reviews').fetchone()[0],'Edited review')
            evidence=json.loads(db.execute('SELECT data FROM review_history').fetchone()[0])
            self.assertEqual(evidence['review']['text'],'Original review')
            self.assertEqual(len(evidence['attempts']),1)
            self.assertEqual(evidence['segment']['outcome'],'accepted')
            self.assertEqual(db.execute('SELECT COUNT(*) FROM attempts').fetchone()[0],0)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM rp_raw_history').fetchone()[0],1)

    def test_raw_identity_edit_is_hidden_until_registered(self):
        self.populate()
        with sqlite3.connect(self.path) as raw:
            raw.execute('UPDATE appreviews SET recommendationid=11 WHERE appid=1')
        with closing(storage.connect(self.path,readonly=True)) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0],0)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM pages').fetchone()[0],0)
        storage.reconcile(self.path)
        with closing(storage.connect(self.path,readonly=True)) as db:
            self.assertEqual(db.execute('SELECT id FROM reviews').fetchone()[0],'1-11')
            self.assertEqual(db.execute('SELECT COUNT(*) FROM review_history').fetchone()[0],1)

    def test_raw_payload_only_edit_keeps_current_selection(self):
        self.populate()
        with sqlite3.connect(self.path) as raw:
            raw.execute('UPDATE appreviews SET datajson=?',('{"new_steam_metadata":true}',))
        with closing(storage.connect(self.path,readonly=True)) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0],1)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM segments').fetchone()[0],1)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM pages').fetchone()[0],1)

    def test_rollback_and_unchanged_replace_keep_completed_pages(self):
        self.populate()
        external=sqlite3.connect(self.path)
        external.execute('UPDATE appreviews SET review="Rolled back"')
        external.rollback()
        external.execute('INSERT OR REPLACE INTO appreviews(recommendationid,appid,review) VALUES(10,1,"Original review")')
        external.commit();external.close()
        storage.reconcile(self.path)
        with closing(storage.connect(self.path)) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM pages').fetchone()[0],1)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM rp_raw_history').fetchone()[0],0)

    def test_blank_then_return_and_explicit_delete(self):
        self.populate()
        with sqlite3.connect(self.path) as db:db.execute('UPDATE appreviews SET review=" "')
        self.assertEqual(storage.reconcile(self.path)['blanked_reviews'],1)
        with sqlite3.connect(self.path) as db:db.execute('UPDATE appreviews SET review="Backfilled"')
        self.assertEqual(storage.reconcile(self.path)['added_reviews'],1)
        with sqlite3.connect(self.path) as db:db.execute('DELETE FROM appreviews')
        self.assertEqual(storage.reconcile(self.path)['blanked_reviews'],1)
        with closing(storage.connect(self.path)) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0],0)

    def test_shared_recommendation_keeps_distinct_app_occurrences(self):
        self.populate()
        with sqlite3.connect(self.path) as raw:
            raw.execute('INSERT INTO gamelist(appid,name) VALUES(2,"Other edition")')
            raw.execute('INSERT INTO appreviews(recommendationid,appid,review) VALUES(10,2,"Original review")')
        storage.reconcile(self.path)
        with closing(storage.connect(self.path)) as db:
            self.assertEqual([r[0] for r in db.execute('SELECT id FROM reviews ORDER BY id')],['1-10','2-10'])
            self.assertEqual(db.execute('SELECT COUNT(*) FROM pages WHERE appid=1').fetchone()[0],1)
        with sqlite3.connect(self.path) as raw:
            raw.execute('UPDATE appreviews SET review="Edited other edition" WHERE appid=2 AND recommendationid=10')
        storage.reconcile(self.path)
        with closing(storage.connect(self.path)) as db:
            self.assertEqual(db.execute('SELECT text FROM reviews WHERE id="1-10"').fetchone()[0],'Original review')
            self.assertEqual(db.execute('SELECT text FROM reviews WHERE id="2-10"').fetchone()[0],'Edited other edition')
            self.assertEqual(db.execute('SELECT COUNT(*) FROM pages WHERE appid=1').fetchone()[0],1)

    def test_namespaced_sql_preserves_data_columns_and_rowcount(self):
        text="reviews INDEXED BY reviews_source_versions 'pages'"
        self.assertEqual(storage.translate("SELECT '"+text.replace("'","''")+"'"),"SELECT '"+text.replace("'","''")+"'")
        self.assertEqual(storage.translate('SELECT pages FROM packed_games'),'SELECT pages FROM rp_packed_games')
        with closing(storage.connect(self.path)) as db:
            db.execute('INSERT INTO vectors VALUES(?,?,?,?)',('doc',1,b'x','sha'))
            self.assertEqual(db.execute('DELETE FROM vectors WHERE document_sha=?',('doc',)).rowcount,1)
            self.assertEqual(db.execute('SELECT r.id FROM reviews r INDEXED BY reviews_source_versions').fetchone()[0],'1-10')

    def test_protected_aliases_and_upstream_rejected_before_creation(self):
        raw=self.root/'downloads';raw.mkdir()
        archive=raw/'games.sqlite'
        with closing(sqlite3.connect(archive)) as db:
            db.execute('CREATE TABLE appreviews(appid INTEGER, recommendationid INTEGER, review TEXT)')
        symbolic=self.root/'alias.db';symbolic.symlink_to(archive)
        hard=self.root/'hard.db';os.link(archive,hard)
        for path in [archive,raw/'new'/'target.db',symbolic,hard]:
            with self.assertRaises(ValueError):validate_destination(path,protected_roots=[raw])
        self.assertFalse((raw/'new').exists())
        with self.assertRaises(ValueError):validate_destination(hard,upstream=archive,protected_roots=[])
        before = archive.read_bytes()
        for path in [archive, symbolic, hard]:
            with self.assertRaisesRegex(ValueError, 'source database'):
                storage.initialize(path)
        self.assertEqual(archive.read_bytes(), before)
        with patch.dict(os.environ, {'STEAM_PROTECTED_SOURCE_DIRS': str(raw)}):
            with self.assertRaisesRegex(ValueError, 'protected raw archive'):
                validate_destination(raw / 'output.json')

    def test_missing_readonly_file_is_not_created(self):
        missing=self.root/'absent.db'
        with self.assertRaises(sqlite3.OperationalError):connect_readonly(missing)
        with self.assertRaises(sqlite3.OperationalError):storage.connect(missing,readonly=True)
        self.assertFalse(missing.exists())

    def test_processing_reader_recovers_from_wal_open_failure(self):
        path=self.root/'cold.db'
        storage.initialize(path)
        open_connection=storage._open

        class SidecarRequired(sqlite3.Connection):
            def execute(self, sql, parameters=()):
                if sql=='PRAGMA main.schema_version':
                    raise sqlite3.OperationalError('unable to open database file')
                return super().execute(sql, parameters)

        def open_with_missing_sidecars(path, *, mode, query_only, factory):
            if mode=='ro':factory=SidecarRequired
            return open_connection(path,mode=mode,query_only=query_only,factory=factory)

        before=path.read_bytes()
        with patch.object(storage,'_open',side_effect=open_with_missing_sidecars) as opening:
            with closing(storage.connect(path,readonly=True)) as db:
                self.assertIsInstance(db,storage.Connection)
                self.assertEqual(db.execute('SELECT count(*) FROM reviews').fetchone()[0],0)
                with self.assertRaisesRegex(sqlite3.OperationalError,'readonly'):
                    db.execute('INSERT INTO gamelist(appid,name) VALUES(1,"Disallowed")')
        self.assertEqual([call.kwargs['mode'] for call in opening.call_args_list],['ro','rw'])
        self.assertTrue(all(call.kwargs['query_only'] for call in opening.call_args_list))
        self.assertEqual(path.read_bytes(),before)

    def test_remembered_upstream_cannot_become_writable_target(self):
        with sqlite3.connect(self.path) as db:
            db.execute('INSERT INTO rp_meta VALUES(?,?)',('upstream_source',json.dumps(str(self.path.resolve()))))
        with self.assertRaises(ValueError):storage.connect(self.path)
        with closing(storage.connect(self.path,readonly=True)) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM reviews').fetchone()[0],1)

    def test_incomplete_migration_blocks_work_and_refresh_binding(self):
        from shared.storage.runtime import bind
        candidate=self.root/'incomplete.db';storage.initialize(candidate,for_migration=True)
        with self.assertRaises(ValueError):
            with bind(candidate,self.root/'must-not-exist',prepare=False):pass
        self.assertFalse((self.root/'must-not-exist').exists())

    def test_unrecognized_schema_and_sql_failure_leave_no_partial_schema(self):
        other=self.root/'legacy.db'
        with sqlite3.connect(other) as db:
            db.execute('CREATE TABLE review_embeddings(id INTEGER PRIMARY KEY,embedding BLOB)')
            db.execute('INSERT INTO review_embeddings VALUES(1,?)',(b'old vector',))
        storage.initialize(other)
        with sqlite3.connect(other) as db:self.assertEqual(db.execute('SELECT embedding FROM review_embeddings').fetchone()[0],b'old vector')
        bad=self.root/'bad.db'
        with sqlite3.connect(bad) as db:db.execute('CREATE TABLE rp_meta(unrelated TEXT)')
        with self.assertRaises(ValueError):storage.initialize(bad)


if __name__=='__main__':unittest.main()
