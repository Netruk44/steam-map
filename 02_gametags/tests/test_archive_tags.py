"""Test source tag ingestion and refresh with mocked Steam responses."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, call, patch

from click.testing import CliRunner

STAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STAGE / 'lib'), str(STAGE.parent)]

import fetch_tags
from shared.storage import database
from shared.storage.refresh import refresh


class ArchiveTagTests(unittest.TestCase):
    def test_fetch_into_archive_then_refresh_partial_tag_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'steam-downloads'
            archive.mkdir()
            source = archive / 'catalogue.sqlite'
            working = root / 'working.db'
            shared_tag = {'tagid': 30, 'name': 'Shared'}
            database.initialize(working)
            with closing(sqlite3.connect(source)) as raw:
                raw.executescript('''
                    CREATE TABLE gamelist(appid INTEGER PRIMARY KEY, name TEXT);
                    INSERT INTO gamelist VALUES(1,'Tagged'),(2,'No tags'),(3,'Not fetched');
                    CREATE TABLE appreviews(recommendationid INTEGER PRIMARY KEY, appid INTEGER, review TEXT);
                    PRAGMA journal_mode=WAL;
                ''')
            with closing(database.connect(working)) as db:
                db.executemany('INSERT INTO gamelist(appid,name) VALUES(?,?)',
                               [(1,'Tagged'),(2,'No tags'),(3,'Not fetched')])
                db.execute('INSERT INTO tags(tagid,name) VALUES(20,"Existing")')
                db.execute('INSERT INTO tags(tagid,name,datajson) VALUES(30,"Shared",?)', (json.dumps(shared_tag),))
                db.executemany('INSERT INTO app_tags VALUES(?,20)', [(1,), (2,), (3,)])
                db.execute('INSERT INTO app_tags VALUES(1,30)')
                db.commit()

            client = Mock()
            client.anonymous_login.return_value = fetch_tags.EResult.OK

            def memberships(client, appid):
                if appid == 3:
                    raise RuntimeError('Simulated failed fetch')
                return [10, 30] if appid == 1 else []

            with patch.object(fetch_tags, 'fetch_tag_list', return_value=[{'tagid':10, 'name':'Puzzle'}, shared_tag]), \
                 patch.object(fetch_tags, 'SteamClient', return_value=client), \
                 patch.object(fetch_tags, 'fetch_tag_ids_for_app', side_effect=memberships):
                result = CliRunner().invoke(fetch_tags.main, ['--db', str(source)])
                self.assertEqual(result.exit_code, 0, result.exception)
                with self.assertRaisesRegex(ValueError, 'source database'):
                    database.initialize(source)
                with closing(sqlite3.connect(source)) as raw:
                    self.assertEqual(raw.execute('SELECT appid FROM lastupdate_apptags ORDER BY appid').fetchall(), [(1,), (2,)])
                    self.assertFalse(database.is_processing(raw))
                run = subprocess.run(
                    [sys.executable, str(STAGE.parent / 'tools/refresh_source.py'),
                     '--db', str(working), '--source-db', str(source)],
                    check=True, capture_output=True, text=True,
                )
                counts = json.loads(run.stdout)
                self.assertEqual(counts['metadata_rows'], 1)
                self.assertEqual(counts['metadata_rows_by_table'], {
                    'gamelist': 0, 'appdetails': 0, 'appdetails_reviewsummary': 0, 'tags': 1,
                })
                self.assertEqual(counts['apps_with_changed_tags'], 2)
                self.assertEqual(counts['added_tag_memberships'], 1)
                self.assertEqual(counts['removed_tag_memberships'], 2)
                with closing(database.connect(working, readonly=True)) as db:
                    self.assertEqual(
                        [tuple(row) for row in db.execute('SELECT * FROM app_tags ORDER BY appid,tagid')],
                        [(1, 10), (1, 30), (3, 20)],
                    )
                    self.assertEqual(db.execute('SELECT name FROM tags WHERE tagid=10').fetchone()[0], 'Puzzle')
                    self.assertEqual(database.value(db, 'source_sync_summary'), counts)
                    self.assertEqual(json.loads(db.execute('SELECT summary FROM source_imports').fetchone()[0]), counts)
                with closing(sqlite3.connect(source)) as raw, raw:
                    raw.execute('DELETE FROM app_tags WHERE appid=1 AND tagid=10')
                membership_only = refresh(working)
                self.assertEqual(membership_only['metadata_rows'], 0)
                self.assertEqual(membership_only['apps_with_changed_tags'], 1)
                self.assertEqual(membership_only['removed_tag_memberships'], 1)
                again = refresh(working)
                for field in ('metadata_rows', 'apps_with_changed_tags', 'added_tag_memberships', 'removed_tag_memberships'):
                    self.assertEqual(again[field], 0, field)

    def test_collection_rejects_working_database_before_contacting_steam(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(fetch_tags, 'fetch_tag_list') as fetch:
            working = Path(directory) / 'working.sqlite'
            database.initialize(working)
            before = working.read_bytes()
            result = CliRunner().invoke(fetch_tags.main, ['--db', str(working)])
            self.assertNotEqual(result.exit_code, 0, result.output)
            self.assertIn('Expected a source database, found working', result.output)
            self.assertEqual(working.read_bytes(), before)
            fetch.assert_not_called()


class SteamReconnectTests(unittest.TestCase):
    def test_timeout_retries_same_app_with_fresh_client(self):
        original, rejected, recovered = Mock(), Mock(), Mock()
        original.anonymous_login.return_value = fetch_tags.EResult.OK
        original.get_product_info.side_effect = fetch_tags.gevent.Timeout
        rejected.anonymous_login.return_value = fetch_tags.EResult.Fail
        recovered.anonymous_login.return_value = fetch_tags.EResult.OK
        recovered.get_product_info.return_value = {
            'apps': {appid: {'common': {'store_tags': {'0': '10'}}} for appid in (1, 2)}
        }

        with closing(sqlite3.connect(':memory:')) as conn, \
             patch.object(fetch_tags, 'SteamClient', side_effect=[original, rejected, recovered]), \
             patch.object(fetch_tags, 'time') as clock:
            fetch_tags.sqlite_helpers.create_tables(conn)
            fetch_tags.update_app_tags(conn, [1, 2])
            self.assertEqual(conn.execute('SELECT * FROM app_tags ORDER BY appid').fetchall(),
                             [(1, 10), (2, 10)])
            self.assertEqual(clock.sleep.call_args_list, [call(2), call(2), call(2)])

        original.get_product_info.assert_called_once_with(apps=[1])
        rejected.get_product_info.assert_not_called()
        self.assertEqual(recovered.get_product_info.call_args_list, [call(apps=[1]), call(apps=[2])])
        for client in (original, rejected, recovered):
            client.anonymous_login.assert_called_once_with()
            client.disconnect.assert_called_once_with()

    def test_persistent_timeouts_back_off_and_stop_after_five_apps(self):
        def timed_out_client():
            client = Mock()
            client.anonymous_login.return_value = fetch_tags.EResult.OK
            return client

        with closing(sqlite3.connect(':memory:')) as conn, \
             patch.object(fetch_tags, 'SteamClient', side_effect=timed_out_client) as new_client, \
             patch.object(fetch_tags, 'fetch_tag_ids_for_app', side_effect=fetch_tags.gevent.Timeout) as fetch, \
             patch.object(fetch_tags, 'time') as clock, self.assertLogs(level='WARNING'):
            fetch_tags.sqlite_helpers.create_tables(conn)
            fetch_tags.update_app_tags(conn, [1, 2, 3, 4, 5, 6])
            self.assertEqual(conn.execute('SELECT appid FROM lastupdate_apptags').fetchall(), [])

        self.assertEqual([attempt.args[1] for attempt in fetch.call_args_list],
                         [appid for appid in range(1, 6) for _ in range(3)])
        self.assertEqual(new_client.call_count, 15)
        self.assertEqual(clock.sleep.call_args_list, [call(300), call(1800)])


if __name__ == '__main__':
    unittest.main()
