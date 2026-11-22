"""Test the source archive exception with mocked Steam responses."""
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from click.testing import CliRunner

STAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(STAGE / 'lib'), str(STAGE.parent)]

import fetch_tags
from shared.storage import database, paths
from shared.storage.refresh import refresh


class ArchiveTagTests(unittest.TestCase):
    def test_fetch_into_archive_then_refresh_partial_tag_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / '__source'
            archive.mkdir()
            source = archive / 'source.db'
            working = root / 'working.db'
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
                db.executemany('INSERT INTO app_tags VALUES(?,20)', [(1,), (2,), (3,)])
                db.commit()

            client = Mock()
            client.anonymous_login.return_value = fetch_tags.EResult.OK

            def memberships(client, appid):
                if appid == 3:
                    raise RuntimeError('Simulated failed fetch')
                return [10] if appid == 1 else []

            with patch.object(paths, 'RAW_ARCHIVES', (archive,)), \
                 patch.object(fetch_tags, 'fetch_tag_list', return_value=[{'tagid':10, 'name':'Puzzle'}]), \
                 patch.object(fetch_tags, 'SteamClient', return_value=client), \
                 patch.object(fetch_tags, 'fetch_tag_ids_for_app', side_effect=memberships):
                result = CliRunner().invoke(fetch_tags.main, ['--db', str(source)])
                self.assertEqual(result.exit_code, 0, result.exception)
                with self.assertRaisesRegex(ValueError, 'protected raw archive'):
                    database.initialize(source)
                with closing(sqlite3.connect(source)) as raw:
                    self.assertEqual(raw.execute('SELECT appid FROM lastupdate_apptags ORDER BY appid').fetchall(), [(1,), (2,)])
                    self.assertFalse(database.is_processing(raw))
                    refresh(working, source)
                with closing(database.connect(working, readonly=True)) as db:
                    self.assertEqual([tuple(row) for row in db.execute('SELECT * FROM app_tags ORDER BY appid')], [(1,10), (3,20)])
                    self.assertEqual(db.execute('SELECT name FROM tags WHERE tagid=10').fetchone()[0], 'Puzzle')


if __name__ == '__main__':
    unittest.main()
