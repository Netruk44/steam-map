"""Run with: .venv/bin/python -m unittest discover -s tests -v"""
from contextlib import closing
import json
import logging
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from click.testing import CliRunner
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run
import steamapi
import sqlite_helpers


SUMMARY = dict(num_reviews=2, review_score=8, review_score_desc='Very Positive',
               total_positive=25, total_negative=5, total_reviews=30)


def page(ids=(), cursor=None, summary=None):
    return dict(reviews=[dict(recommendationid=i, review=f'Review {i}',
                              weighted_vote_score=0.5, refunded=False) for i in ids],
                cursor=cursor, query_summary=SUMMARY if summary is None else summary)


class ReviewTests(unittest.TestCase):
    def test_service_request_and_response(self):
        response = page(['1'], 'a+/=')
        with patch.object(steamapi, 'call_api', return_value={'response': response}) as call:
            self.assertEqual(steamapi.get_reviews(620, {'cursor': 'a+/=', 'filter': 1}), response)
        url, params = call.call_args.args
        self.assertEqual(url, steamapi.REVIEWS_URL)
        self.assertEqual(json.loads(params['input_json']), dict(
            appid=620, languages=['english'], review_type=0, purchase_type=1,
            filter_offtopic_activity=True, cursor='a+/=', filter=1))

    def test_empty_repeated_field(self):
        with patch.object(steamapi, 'call_api', return_value={
                'response': {'query_summary': SUMMARY}}):
            self.assertEqual(steamapi.get_reviews(620)['reviews'], [])

    def test_malformed_response_is_not_an_empty_result(self):
        for payload in ({}, {'response': {}}, {'response': {'query_summary': {}, 'reviews': None}}):
            with self.subTest(payload=payload), patch.object(steamapi, 'call_api', return_value=payload):
                with self.assertRaises((KeyError, ValueError)):
                    steamapi.get_reviews(620)

    def test_http_status_checked_before_json(self):
        response = Mock()
        response.raise_for_status.side_effect = requests.HTTPError('429')
        with patch.object(steamapi.requests, 'get', return_value=response) as get, patch.object(steamapi.time, 'sleep'):
            with self.assertRaises(requests.HTTPError):
                steamapi.call_api('https://example.com')
        response.json.assert_not_called()
        self.assertEqual(get.call_args.kwargs['timeout'], 30)

    def test_small_game_fills_from_recent_through_overlapping_pages(self):
        responses = [page(['1', '2'], 'h'), page([], 'h'),
                     page(['1', '2'], 'r1', {'num_reviews': 2}),
                     page([str(i) for i in range(3, 31)], 'r2'), page([], 'r2')]
        calls = []
        def fetch(appid, params):
            calls.append(params.copy())
            return responses.pop(0)
        with patch.object(steamapi, 'get_reviews', side_effect=fetch):
            reviews, summary = steamapi.get_n_reviews(620, n=500, retries=False, include_summary=True)
        self.assertEqual([r['recommendationid'] for r in reviews], [str(i) for i in range(1, 31)])
        self.assertEqual(summary, SUMMARY)
        self.assertEqual([p['filter'] for p in calls], [0, 0, 1, 1, 1])
        self.assertEqual(calls[2]['cursor'], '*')
        self.assertNotIn('day_range', calls[2])

    def test_target_reached_without_recent(self):
        with patch.object(steamapi, 'get_reviews', return_value=page(['1', '2'], 'h')) as fetch:
            self.assertEqual(len(steamapi.get_n_reviews(620, n=2, retries=False)), 2)
        self.assertEqual(fetch.call_count, 1)

    def test_combined_target_and_mixed_id_types(self):
        with patch.object(steamapi, 'get_reviews', side_effect=[
                page(['1'], '*'), page([1, '2', '3'], 'r')]) as fetch:
            reviews = steamapi.get_n_reviews(620, n=3, retries=False)
        self.assertEqual([r['recommendationid'] for r in reviews], ['1', '2', '3'])
        self.assertEqual(fetch.call_args.args[1]['num_per_page'], 2)

    def test_page_size_capped_at_100(self):
        with patch.object(steamapi, 'get_reviews', side_effect=[
                page(range(100), 'r1'), page(range(100, 105), 'r2')]) as fetch:
            reviews = steamapi.get_n_reviews(620, n=105, helpful_only=False, retries=False)
        self.assertEqual(len(reviews), 105)
        self.assertEqual([c.args[1]['num_per_page'] for c in fetch.call_args_list], [100, 5])

    def test_cursor_cycles_and_repeated_pages_terminate(self):
        for pages in ([page(['1'], 'a'), page(['2'], 'b'), page(['3'], 'a')],
                      [page(['1'], 'a'), page(['1'], 'b')]):
            with self.subTest(pages=pages), patch.object(steamapi, 'get_reviews', side_effect=pages) as fetch:
                steamapi.get_n_reviews(620, n=50, helpful_only=False, retries=False)
                self.assertEqual(fetch.call_count, len(pages))

    def test_empty_game(self):
        with patch.object(steamapi, 'get_reviews', return_value=page()) as fetch:
            reviews, summary = steamapi.get_n_reviews(620, retries=False, include_summary=True)
        self.assertEqual(reviews, [])
        self.assertEqual(summary, SUMMARY)
        self.assertEqual(fetch.call_count, 2)

    def test_failure_does_not_return_partial_collection(self):
        with patch.object(steamapi, 'get_reviews', side_effect=[page(['1'], '*'), requests.Timeout()]):
            with self.assertRaises(requests.Timeout):
                steamapi.get_n_reviews(620, retries=False)

    def test_summary_uses_one_recent_review(self):
        with patch.object(steamapi, 'get_reviews', return_value=page()) as fetch:
            self.assertEqual(steamapi.get_app_review_summary(620, retries=False), SUMMARY)
        self.assertEqual(fetch.call_args.args[1], {'filter': 1, 'num_per_page': 1})

    def test_retry_policy(self):
        for code, attempts in [(429, 3), (503, 3), (400, 1), (403, 1)]:
            response = requests.Response()
            response.status_code = code
            error = requests.HTTPError(response=response)
            with self.subTest(code=code), patch.object(steamapi, 'get_reviews', side_effect=error) as fetch:
                with self.assertRaises(requests.HTTPError):
                    steamapi.get_reviews_with_retries.retry_with(wait=lambda state: 0)(620)
                self.assertEqual(fetch.call_count, attempts)


class RunnerTests(unittest.TestCase):
    def test_app_list_audit_and_backfill_include_gaps_below_local_maximum(self):
        first = {'response': {'apps': [{'appid': 10, 'name': 'Known'}, {'appid': 20, 'name': 'Gap'}],
                              'have_more_results': True, 'last_appid': 20}}
        last = {'response': {'apps': [{'appid': 40, 'name': 'New'}]}}
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / 'steam # archive.db'
            with closing(sqlite3.connect(db)) as conn:
                sqlite_helpers.create_tables(conn)
                sqlite_helpers.insert_gamelist(conn, [{'appid': 10, 'name': 'Known'}, {'appid': 30, 'name': 'Archive only'}])
            before = db.read_bytes()
            command = ['--db', str(db), '--api-key', 'test']
            with patch.object(steamapi, 'call_api', side_effect=[first, last] * 3) as request:
                runner = CliRunner()
                result = runner.invoke(run.main, command + ['--audit-app-list'])
                self.assertEqual(result.exit_code, 0, result.exception)
                report = json.loads(result.output)
                self.assertEqual([app['appid'] for app in report['missing_apps']], [20, 40])
                self.assertEqual(report['not_in_steam_list_appids'], [30])
                self.assertEqual(db.read_bytes(), before)

                result = runner.invoke(run.main, command + ['--update-type', 'app_list'])
                self.assertEqual(result.exit_code, 0, result.exception)
                result = runner.invoke(run.main, command + ['--audit-app-list'])
                self.assertEqual(result.exit_code, 0, result.exception)
                self.assertEqual(json.loads(result.output)['missing_count'], 0)
                self.assertEqual([call.kwargs['params'].get('last_appid') for call in request.call_args_list],
                                 [None, 20] * 3)

            with closing(sqlite3.connect(db)) as conn:
                self.assertEqual(sqlite_helpers.get_known_appids(conn), [10, 20, 30, 40])
                self.assertEqual(conn.execute('SELECT count(*) FROM appreviews').fetchone()[0], 0)

    def test_invalid_continuation_does_not_return_a_partial_list(self):
        page = {'response': {'apps': [{'appid': 10, 'name': 'First'}],
                             'have_more_results': True, 'last_appid': 10}}
        with patch.object(steamapi, 'call_api', side_effect=[page, page]):
            with self.assertRaisesRegex(steamapi.AppListError, 'pagination did not advance'):
                steamapi.get_game_list('test')

    def test_app_list_failure_does_not_log_the_key(self):
        secret = 'fixture-key-not-for-logs'
        response = Mock(status_code=403)
        response.raise_for_status.side_effect = requests.HTTPError(
            f'403 Client Error for url: https://example.com/?key={secret}', response=response)
        def get_response(**request):
            logging.getLogger('urllib3.connectionpool').debug('GET /?key=%s', request['params']['key'])
            return response

        pool_logger = logging.getLogger('urllib3.connectionpool')
        self.addCleanup(pool_logger.setLevel, pool_logger.level)
        with tempfile.TemporaryDirectory() as tmp, patch.object(steamapi.requests, 'get', side_effect=get_response) as get, patch.object(steamapi.time, 'sleep'):
            with self.assertLogs(level='DEBUG') as logs:
                result = CliRunner().invoke(run.main, ['--db', str(Path(tmp) / 'steam.db'),
                    '--new', '--verbose'], env={'STEAM_API_KEY': secret})
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertEqual(get.call_args.kwargs['params']['key'], secret)
        self.assertIn('Steam app list request failed (HTTP 403)', result.output)
        self.assertNotIn(secret, result.output + '\n'.join(logs.output))

    def test_cli_success_failure_and_summary_paths(self):
        for mode in ('reviews', 'review_summaries'):
            for fail in (False, True):
                with self.subTest(mode=mode, fail=fail), tempfile.TemporaryDirectory() as tmp:
                    db = str(Path(tmp) / 'steam.db')
                    conn = sqlite_helpers.create_connection(db, new=True)
                    sqlite_helpers.insert_gamelist(conn, [{'appid': 620, 'name': 'Portal 2'}])
                    sqlite_helpers.insert_appdetails_reviewsummary(conn, 620, SUMMARY)
                    conn.close()
                    target = 'get_n_reviews' if mode == 'reviews' else 'get_app_review_summary'
                    result_value = (page(['1'])['reviews'], SUMMARY) if mode == 'reviews' else SUMMARY
                    with patch.object(steamapi, 'get_game_list', return_value=[]), patch.object(
                            steamapi, target, return_value=result_value,
                            side_effect=requests.Timeout() if fail else None) as fetch:
                        result = CliRunner().invoke(run.main, ['--db', db, '--api-key', 'test',
                            '--update-type', mode, '--update-all', '--fast-skip'])
                    self.assertEqual(result.exit_code, 0, result.output)
                    self.assertFalse(fetch.call_args.kwargs['retries'])
                    with sqlite3.connect(db) as conn:
                        self.assertEqual(conn.execute('SELECT COUNT(*) FROM lastupdate_appreviews').fetchone()[0],
                                         0 if fail else 1)
                        self.assertEqual(conn.execute('SELECT total_reviews FROM appdetails_reviewsummary').fetchone()[0], 30)
                        count = conn.execute('SELECT COUNT(*) FROM appreviews').fetchone()[0]
                        self.assertEqual(count, 1 if mode == 'reviews' and not fail else 0)
                        if count:
                            stored = json.loads(conn.execute('SELECT datajson FROM appreviews').fetchone()[0])
                            self.assertEqual(stored['weighted_vote_score'], 0.5)
                            self.assertFalse(stored['refunded'])
                            self.assertNotIn('num_games_owned', stored)

    def test_review_selection_uses_configured_target(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(steamapi, 'get_game_list', return_value=[]), patch.object(
                sqlite_helpers, 'get_appreviews_to_update', return_value=[]) as select:
            result = CliRunner().invoke(run.main, ['--db', str(Path(tmp) / 'steam.db'), '--new',
                '--api-key', 'test', '--update-type', 'reviews', '--review-count', '500'])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertEqual(select.call_args.kwargs['minimum_review_count'], 500)

    def test_collection_rejects_working_database_before_contacting_steam(self):
        from shared.storage.database import initialize

        with tempfile.TemporaryDirectory() as tmp, patch.object(steamapi, 'get_game_list') as fetch:
            working = Path(tmp) / 'work.db'
            initialize(working)
            before = working.read_bytes()
            result = CliRunner().invoke(run.main, ['--db', str(working), '--api-key', 'test'])
            self.assertNotEqual(result.exit_code, 0, result.output)
            self.assertIn('Expected a source database, found working', result.output)
            self.assertEqual(working.read_bytes(), before)
            fetch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
