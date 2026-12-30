"""Netlify publishing: right project, no needless deploys, no address in the log."""
from contextlib import redirect_stdout
import datetime as dt
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError
import zipfile

from scripts import publish_netlify as netlify

DAY = '2026-12-29'
VERSION = DAY + '-' + 'a' * 32
SITE = {'name': 'yolo-dashboard-0127-test', 'id': 'site-id'}


class NetlifyTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.site = Path(temporary.name)
        (self.site / 'data').mkdir()
        (self.site / 'index.html').write_text('x')
        (self.site / '.nojekyll').touch()
        (self.site / 'data/a.json').write_text('{}')
        (self.site / 'release.json').write_text(json.dumps({'as_of_date': DAY, 'eod_version': VERSION}))

    def run_publish(self, request, **options):
        log = io.StringIO()
        with redirect_stdout(log):
            result = netlify.publish('token', self.site, request=request, sleep=Mock(), **options)
        return result, log.getvalue()

    def test_deploys_whole_package_and_verifies_the_address(self):
        request = Mock(side_effect=[[SITE], {'id': 'd1', 'state': 'uploaded'}, {'id': 'd1', 'state': 'ready'}])
        check = Mock()
        result, log = self.run_publish(request, live=Mock(return_value=None), check=check)
        self.assertEqual(result['status'], 'published')
        check.assert_called_once_with('https://yolo-dashboard-0127-test.netlify.app/', DAY, VERSION)
        with zipfile.ZipFile(io.BytesIO(request.call_args_list[1].args[3])) as archive:
            self.assertEqual(set(archive.namelist()), {'index.html', 'data/a.json', 'release.json', '_headers'})
            self.assertIn(b'noindex', archive.read('_headers'))
        self.assertTrue(all(line.startswith('::add-mask::') for line in log.splitlines()))
        self.assertNotIn(SITE['name'], json.dumps(result))

    def test_identical_release_is_not_deployed_again(self):
        request = Mock(side_effect=[[SITE]])
        result, _ = self.run_publish(request, live=Mock(return_value={'eod_version': VERSION}), check=Mock())
        self.assertEqual(result['status'], 'already_current')
        self.assertEqual(request.call_count, 1)

    def test_missing_or_ambiguous_project_stops_before_deploying(self):
        for sites in ([], [SITE, {'name': 'yolo-dashboard-0227-x', 'id': '2'}], [{'name': 'other', 'id': '3'}]):
            request = Mock(side_effect=[sites])
            with self.subTest(sites=sites), self.assertRaisesRegex(netlify.PublishError, 'exactly one'):
                self.run_publish(request, live=Mock(), check=Mock())
            self.assertEqual(request.call_count, 1)

    def test_failed_deploy_and_private_site_are_errors_without_the_address(self):
        with self.assertRaisesRegex(netlify.PublishError, 'not become ready'):
            self.run_publish(Mock(side_effect=[[SITE], {'id': 'd', 'state': 'error'}]), live=Mock(return_value=None))
        with self.assertRaisesRegex(netlify.PublishError, 'visibility') as caught:
            self.run_publish(Mock(side_effect=[[SITE], {'id': 'd', 'state': 'ready'}]), live=Mock(return_value=None),
                             check=Mock(side_effect=ValueError('https://secret.netlify.app')))
        self.assertNotIn('netlify.app', str(caught.exception))

    def test_api_error_does_not_reveal_the_request_address(self):
        opener = Mock(side_effect=HTTPError('https://api/sites/site-id', 401, 'no', {}, None))
        with self.assertRaises(netlify.PublishError) as caught:
            netlify.call('token', 'GET', '/sites/site-id', opener=opener)
        self.assertNotIn('site-id', str(caught.exception))

    def test_recovery_check_needs_yesterdays_session(self):
        for day, expected in ((dt.date(2026, 12, 30), True), (dt.date(2026, 12, 31), False)):
            with redirect_stdout(io.StringIO()):
                self.assertIs(netlify.is_current('t', today=day, request=Mock(return_value=[SITE]),
                              live=Mock(return_value={'as_of_date': DAY})), expected)


if __name__ == '__main__':
    unittest.main()
