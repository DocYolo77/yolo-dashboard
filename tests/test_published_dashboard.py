"""Anonymous Pages readback rejects stale/mixed releases and wrong targets."""
from copy import deepcopy
from email.message import Message
from io import BytesIO
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch
from urllib.error import URLError

from scripts import verify_published_dashboard as published


ROOT = Path(__file__).resolve().parents[1]
OVERVIEW = json.loads((ROOT/'data/market_overview.json').read_text(encoding='utf8'))
DAY, VERSION = (OVERVIEW['meta'][key] for key in ('as_of_date','eod_version'))
URL = 'https://owner.github.io/dashboard/'
REPOSITORY = 'owner/dashboard'


class PublishedDashboardTests(TestCase):
    def fetch(self, url):
        return {'as_of_date':DAY,'eod_version':VERSION} if '/release.json?' in url else deepcopy(OVERVIEW)

    def test_real_export_is_verified_under_project_subpath(self):
        fetch = Mock(side_effect=self.fetch)
        result = published.verify(URL,DAY,VERSION,REPOSITORY,fetch=fetch)
        self.assertEqual(result['qqq_close'],OVERVIEW['qqq_chart']['bars'][-1]['c'])
        self.assertEqual(result['as_of_date'],DAY)
        self.assertEqual(result['url'],URL)
        self.assertTrue(all(call.args[0].startswith(URL) for call in fetch.call_args_list))

    def test_cdn_stale_release_is_retried_before_overview_is_read(self):
        fetch = Mock(side_effect=[{'as_of_date':'2000-01-03','eod_version':'old'},
                                 {'as_of_date':DAY,'eod_version':VERSION}, deepcopy(OVERVIEW)])
        sleep = Mock()
        result = published.verify(URL,DAY,VERSION,REPOSITORY,fetch=fetch,attempts=2,sleep=sleep)
        self.assertEqual(result['status'],'verified')
        sleep.assert_called_once_with(5)
        self.assertIn('release.json?',fetch.call_args_list[1].args[0])

    def test_mixed_chart_and_scores_never_report_success(self):
        overview = deepcopy(OVERVIEW); overview['qqq_chart']['bars'][-1]['c'] += 1
        def fetch(url):
            return self.fetch(url) if '/release.json?' in url else overview
        with self.assertRaisesRegex(ValueError,'chart, scores'):
            published.verify(URL,DAY,VERSION,REPOSITORY,fetch=fetch,attempts=2,sleep=Mock())

    def test_another_repository_or_nonhttps_target_is_rejected_without_fetch(self):
        fetch = Mock()
        for url in ('http://owner.github.io/dashboard/', 'https://other.github.io/dashboard/',
                    'https://owner.github.io/other/', 'https://owner.github.io/',
                    'https://owner.github.io/dashboard/?token=no', 'https://user@owner.github.io/dashboard/'):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError,'Deployment URL'):
                published.verify(url,DAY,VERSION,REPOSITORY,fetch=fetch)
        fetch.assert_not_called()

    def test_missing_public_data_exhausts_a_bounded_retry(self):
        fetch = Mock(side_effect=URLError('not published yet')); sleep = Mock()
        with self.assertRaisesRegex(ValueError,'bounded retries'):
            published.verify(URL,DAY,VERSION,REPOSITORY,fetch=fetch,attempts=3,sleep=sleep)
        self.assertEqual(fetch.call_count,3)
        self.assertEqual(sleep.call_count,2)

    def test_login_html_is_not_accepted_as_json(self):
        response = BytesIO(b'<html>Sign in</html>'); response.status = 200
        response.headers = Message(); response.headers['Content-Type'] = 'text/html'
        with patch.object(published,'urlopen',return_value=response):
            with self.assertRaisesRegex(ValueError,'requires sign-in'):
                published.fetch_json(URL+'release.json')

    def test_page_url_supports_user_sites_and_custom_domain_must_be_explicit(self):
        self.assertEqual(published.pages_base('https://owner.github.io/','owner/owner.github.io'),
                         'https://owner.github.io/')
        with self.assertRaisesRegex(ValueError,'Deployment URL'):
            published.pages_base('https://example.com/','owner/dashboard')
