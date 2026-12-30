"""Read back a GitHub Pages deployment anonymously and check its EOD revision."""
import argparse
from datetime import date
import json
import math
import os
import re
import time
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen


def pages_base(url, repository):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repository):
        raise ValueError('Expected GitHub repository owner/name')
    owner, name = repository.split('/')
    path = urlsplit(url)
    expected_path = '/' if name.lower() == owner.lower() + '.github.io' else '/' + name + '/'
    if (path.scheme != 'https' or path.netloc.lower() != owner.lower() + '.github.io'
            or path.path.rstrip('/') + '/' != expected_path or path.query or path.fragment):
        raise ValueError('Deployment URL does not match this repository GitHub Pages address')
    return 'https://' + path.netloc.lower() + expected_path


def fetch_json(url):
    request = Request(url, headers={'Accept':'application/json', 'Cache-Control':'no-cache',
                                   'User-Agent':'YOLO-Dashboard-Pages-Readback/1.0'})
    with urlopen(request, timeout=10) as response:
        if response.status != 200 or response.headers.get_content_type() != 'application/json':
            raise ValueError('Published JSON endpoint is unavailable or requires sign-in')
        payload = response.read(4 * 1024**2 + 1)
    if len(payload) > 4 * 1024**2:
        raise ValueError('Oversized public dashboard response')
    def reject_constant(value):
        raise ValueError('Non-finite published JSON number')
    return json.loads(payload, parse_constant=reject_constant)


def verify(url, expected_session, expected_version, repository, **options):
    return verify_release(pages_base(url, repository), expected_session, expected_version, **options)


def verify_release(base, expected_session, expected_version, *, fetch=fetch_json,
                   attempts=18, delay=5, sleep=time.sleep):
    """Check any trusted base address; the caller is responsible for the target."""
    if date.fromisoformat(expected_session).isoformat() != expected_session or not re.fullmatch(
            re.escape(expected_session) + r'-[a-f0-9]{32}', expected_version):
        raise ValueError('Invalid expected EOD session or revision')
    if attempts < 1 or attempts > 36 or delay < 0 or delay > 10:
        raise ValueError('Invalid readback retry limits')
    last_error = None
    for attempt in range(attempts):
        try:
            suffix = '?revision=' + quote(expected_version) + '&check=' + str(attempt)
            release = fetch(base + 'release.json' + suffix)
            if release.get('as_of_date') != expected_session or release.get('eod_version') != expected_version:
                raise ValueError('Published site still serves a different EOD release')
            overview = fetch(base + 'data/market_overview.json' + suffix)
            meta, health, benchmark = overview['meta'], overview['health'], overview['benchmarks']['QQQ']
            last = overview['qqq_chart']['bars'][-1]
            close = last['c']
            if (meta['as_of_date'] != expected_session or meta['eod_version'] != expected_version
                    or last['date'] != expected_session or health['as_of_date'] != expected_session
                    or benchmark['date'] != expected_session or type(close) not in (int, float)
                    or not math.isfinite(close) or close <= 0
                    or not close == benchmark['c'] == health['price_structure']['close']):
                raise ValueError('Published chart, scores and release metadata differ')
            return {'status':'verified', 'url':base, 'as_of_date':expected_session,
                    'eod_version':expected_version, 'qqq_close':close}
        except (ValueError, KeyError, TypeError, IndexError, OSError) as error:
            last_error = error
            if attempt + 1 < attempts:
                sleep(delay)
    raise ValueError('Published site readback failed after bounded retries: ' + str(last_error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True)
    parser.add_argument('--expected-session', required=True)
    parser.add_argument('--expected-version', required=True)
    parser.add_argument('--repository', default=os.environ.get('GITHUB_REPOSITORY'))
    args = parser.parse_args()
    result = verify(args.url, args.expected_session, args.expected_version, args.repository or '')
    print(json.dumps(result))
    summary = os.environ.get('GITHUB_STEP_SUMMARY')
    if summary:
        with open(summary, 'a', encoding='utf8') as handle:
            handle.write('\nPublished website verified anonymously: ' + result['url'] + '\n')
            handle.write('US session: ' + result['as_of_date'] + '\n')


if __name__ == '__main__':
    main()
