"""Publish the verified dashboard package to Netlify and read it back anonymously.

The address is only shared with members, while this repository's Actions logs may be
public. So the address, project name and ids are masked and never printed on purpose.
The project is found by its name prefix: renaming it once a month changes the public
address without touching this workflow, as long as the prefix stays.
"""
import argparse
import datetime as dt
import io
import json
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import zipfile

from scripts.verify_published_dashboard import fetch_json, verify_release

API = 'https://api.netlify.com/api/v1'
PREFIX = 'yolo-dashboard-'
HEADERS = """/*
  X-Robots-Tag: noindex, nofollow
  Referrer-Policy: no-referrer
/data/screener_charts/*
  Cache-Control: public, max-age=604800, immutable
"""


class PublishError(ValueError):
    """Message is safe for a public log."""


def mask(*values):
    for value in values:
        if value:
            print('::add-mask::' + value)


def call(token, method, path, body=None, content_type=None, *, opener=urlopen):
    headers = {'Authorization': 'Bearer ' + token, 'Accept': 'application/json',
               'User-Agent': 'YOLO-Dashboard-Publish/1.0'}
    if content_type:
        headers['Content-Type'] = content_type
    try:
        with opener(Request(API + path, data=body, headers=headers, method=method), timeout=300) as response:
            return json.load(response)
    except HTTPError as error:
        raise PublishError(f'Netlify API answered HTTP {error.code} to {method}') from None
    except (URLError, OSError, ValueError):
        raise PublishError(f'Netlify API unreachable or unreadable on {method}') from None


def find_site(token, *, request=call):
    rows = request(token, 'GET', '/sites?per_page=100&name=' + quote(PREFIX))
    sites = [row for row in rows if re.fullmatch(re.escape(PREFIX) + r'[a-z0-9-]+', row.get('name', ''))]
    for site in sites:
        mask(site['name'], site['id'])
    if len(sites) != 1:
        raise PublishError(f'Expected exactly one Netlify project named {PREFIX}*, found {len(sites)}')
    return sites[0]


def site_url(site):
    return 'https://' + site['name'] + '.netlify.app/'


def live_release(url, *, fetch=fetch_json):
    """Return the published release, or None if nothing valid is reachable."""
    try:
        release = fetch(url + 'release.json?t=' + str(time.time_ns()))
        meta = fetch(url + 'data/market_overview.json?t=' + str(time.time_ns()))['meta']
        if all(release[key] == meta[key] for key in ('as_of_date', 'eod_version')):
            return release
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def package(site_dir):
    root = Path(site_dir).resolve()
    release = json.loads((root / 'release.json').read_text(encoding='utf8'))
    if not (root / 'index.html').is_file() or (root / '_headers').exists():
        raise PublishError('Unexpected website package')
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob('*')):
            if path.is_symlink():
                raise PublishError('Website package contains a link')
            if path.is_file() and path.name != '.nojekyll':
                archive.write(path, path.relative_to(root).as_posix())
        archive.writestr('_headers', HEADERS)
    return release, buffer.getvalue()


def publish(token, site_dir, *, request=call, live=live_release, check=verify_release,
            attempts=60, sleep=time.sleep):
    release, body = package(site_dir)
    site = find_site(token, request=request)
    url = site_url(site)
    current = live(url)
    # Every production deploy costs Netlify credits, so an identical release is not sent again.
    if current and current['eod_version'] == release['eod_version']:
        status = 'already_current'
    else:
        deploy = request(token, 'POST', '/sites/' + site['id'] + '/deploys', body, 'application/zip')
        mask(deploy['id'])
        for attempt in range(attempts):
            if deploy.get('state') in ('ready', 'error'):
                break
            sleep(5)
            deploy = request(token, 'GET', '/deploys/' + deploy['id'])
        if deploy.get('state') != 'ready':
            raise PublishError('Netlify deploy did not become ready')
        status = 'published'
    try:
        check(url, release['as_of_date'], release['eod_version'])
    except ValueError:
        raise PublishError('Deployed, but the public address does not serve the new release anonymously. '
                           'Check that project visibility is set to public.') from None
    return {'status': status, 'as_of_date': release['as_of_date'], 'eod_version': release['eod_version']}


def is_current(token, *, today=None, request=call, live=live_release):
    today = today or dt.datetime.now(dt.timezone.utc).date()
    release = live(site_url(find_site(token, request=request)))
    return bool(release) and release['as_of_date'] == (today - dt.timedelta(days=1)).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check', 'publish'))
    parser.add_argument('--site', type=Path)
    args = parser.parse_args()
    token = os.environ.get('NETLIFY_AUTH_TOKEN', '')
    if args.command == 'check':
        # Without a token Netlify is not in use yet and must not force recovery runs.
        try:
            current = is_current(token) if token else True
        except PublishError as error:
            print(error)
            current = False
        print('Netlify release already current:', current)
        with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf8') as handle:
            handle.write('current=' + str(current).lower() + '\n')
        return
    if not token:
        print('::notice::NETLIFY_AUTH_TOKEN is not set, Netlify publication skipped')
        return
    if not args.site:
        parser.error('publish needs --site')
    try:
        print(json.dumps(publish(token, args.site)))
    except PublishError as error:
        raise SystemExit('::error::' + str(error))


if __name__ == '__main__':
    main()
