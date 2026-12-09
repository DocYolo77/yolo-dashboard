"""Restore/save EOD checkpoints as assets of an UNPUBLISHED GitHub draft.

Only GITHUB_TOKEN from the job environment is used. No local GitHub login is read.
The reserved draft is never published. Completed generations are kept in pairs.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sqlite3
import tarfile
import tempfile

import requests

from scripts.eod_checkpoint import ARCHIVE_NAME, MAX_ARCHIVE, pack, restore, sha256
from scripts.build_fixed_screeners import read
from scripts.build_fixed_screeners import write_output

TAG = 'yolo-private-eod-state'
COMMIT = re.compile(r'eod-state-\d{4}-\d{2}-\d{2}-[a-f0-9]{32}\.json')


class GitHubState:
    def __init__(self, repository, token):
        if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repository) or not token:
            raise ValueError('GITHUB_REPOSITORY and the job GITHUB_TOKEN are required')
        self.base = 'https://api.github.com/repos/' + repository
        self.upload_base = 'https://uploads.github.com/repos/' + repository
        self.session = requests.Session()
        self.session.headers.update({'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json',
                                     'X-GitHub-Api-Version': '2022-11-28'})

    def request(self, method, path, **kwargs):
        response = self.session.request(method, self.base + path, timeout=(15, 300), **kwargs)
        if not response.ok:
            raise ValueError('GitHub state request failed: HTTP ' + str(response.status_code))
        return response

    def pages(self, path):
        page = 1
        while True:
            rows = self.request('GET', path, params={'per_page': 100, 'page': page}).json()
            yield from rows
            if len(rows) < 100:
                break
            page += 1

    @staticmethod
    def draft(release):
        if release.get('tag_name') != TAG or release.get('draft') is not True or release.get('published_at') is not None:
            raise ValueError('Private EOD storage must remain an unpublished draft; refusing access')
        return release

    def get_release(self):
        matches = [r for r in self.pages('/releases') if r['tag_name'] == TAG]
        if len(matches) != 1:
            raise ValueError('Seed the reserved private EOD draft first; no cold import will run')
        return self.draft(matches[0])

    def check_release(self, release):
        return self.draft(self.request('GET', '/releases/' + str(release['id'])).json())

    def assets(self, release):
        return list(self.pages('/releases/' + str(release['id']) + '/assets'))

    def download(self, release, asset, target, limit):
        self.check_release(release)
        if asset.get('state') != 'uploaded' or not 0 < asset['size'] <= limit:
            raise ValueError('Incomplete or oversized EOD asset')
        with self.request('GET', '/releases/assets/' + str(asset['id']),
                          headers={'Accept': 'application/octet-stream'}, stream=True) as response:
            size = 0
            with Path(target).open('xb') as handle:
                for chunk in response.iter_content(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise ValueError('Oversized EOD asset download')
                    handle.write(chunk)
        if size != asset['size']:
            raise ValueError('Truncated EOD asset download')
        digest = asset.get('digest')
        if digest and digest != 'sha256:' + sha256(target):
            raise ValueError('EOD asset digest mismatch')

    def upload(self, release, path):
        self.check_release(release)
        with Path(path).open('rb') as handle:
            response = self.session.post(self.upload_base + '/releases/' + str(release['id']) + '/assets',
                                         params={'name': Path(path).name}, data=handle,
                                         headers={'Content-Type': 'application/octet-stream'}, timeout=(15, 600))
        if not response.ok:
            raise ValueError('GitHub state upload failed: HTTP ' + str(response.status_code))
        asset = response.json()
        if asset.get('state') != 'uploaded' or asset.get('size') != Path(path).stat().st_size:
            raise ValueError('Incomplete EOD asset upload')
        # Verify the stored bytes before committing a generation.
        if asset.get('digest'):
            if asset['digest'] != 'sha256:' + sha256(path):
                raise ValueError('Uploaded EOD asset digest mismatch')
        else:
            with tempfile.TemporaryDirectory() as temporary:
                target = Path(temporary) / Path(path).name
                self.download(release, asset, target, MAX_ARCHIVE)
                if sha256(target) != sha256(path):
                    raise ValueError('Uploaded EOD asset checksum mismatch')
        self.check_release(release)
        return asset

    def committed(self, release):
        assets = self.assets(release)
        by_name = {asset['name']: asset for asset in assets}
        if len(by_name) != len(assets):
            raise ValueError('Duplicate EOD state assets')
        commits = [a for a in assets if COMMIT.fullmatch(a['name']) and a.get('state') == 'uploaded'
                   and a['name'][:-5] + '.tar.gz' in by_name]
        commits.sort(key=lambda a: (a['created_at'], a['id']), reverse=True)
        return commits, by_name

    def load(self, destination):
        if Path(destination).exists():
            raise ValueError('Restore requires a new directory')
        release = self.get_release()
        commits, assets = self.committed(release)
        for index, commit in enumerate(commits):
            try:
                with tempfile.TemporaryDirectory() as temporary:
                    temporary = Path(temporary)
                    receipt_path = temporary / commit['name']
                    self.download(release, commit, receipt_path, 1024**2)
                    receipt = read(receipt_path)
                    name = commit['name'][:-5] + '.tar.gz'
                    if not isinstance(receipt, dict) or receipt.get('archive') != name or not ARCHIVE_NAME.fullmatch(name):
                        raise ValueError('Invalid EOD commit metadata')
                    archive = temporary / name
                    self.download(release, assets[name], archive, MAX_ARCHIVE)
                    self.check_release(release)
                    result = restore(archive, receipt, destination)
                    write_output(Path(destination) / '.checkpoint-source.json', {'commit': commit['name']})
                return {**result, 'used_fallback': index > 0}
            except (ValueError, KeyError, TypeError, AttributeError, OSError, EOFError, sqlite3.Error, tarfile.TarError, requests.RequestException):
                # Restore is staged atomically: a failed generation cannot replace the store.
                self.check_release(release)
                continue
        raise ValueError('No valid EOD checkpoint available; restore the offline seed/backup')

    def save(self, store):
        release = self.get_release()
        with tempfile.TemporaryDirectory() as temporary:
            metadata = pack(store, temporary)
            archive = Path(temporary) / metadata['archive']
            self.upload(release, archive)
            # The small receipt is uploaded LAST. An interrupted upload has no commit.
            receipt = archive.with_name(archive.name[:-7] + '.json')
            self.upload(release, receipt)
        self.check_release(release)
        commits, assets = self.committed(release)
        own = metadata['archive'][:-7] + '.json'
        if not commits or commits[0]['name'] != own:
            raise ValueError('New EOD checkpoint was not committed; retaining existing versions')
        source = Path(store) / '.checkpoint-source.json'
        fallback = read(source)['commit'] if source.is_file() else (commits[1]['name'] if len(commits) > 1 else None)
        if fallback is not None and fallback not in {c['name'] for c in commits}:
            raise ValueError('Verified fallback disappeared; retaining all existing versions')
        # A corrupt latest generation must not displace the verified fallback.
        keep = {own, fallback}
        for commit in commits:
            if commit['name'] in keep:
                continue
            for name in (commit['name'], commit['name'][:-5] + '.tar.gz'):
                self.check_release(release)
                self.request('DELETE', '/releases/assets/' + str(assets[name]['id']))
        return {key: metadata[key] for key in ('raw_session', 'exported_session', 'size')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('restore', 'save'))
    parser.add_argument('--store', type=Path, required=True)
    args = parser.parse_args()
    client = GitHubState(os.environ.get('GITHUB_REPOSITORY', ''), os.environ.get('GITHUB_TOKEN', ''))
    try:
        result = client.load(args.store) if args.command == 'restore' else client.save(args.store)
        print(json.dumps(result))
    except (ValueError, KeyError, OSError, EOFError, sqlite3.Error, tarfile.TarError, requests.RequestException):
        # No response bodies, headers, signed download URLs or credentials in logs.
        raise SystemExit('EOD state operation failed. Existing checkpoints were retained; check the private draft and restore instructions.')


if __name__ == '__main__':
    main()
