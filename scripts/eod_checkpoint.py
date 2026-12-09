"""Portable private EOD working set. No network access or website publication."""
import argparse
from contextlib import ExitStack, closing
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sqlite3
import tarfile
import tempfile
from uuid import uuid4

from scripts.build_fixed_screeners import read, write_output
from scripts.run_daily_dashboard import validate_exports
from scripts.nasdaq_membership import load_books, symbols

ROOT = Path(__file__).resolve().parents[1]
REVISION = r'\d{4}-\d{2}-\d{2}-[a-f0-9]{32}'
ARCHIVE_NAME = re.compile(r'eod-state-' + REVISION + r'\.tar\.gz')
MAX_ARCHIVE = 2 * 1024**3 - 1
MAX_EXPANDED = 20 * 1024**3


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def allowed(name):
    path = PurePosixPath(name)
    if path.as_posix() != name or path.is_absolute() or any(p in ('..', '.', '') for p in path.parts) or '\\' in name or ':' in name:
        return False
    if name in ('market_history.sqlite3', 'latest.json', 'daily-latest.json', 'martin-reference.json', 'calibration/archive-state.json'):
        return True
    parts = path.parts
    if len(parts) >= 3 and parts[0] in ('snapshots', 'reference-charts', 'nasdaq-breadth', 'daily-releases'):
        return bool(re.fullmatch(REVISION, parts[1])) and path.suffix in ('.json', '.csv')
    if len(parts) == 3 and parts[:2] == ('calibration', 'prices'):
        return path.suffix == '.csv'
    if len(parts) == 3 and parts[:2] == ('calibration', 'membership'):
        return bool(re.fullmatch(r'n100-ticker-changes-\d{4}\.yaml|parsed-history\.json', parts[-1]))
    return len(parts) >= 2 and parts[0] in ('holdings-source', 'momentum-cohorts') and path.suffix == '.json'


def inside(store, relative):
    if not allowed(relative):
        raise ValueError('Unsafe checkpoint member')
    path = store / relative
    if not path.resolve().is_relative_to(store) or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('Checkpoint must not follow symlinks')
    return path


def validate_store(store):
    store = Path(store).resolve()
    inside(store, 'market_history.sqlite3')
    manifest = read(store / 'latest.json')
    version = manifest['version']
    if not re.fullmatch(REVISION, version) or version[:10] != manifest['as_of_date']:
        raise ValueError('Invalid raw snapshot revision')
    for key in ('market', 'screener'):
        path = inside(store, manifest[key])
        if not path.is_file() or not manifest[key].startswith('snapshots/' + version + '/'):
            raise ValueError('Missing pinned raw snapshot')
    charts = manifest['charts']
    if charts != 'snapshots/' + version + '/charts/' or not (store / charts / 'QQQ.json').is_file():
        raise ValueError('Missing pinned chart history')
    with closing(sqlite3.connect((store / 'market_history.sqlite3').as_uri() + '?mode=ro', uri=True)) as db:
        if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            raise ValueError('Invalid history database')
        if db.execute('SELECT MAX(session) FROM sessions').fetchone()[0] != manifest['as_of_date']:
            raise ValueError('History and raw snapshot differ')
    for required in ('calibration/prices/SPY.csv', 'calibration/prices/QQQ.csv', 'calibration/archive-state.json', 'martin-reference.json'):
        if not inside(store, required).is_file():
            raise ValueError('Incomplete private working set: ' + required)
    books = load_books(store / 'calibration/membership')
    if int(manifest['as_of_date'][:4]) not in {book['year'] for book in books}:
        raise ValueError('Missing current-year historical membership')
    if any(not inside(store, f'calibration/prices/{symbol}.csv').is_file() for symbol in symbols(books)):
        raise ValueError('Missing historical member prices')
    if not list((store / 'holdings-source').glob('*.json')):
        raise ValueError('Missing ETF holdings')
    pointer = read(store / 'daily-latest.json')
    directory = inside(store, pointer['directory'] + '/receipt.json').parent
    if directory.parent != store / 'daily-releases' or pointer['as_of_date'] > manifest['as_of_date']:
        raise ValueError('Invalid validated export pointer')
    audit = validate_exports(directory / 'data', pointer['as_of_date'])
    if audit['files'] != pointer['files'] or audit['eod_version'] != pointer['eod_version']:
        raise ValueError('Validated export checksum mismatch')
    receipt = read(directory / 'receipt.json')
    if receipt['files'] != audit['files'] or receipt['status'] != 'validated':
        raise ValueError('Invalid daily export receipt')
    return {'raw_session': manifest['as_of_date'], 'exported_session': pointer['as_of_date']}


def selected_files(store):
    """Keep required inputs, current + fallback exports; omit old captures/reports."""
    manifest = read(store / 'latest.json')
    pointer = read(store / 'daily-latest.json')
    releases = {pointer['directory'].split('/')[-1]}
    candidates = sorted((p for p in (store / 'daily-releases').iterdir()
                         if p.is_dir() and not p.is_symlink() and re.fullmatch(REVISION, p.name)),
                        key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    # Older receipts need not use the current methodology; they are retained as fallback.
    for path in candidates:
        if len(releases) >= 2:
            break
        if path.name not in releases and (path / 'receipt.json').is_file():
            releases.add(path.name)
    versions = {manifest['version']}
    marker = read(store / 'calibration/archive-state.json')
    if marker.get('eod_version'):
        versions.add(marker['eod_version'])
    for release in releases:
        versions.add(read(store / 'daily-releases' / release / 'receipt.json')['eod_version'])
    raw = sorted((p for p in (store / 'snapshots').iterdir()
                  if p.is_dir() and not p.is_symlink() and re.fullmatch(REVISION, p.name)),
                 key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    for path in raw:
        if path.name != manifest['version']:
            versions.add(path.name)
            break
    roots = ['latest.json', 'daily-latest.json', 'martin-reference.json', 'calibration/archive-state.json',
             'calibration/prices', 'calibration/membership', 'holdings-source', 'momentum-cohorts']
    roots += [f'{folder}/{version}' for folder in ('snapshots', 'reference-charts', 'nasdaq-breadth') for version in versions]
    roots += ['daily-releases/' + version for version in releases]
    files = set()
    for relative in roots:
        path = store / relative
        if path.is_symlink():
            raise ValueError('Checkpoint must not follow symlinks')
        if not path.exists():
            continue
        for item in path.rglob('*') if path.is_dir() else [path]:
            if item.is_symlink():
                raise ValueError('Checkpoint must not follow symlinks')
            if item.is_file():
                name = item.relative_to(store).as_posix()
                if allowed(name):
                    inside(store, name)
                    files.add(name)
    return sorted(files)


def pack(store, output):
    store, output = Path(store).resolve(), Path(output).resolve()
    if output.is_relative_to(store) or output.is_relative_to(ROOT):
        raise ValueError('Checkpoint output must stay outside the store and checkout')
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        for name in ('daily-export-lock.sqlite3', 'run_lock.sqlite3'):
            lock = stack.enter_context(closing(sqlite3.connect(store / name, timeout=5)))
            lock.execute('BEGIN IMMEDIATE')
        state = validate_store(store)
        files = selected_files(store)
        with tempfile.TemporaryDirectory(dir=output) as temporary:
            temporary = Path(temporary)
            database = temporary / 'market_history.sqlite3'
            with closing(sqlite3.connect((store / database.name).as_uri() + '?mode=ro', uri=True)) as source, \
                    closing(sqlite3.connect(database)) as destination:
                source.backup(destination)
            paths = {name: store / name for name in files}
            paths[database.name] = database
            records = {name: {'size': path.stat().st_size, 'sha256': sha256(path)} for name, path in paths.items()}
            metadata = {'schema_version': 1, **state, 'created_at': datetime.now(timezone.utc).isoformat(), 'files': records}
            identifier = 'eod-state-' + state['raw_session'] + '-' + uuid4().hex
            archive = temporary / (identifier + '.tar.gz')
            with tarfile.open(archive, 'w:gz', compresslevel=6) as tar:
                for name, path in sorted(paths.items()):
                    tar.add(path, arcname=name, recursive=False)
                payload = json.dumps(metadata, sort_keys=True).encode()
                info = tarfile.TarInfo('checkpoint-manifest.json'); info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
            if archive.stat().st_size > MAX_ARCHIVE:
                raise ValueError('Checkpoint exceeds the GitHub release-asset size limit')
            receipt = {key: value for key, value in metadata.items() if key != 'files'}
            receipt.update(archive=archive.name, size=archive.stat().st_size, sha256=sha256(archive))
            final = output / archive.name
            archive.replace(final)
            write_output(final.with_name(identifier + '.json'), receipt)
    return receipt


def restore(archive, receipt, destination):
    archive, destination = Path(archive), Path(destination).resolve()
    if destination.exists() or destination.is_relative_to(ROOT):
        raise ValueError('Restore requires a new directory outside the checkout')
    if (not isinstance(receipt, dict) or receipt.get('schema_version') != 1
            or not isinstance(receipt.get('archive'), str) or not ARCHIVE_NAME.fullmatch(receipt['archive'])
            or type(receipt.get('size')) is not int or not 0 < receipt['size'] <= MAX_ARCHIVE
            or not isinstance(receipt.get('sha256'), str) or not re.fullmatch(r'[a-f0-9]{64}', receipt['sha256'])
            or archive.stat().st_size != receipt['size'] or sha256(archive) != receipt['sha256']):
        raise ValueError('Checkpoint archive checksum or metadata mismatch')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / 'store'; stage.mkdir()
        with tarfile.open(archive, 'r:gz') as tar:
            members = tar.getmembers()
            names = [m.name for m in members]
            if (len(members) > 100000 or len(names) != len(set(names))
                    or sum(m.size for m in members) > MAX_EXPANDED
                    or any(not m.isfile() or (m.name != 'checkpoint-manifest.json' and not allowed(m.name)) for m in members)):
                raise ValueError('Unsafe checkpoint archive')
            info = tar.getmember('checkpoint-manifest.json')
            if info.size > 20 * 1024**2:
                raise ValueError('Oversized checkpoint manifest')
            metadata = json.load(tar.extractfile(info))
            records = metadata['files']
            if (metadata['schema_version'] != 1 or set(records) != set(names) - {'checkpoint-manifest.json'}
                    or any(metadata[key] != receipt[key] for key in ('raw_session', 'exported_session', 'created_at'))):
                raise ValueError('Checkpoint manifest mismatch')
            for member in members:
                if member.name == 'checkpoint-manifest.json':
                    continue
                target = inside(stage.resolve(), member.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, target.open('xb') as handle:
                    shutil.copyfileobj(source, handle)
                if member.size != records[member.name]['size'] or sha256(target) != records[member.name]['sha256']:
                    raise ValueError('Checkpoint member checksum mismatch')
        state = validate_store(stage)
        if any(state[key] != receipt[key] for key in state):
            raise ValueError('Restored session mismatch')
        stage.replace(destination)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('pack'); create.add_argument('--store', type=Path, required=True); create.add_argument('--output', type=Path, required=True)
    load = commands.add_parser('restore'); load.add_argument('--archive', type=Path, required=True); load.add_argument('--receipt', type=Path, required=True); load.add_argument('--store', type=Path, required=True)
    args = parser.parse_args()
    result = pack(args.store, args.output) if args.command == 'pack' else restore(args.archive, read(args.receipt), args.store)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
