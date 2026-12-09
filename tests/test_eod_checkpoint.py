"""Checkpoint integrity, bounded working sets and atomic restore; no network."""
from contextlib import closing
import io
import json
from pathlib import Path
import sqlite3
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import eod_checkpoint as checkpoint
from scripts.build_fixed_screeners import read, write_output
from scripts import prepare_dashboard_site as site

DAY = '2026-12-07'
VERSION = DAY + '-' + 'a' * 32
OLD = '2026-12-02-' + 'b' * 32
RELEASE = DAY + '-' + 'c' * 32
STATE = {'raw_session': DAY, 'exported_session': DAY}


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = self.root / 'private'; self.store.mkdir()
        self.output = self.root / 'archives'
        self.destination = self.root / 'restored'
        self.manifest = {'version': VERSION, 'as_of_date': DAY,
                         'market': f'snapshots/{VERSION}/market.json',
                         'screener': f'snapshots/{VERSION}/screener.json',
                         'charts': f'snapshots/{VERSION}/charts/'}
        write_output(self.store / 'latest.json', self.manifest)
        write_output(self.store / 'calibration/archive-state.json', {'eod_version': VERSION})
        for name in (self.manifest['market'], self.manifest['screener'], self.manifest['charts'] + 'QQQ.json',
                     'martin-reference.json', 'holdings-source/HACK.json'):
            write_output(self.store / name, {'marker': name})
        tickers = ['X' + str(i).zfill(3) for i in range(100)]
        membership = self.store / 'calibration/membership'; membership.mkdir(parents=True)
        for year in range(2022, 2027):
            (membership / f'n100-ticker-changes-{year}.yaml').write_text(
                f'year: {year}\ntickers_on_Jan_1:\n' + ''.join('  - ' + s + '\n' for s in tickers) + 'changes:\n')
        for symbol in ('SPY', 'QQQ', *tickers):
            path = self.store / 'calibration/prices' / (symbol + '.csv')
            path.parent.mkdir(parents=True, exist_ok=True); path.write_text('date,c\n2026-12-07,100\n')
        write_output(self.store / 'daily-latest.json', {'directory': 'daily-releases/' + RELEASE,
                     'eod_version': VERSION, 'as_of_date': DAY, 'files': {}})
        write_output(self.store / 'daily-releases' / RELEASE / 'receipt.json',
                     {'status': 'validated', 'eod_version': VERSION, 'files': {}})
        with closing(sqlite3.connect(self.store / 'market_history.sqlite3')) as db:
            db.execute('CREATE TABLE sessions (session TEXT)')
            db.execute('INSERT INTO sessions VALUES (?)', (DAY,)); db.commit()
        self.audit = {'files': {}, 'eod_version': VERSION}

    def pack(self):
        with patch.object(checkpoint, 'validate_exports', return_value=self.audit):
            return checkpoint.pack(self.store, self.output)

    def restore(self, receipt):
        with patch.object(checkpoint, 'validate_exports', return_value=self.audit):
            return checkpoint.restore(self.output / receipt['archive'], receipt, self.destination)

    def test_roundtrip_uses_consistent_sqlite_and_omits_nonworking_data(self):
        for name in ('captures/private.json', 'exports/obsolete.json', '.env', 'calibration/reports/report.json',
                     'calibration/.update-stale/prices.json', 'daily-staging/incomplete/data.json'):
            path = self.store / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text('never upload')
        receipt = self.pack()
        self.assertEqual(self.restore(receipt), STATE)
        self.assertTrue((self.destination / 'calibration/prices/SPY.csv').is_file())
        self.assertTrue((self.destination / 'calibration/membership/n100-ticker-changes-2026.yaml').is_file())
        self.assertTrue((self.destination / 'holdings-source/HACK.json').is_file())
        self.assertFalse((self.destination / '.env').exists())
        self.assertFalse((self.destination / 'captures').exists())
        self.assertFalse((self.destination / 'calibration/reports').exists())
        with closing(sqlite3.connect(self.destination / 'market_history.sqlite3')) as db:
            self.assertEqual(db.execute('SELECT session FROM sessions').fetchone()[0], DAY)

    def test_current_and_fallback_are_both_selected(self):
        write_output(self.store / 'snapshots' / OLD / 'market.json', {})
        write_output(self.store / 'daily-releases' / OLD / 'receipt.json', {'eod_version': OLD})
        selected = checkpoint.selected_files(self.store)
        self.assertIn(f'snapshots/{OLD}/market.json', selected)
        self.assertIn(f'daily-releases/{OLD}/receipt.json', selected)

    def test_missing_historical_membership_blocks_seed_and_restore(self):
        (self.store / 'calibration/membership/n100-ticker-changes-2026.yaml').unlink()
        with self.assertRaisesRegex(ValueError, 'current-year'):
            self.pack()

    def test_archive_corruption_does_not_create_destination(self):
        receipt = self.pack()
        with (self.output / receipt['archive']).open('ab') as handle:
            handle.write(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.restore(receipt)
        self.assertFalse(self.destination.exists())

    def test_malformed_receipt_is_rejected_without_writing(self):
        receipt = self.pack(); archive = self.output / receipt['archive']
        for value in ([], {'schema_version': 1}, {**receipt, 'size': 'wrong'}, {**receipt, 'sha256': None}):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'checksum or metadata'):
                    checkpoint.restore(archive, value, self.destination)
                self.assertFalse(self.destination.exists())

    def test_member_corruption_even_with_new_outer_checksum_is_rejected(self):
        receipt = self.pack(); path = self.output / receipt['archive']
        with tarfile.open(path, 'r:gz') as tar:
            contents = [(m.name, tar.extractfile(m).read()) for m in tar.getmembers()]
        with tarfile.open(path, 'w:gz') as tar:
            for name, payload in contents:
                if name == 'martin-reference.json': payload += b'bad'
                info = tarfile.TarInfo(name); info.size = len(payload); tar.addfile(info, io.BytesIO(payload))
        receipt.update(size=path.stat().st_size, sha256=checkpoint.sha256(path))
        with self.assertRaisesRegex(ValueError, 'member checksum'):
            self.restore(receipt)
        self.assertFalse(self.destination.exists())

    def test_traversal_and_link_archives_are_rejected_before_extraction(self):
        for name, kind in (('../outside.json', tarfile.REGTYPE), ('latest.json', tarfile.SYMTYPE)):
            with self.subTest(name=name):
                archive = self.root / ('eod-state-' + VERSION + '.tar.gz')
                with tarfile.open(archive, 'w:gz') as tar:
                    member = tarfile.TarInfo(name); member.type = kind; member.linkname = '../outside.json'
                    tar.addfile(member, io.BytesIO(b''))
                receipt = {'schema_version': 1, 'archive': archive.name, 'size': archive.stat().st_size,
                           'sha256': checkpoint.sha256(archive)}
                with self.assertRaisesRegex(ValueError, 'Unsafe'):
                    checkpoint.restore(archive, receipt, self.destination)
                self.assertFalse(self.destination.exists())
                self.assertFalse((self.root / 'outside.json').exists())

    def test_existing_destination_and_checkout_output_are_never_replaced(self):
        receipt = self.pack(); self.destination.mkdir(); (self.destination / 'keep').write_text('keep')
        with self.assertRaisesRegex(ValueError, 'new directory'):
            self.restore(receipt)
        self.assertEqual((self.destination / 'keep').read_text(), 'keep')
        with self.assertRaisesRegex(ValueError, 'outside'):
            checkpoint.pack(self.store, checkpoint.ROOT / 'do-not-create')

    def test_db_date_mismatch_and_changed_export_checksum_block_checkpoint(self):
        with closing(sqlite3.connect(self.store / 'market_history.sqlite3')) as db:
            db.execute('UPDATE sessions SET session = ?', ('2000-01-03',)); db.commit()
        with self.assertRaisesRegex(ValueError, 'History and raw snapshot'):
            self.pack()
        with closing(sqlite3.connect(self.store / 'market_history.sqlite3')) as db:
            db.execute('UPDATE sessions SET session = ?', (DAY,)); db.commit()
        with patch.object(checkpoint, 'validate_exports', return_value={'files': {'changed.json': 'sha'}, 'eod_version': VERSION}):
            with self.assertRaisesRegex(ValueError, 'checksum'):
                checkpoint.pack(self.store, self.output)

    def test_allowlist_rejects_sensitive_and_ambiguous_names(self):
        for name in ('/latest.json', 'snapshots/../latest.json', './latest.json', 'latest.json/',
                     'C:/latest.json', 'calibration//prices/SPY.csv', '.env', '.git/config',
                     f'snapshots/{VERSION}/credentials.txt', 'snapshots/invalid/data.json'):
            with self.subTest(name=name): self.assertFalse(checkpoint.allowed(name))


class SiteTests(unittest.TestCase):
    def test_real_validated_release_produces_public_files_only(self):
        # This verifies the actual frontend and current genuine export, without a private store.
        with TemporaryDirectory() as temporary:
            root = Path(temporary); store = root / 'private'; release = store / 'daily-releases' / RELEASE
            data = release / 'data'; data.mkdir(parents=True)
            from scripts.run_daily_dashboard import validate_exports
            source = checkpoint.ROOT / 'data'
            day = read(source / 'market_overview.json')['meta']['as_of_date']
            audit = validate_exports(source, day)
            from scripts.run_daily_dashboard import EXPORTS
            names = {name + '.json' for name in (*EXPORTS, 'snapshot')}
            for name in ('fixed_screeners', 'martin_screeners'):
                names.update(f"screener_charts/{audit['eod_version']}/{row['symbol']}.json"
                             for row in read(source / (name + '.json'))['rows'])
            for name in names:
                target = data / name; target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((source / name).read_bytes())
            audit = validate_exports(data, day)
            write_output(store / 'daily-latest.json', {**audit, 'directory': 'daily-releases/' + RELEASE})
            (store / 'market_history.sqlite3').write_text('PRIVATE')
            (data / 'must-not-copy.txt').write_text('PRIVATE')
            output = root / 'site'; result = site.prepare(store, output)
            self.assertEqual(result['as_of_date'], day)
            actions_output = root / 'github-output'
            site.write_actions_outputs(actions_output, result)
            outputs = dict(line.split('=',1) for line in actions_output.read_text().splitlines())
            self.assertEqual(outputs['as_of_date'],read(output/'release.json')['as_of_date'])
            self.assertEqual(outputs['eod_version'],read(output/'release.json')['eod_version'])
            self.assertEqual(outputs['ready'],'true')
            self.assertTrue((output / 'index.html').is_file())
            self.assertTrue((output / 'assets/stock-screener.mjs').is_file())
            self.assertEqual(set(audit['files']), {p.relative_to(output / 'data').as_posix() for p in (output / 'data').rglob('*') if p.is_file()})
            self.assertFalse((output / 'market_history.sqlite3').exists())
            self.assertFalse((output / 'data/must-not-copy.txt').exists())
            self.assertFalse((output / 'scripts').exists())
            self.assertFalse((output / '.git').exists())
            write_output(data / 'unexpected-private.json', {'must': 'not be published'})
            audit = validate_exports(data, day)
            write_output(store / 'daily-latest.json', {**audit, 'directory': 'daily-releases/' + RELEASE})
            with self.assertRaisesRegex(ValueError, 'Unexpected files'):
                site.prepare(store, root / 'must-not-create')
            self.assertFalse((root / 'must-not-create').exists())
