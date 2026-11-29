"""Import a complete, dated Massive connector capture through the canonical builder.

CSV captures and their checksum manifest stay in the private store. No credentials
are read and no alternate indicator formulas are used by this import path.
"""
import argparse
import csv
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from scripts import build_eod_snapshot as eod


class CapturedMassive:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.manifest = json.loads((self.directory / 'manifest.json').read_text(encoding='utf-8'))
        if self.manifest.get('schema_version') != 1 or self.manifest.get('bars_adjusted') is not False or self.manifest.get('include_otc') is not False:
            raise eod.DataError('Capture must contain unadjusted non-OTC daily bars')
        self.target = self.manifest['as_of_date']
        if not self.manifest['universe']['complete'] or not self.manifest['splits']['complete']:
            raise eod.DataError('Capture pagination is incomplete')
        if self.manifest['universe']['date'] != self.target:
            raise eod.DataError('Ticker reference date differs from target')
        self.bar_files = {item['date']: item for item in self.manifest['bars']}
        if len(self.bar_files) != len(self.manifest['bars']):
            raise eod.DataError('Duplicate captured session')

    def rows(self, item):
        path = (self.directory / item['file']).resolve()
        if path.parent != self.directory:
            raise eod.DataError('Capture file outside capture directory')
        content = path.read_bytes()
        if sha256(content).hexdigest() != item['sha256']:
            raise eod.DataError('Capture checksum mismatch')
        with path.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != item['rows']:
            raise eod.DataError('Capture row count mismatch')
        return rows

    def bars(self, session):
        if session not in self.bar_files:
            raise eod.DataError('Required session was not captured: ' + session)
        rows = self.rows(self.bar_files[session])
        for row in rows:
            stamp = datetime.fromtimestamp(float(row.pop('t_2')) / 1000, timezone.utc)
            if stamp.astimezone(ZoneInfo('America/New_York')).date().isoformat() != session:
                raise eod.DataError('Bar timestamp differs from captured session')
            for key in ('o', 'h', 'l', 'c', 'v', 'vw'):
                row[key] = float(row[key]) if row[key] else None
        return {'status': 'OK', 'resultsCount': len(rows), 'results': rows}

    def universe(self, session):
        if session != self.target:
            raise eod.DataError('Ticker reference requested for wrong date')
        pages = self.manifest['universe']['pages']
        if not pages or any(not p['next'] for p in pages[:-1]) or pages[-1]['next']:
            raise eod.DataError('Incomplete ticker page chain')
        result, seen = {}, set()
        for page in pages:
            for row in self.rows(page):
                symbol = row['ticker']
                if symbol in seen:
                    raise eod.DataError('Duplicate ticker reference')
                seen.add(symbol)
                if row['active'].lower() not in ('true', '1'):
                    raise eod.DataError('Inactive ticker in active reference capture')
                if row['type'] in eod.STOCK_TYPES and eod.SYMBOL.fullmatch(symbol):
                    result[symbol] = row
        return result

    def splits(self, start, end):
        capture = self.manifest['splits']
        if (start, end) != (capture['start'], capture['end']):
            raise eod.DataError('Split coverage does not match required history')
        for page in capture['pages']:
            for row in self.rows(page):
                for key in ('split_from', 'split_to'):
                    row[key] = float(row[key])
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--capture', type=Path, required=True)
    args = parser.parse_args()
    source = CapturedMassive(args.capture)
    import exchange_calendars
    calendar = exchange_calendars.get_calendar('XNYS')
    start = (date.fromisoformat(source.target) - timedelta(days=800)).isoformat()
    sessions = [s.date().isoformat() for s in calendar.sessions_in_range(start, source.target)[-eod.HISTORY:]]
    if len(sessions) != eod.HISTORY:
        raise eod.DataError('Insufficient trading calendar history')
    result = eod.build(args.store, source, sessions)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
