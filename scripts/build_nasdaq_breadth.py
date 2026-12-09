"""Rebuild all Nasdaq indicators offline from a pinned store and explicit splits."""
import argparse
from contextlib import closing
import csv
import json
import math
from pathlib import Path
import sqlite3

import pandas as pd

if __package__:
    from .nasdaq_breadth import calculate, export
else:
    from nasdaq_breadth import calculate, export

CONFIG = Path(__file__).resolve().parents[1] / 'config/nasdaq_breadth.json'


def load_prices(store, split_file, split_start, split_end, config, manifest):
    day = manifest['as_of_date']
    if split_file is None:
        record = json.loads((store/'snapshots'/manifest['version']/'splits.json').read_text(encoding='utf8'))
        if record.get('complete') is not True:
            raise ValueError('Incomplete corporate-action coverage')
        split_start, split_end = record['start'], record['end']
        rows = [{'ticker':symbol, 'execution_date':execution, 'split_from':ratio, 'split_to':1}
                for symbol, events in record['events'].items() if symbol in config['symbols'] for execution, ratio in events]
    else:
        rows = list(csv.DictReader(Path(split_file).read_text(encoding='utf8').splitlines()))
    if split_end != day or config['source_as_of'] > day:
        raise ValueError('Split coverage or membership date differs from pinned day')
    events = {s: [] for s in config['symbols']}
    identities = set()
    for row in rows:
        symbol = row['ticker']
        if symbol not in events or not split_start <= row['execution_date'] <= split_end:
            raise ValueError('Split outside declared cohort/coverage')
        ratio = float(row['split_from']) / float(row['split_to'])
        if not 0 < ratio < float('inf'):
            raise ValueError('Invalid split ratio')
        identity = row.get('id') or (symbol, row['execution_date'], ratio)
        if identity not in identities:
            events[symbol].append((row['execution_date'], ratio)); identities.add(identity)
    with closing(sqlite3.connect((store/'market_history.sqlite3').as_uri()+'?mode=ro', uri=True)) as db:
        sessions = [r[0] for r in db.execute('SELECT session FROM sessions WHERE session<=? ORDER BY session', (day,))]
        if not sessions or sessions[-1] != day or sessions[0] < split_start:
            raise ValueError('Incomplete calendar or split coverage')
        columns = {}
        for symbol in config['symbols']:
            rows = db.execute('SELECT session,c FROM bars WHERE symbol=? AND session<=? ORDER BY session', (symbol, day))
            columns[symbol] = {date: close * math.prod(ratio for execution, ratio in events[symbol] if date < execution) for date, close in rows}
    return pd.DataFrame(columns, index=sessions)


def build(store, split_file=None, split_start=None, split_end=None, config_path=CONFIG):
    store = Path(store).resolve()
    with closing(sqlite3.connect(store/'run_lock.sqlite3',timeout=5)) as lock:
        lock.execute('BEGIN IMMEDIATE')
        manifest = json.loads((store/'latest.json').read_text(encoding='utf8'))
        config = json.loads(Path(config_path).read_text(encoding='utf8'))
        if split_file is None and (store/'calibration/prices/SPY.csv').is_file():
            if __package__:
                from .extend_calibration_archive import extend
                from .calibrate_market_history import load_history
            else:
                from extend_calibration_archive import extend
                from calibrate_market_history import load_history
            extend(store,manifest)
            _,_,result,coverage,books,_,historical_config,pinned,_=load_history(store,include_etfs=False)
            if pinned['version']!=manifest['version']:raise ValueError('Archive revision changed during breadth build')
            payload=export(result,coverage,historical_config,day=manifest['as_of_date'],version=manifest['version'])
            payload['meta']['historical_membership_reconstructed']=True
            payload['meta']['historical_membership_sources']=[{k:b[k] for k in ['year','source','sha256']} for b in books]
            return payload,result,coverage
        prices = load_prices(store, split_file, split_start, split_end, config, manifest)
    result, coverage = calculate(prices, config)
    return export(result, coverage, config, day=manifest['as_of_date'], version=manifest['version']), result, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--splits', type=Path, help='Migration only; new EOD revisions retain their split records')
    parser.add_argument('--split-start')
    parser.add_argument('--split-end')
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--history-output', type=Path)
    args = parser.parse_args()
    payload, history, coverage = build(args.store, args.splits, args.split_start, args.split_end, args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n', encoding='utf8')
    if args.history_output:
        args.history_output.parent.mkdir(parents=True, exist_ok=True)
        history.join(coverage.add_prefix('coverage_')).to_csv(args.history_output, index_label='date')
    print(json.dumps({'day':payload['meta']['as_of_date'], 'components':payload['n_components'], 'averages':payload['kma_now']}))


if __name__ == '__main__':
    main()
