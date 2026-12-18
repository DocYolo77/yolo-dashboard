"""Screen the pinned, split-adjusted EOD charts for two candle setups."""
from contextlib import closing
import math
import sqlite3

from scripts.build_eod_snapshot import SYMBOL
from scripts.build_fixed_screeners import read
from scripts.eod_checkpoint import inside

MIN_UNTOUCHED_SESSIONS = 5


def valid(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def candle(bar):
    return bar is not None and all(valid(bar.get(key)) for key in ('l', 'h', 'c')) and bar['l'] <= bar['c'] <= bar['h']


def ema_side(bar):
    """-1 means entirely below, 1 entirely above, 0 an inclusive touch."""
    if not candle(bar) or not valid(bar.get('ema10')):
        return None
    if bar['h'] < bar['ema10']:
        return -1
    if bar['l'] > bar['ema10']:
        return 1
    return 0


def setups(bars, sessions):
    if len(sessions) < 2:
        return None, None
    by_day = {bar['date']: bar for bar in bars}
    today, previous = by_day.get(sessions[-1]), by_day.get(sessions[-2])
    if not candle(today) or not candle(previous):
        return None, None
    inside_day = (dict(high=today['h'], low=today['l'], previous_high=previous['h'], previous_low=previous['l'])
                  if today['h'] < previous['h'] and today['l'] > previous['l'] else None)
    if ema_side(today) != 0:
        return inside_day, None
    streak = 0
    exact = False
    for day in reversed(sessions[:-1]):
        side = ema_side(by_day.get(day))
        if side is None or side == 0:
            exact = side == 0
            break
        streak += 1
    pullback = (dict(ema10=round(today['ema10'], 6), untouched_sessions=streak, exact_streak=exact,
                     direction='above' if ema_side(previous) == 1 else 'below')
                if streak >= MIN_UNTOUCHED_SESSIONS else None)
    return inside_day, pullback


def build(store, monitor, version, day):
    manifest = read(store / 'latest.json')
    if manifest['version'] != version or manifest['as_of_date'] != day:
        raise ValueError('Setup scanner and published revision disagree')
    source = read(inside(store, manifest['screener']))
    if source['as_of_date'] != day or monitor['meta']['eod_version'] != version:
        raise ValueError('Setup scanner inputs disagree on the trading session')
    stock_names = {row['symbol']: row.get('name') for row in source['rows']}
    etf_names = {symbol: group['name'] for group in monitor['groups']
                 for symbol in [group['primary'], *group['comparisons']]}
    candidates = {**{s: ('stock', name) for s, name in stock_names.items()},
                  **{s: ('etf', name) for s, name in etf_names.items()}}
    with closing(sqlite3.connect((store/'market_history.sqlite3').as_uri()+'?mode=ro', uri=True)) as db:
        sessions = [row[0] for row in db.execute('SELECT session FROM sessions WHERE session<=? ORDER BY session', (day,))]
    if not sessions or sessions[-1] != day:
        raise ValueError('Missing setup scanner trading session')
    results = {'inside_day': [], 'pullback': []}
    for symbol, (kind, name) in sorted(candidates.items()):
        if not SYMBOL.fullmatch(symbol):
            raise ValueError('Invalid setup ticker')
        path = inside(store, f'snapshots/{version}/charts/{symbol}.json')
        if not path.is_file() and kind == 'etf':
            path = inside(store, f'reference-charts/{version}/{symbol}.json')
        if not path.is_file():
            continue
        chart = read(path)
        bars = chart['bars']
        if chart['as_of_date'] != day or chart['symbol'] != symbol or not bars or bars[-1]['date'] != day:
            raise ValueError(f'Stale setup chart for {symbol}')
        inside_day, pullback = setups(bars, sessions)
        if inside_day is None and pullback is None:
            continue
        close = bars[-1]['c']
        row = dict(symbol=symbol, name=name or symbol, kind=kind, close=close,
                   daily_pct=round(100*(close/bars[-2]['c']-1), 4))
        if inside_day is not None:
            results['inside_day'].append({**row, **inside_day})
        if pullback is not None:
            results['pullback'].append({**row, 'high': bars[-1]['h'], 'low': bars[-1]['l'], **pullback})
    for rows in results.values():
        rows.sort(key=lambda row: (-row['daily_pct'], row['symbol']))
    return {'meta': {'as_of_date': day, 'eod_version': version,
                     'stock_universe': sum(kind == 'stock' for kind, _ in candidates.values()),
                     'etf_universe': len(etf_names), 'min_untouched_sessions': MIN_UNTOUCHED_SESSIONS}, **results}
