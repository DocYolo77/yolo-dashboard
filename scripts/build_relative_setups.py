"""Screen the pinned, split-adjusted EOD charts for two candle setups."""
from contextlib import closing
from datetime import date
import json
import math
from pathlib import Path
import sqlite3
from urllib.request import Request, urlopen

from scripts.build_eod_snapshot import SYMBOL
from scripts.build_etf_narratives import load_book
from scripts.build_fixed_screeners import percentile_ranks, read
from scripts.build_martin_screeners import cap_for, finite
from scripts.eod_checkpoint import inside

MIN_UNTOUCHED_SESSIONS = 5
MAX_SIZE_AGE_DAYS = 45
MAX_FUND_ASSETS_AGE_DAYS = 120
REFERENCE_CACHE = Path(__file__).resolve().parents[1] / 'data/taxonomy/market_reference_cache.json'
FUND_ASSETS_URL = 'https://etfiq.com/data/aum.json'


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
        return False, None
    by_day = {bar['date']: bar for bar in bars}
    today, previous = by_day.get(sessions[-1]), by_day.get(sessions[-2])
    if not candle(today) or not candle(previous):
        return False, None
    inside_day = today['h'] < previous['h'] and today['l'] > previous['l']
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


def recent_date(reference, day, max_age=MAX_SIZE_AGE_DAYS):
    try:
        return 0 <= (date.fromisoformat(day) - date.fromisoformat(reference)).days <= max_age
    except (TypeError, ValueError):
        return False


def stock_size(bars, day, dated, cached):
    reference = dated.get('as_of_date')
    if recent_date(reference, day):
        latest = bars[-1]['c']
        earlier = next((bar['c'] for bar in reversed(bars) if bar['date'] == reference), None)
        cap = cap_for({'as_of_date': day, 'close': latest, '_closes': {reference: earlier}}, dated)
        if valid(cap):
            return (cap, reference, 'reported' if reference == day else 'estimated')
    # Older reference data specifies the retrieval date, not the underlying valuation date.
    fetched = str(cached.get('cached_at', ''))[:10]
    cap = cached.get('market_cap')
    if recent_date(fetched, day) and valid(cap):
        return (cap, fetched, 'cached')
    return (None, None, None)


def fetch_fund_assets():
    request = Request(FUND_ASSETS_URL, headers={'User-Agent': 'YOLO-Dashboard-local-research/1.0'})
    try:
        with urlopen(request, timeout=12) as response:
            data = json.load(response)
    except (OSError, ValueError):
        return {}
    funds = data.get('funds') if isinstance(data, dict) else None
    return {symbol.upper(): row for symbol, row in funds.items()} if isinstance(funds, dict) else {}


def fund_size(store, symbol, day, fund_assets):
    observations = []
    fund = fund_assets.get(symbol)
    if isinstance(fund, dict):
        observations.append((fund.get('aum'), fund.get('asOf')))
    try:
        record = load_book(store/'holdings-source', symbol, day)
    except (OSError, KeyError, TypeError, ValueError):
        record = None
    if record:
        book = record['book']
        observations.append((book.get('aum'), book.get('asOf')))
    usable = [(aum, reference, 'aum') for aum, reference in observations
              if valid(aum) and recent_date(reference, day, MAX_FUND_ASSETS_AGE_DAYS)]
    return max(usable, key=lambda row: row[1], default=(None, None, None))


def build(store, monitor, version, day, *, fund_assets=None):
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
    stock_returns = {row['symbol']: row.get('return_63d_pct') for row in source['rows'] if row['symbol'] not in etf_names}
    etf_returns = {symbol: monitor['products'][symbol]['returns_pct'].get('3m') for symbol in etf_names}
    ranks = {**percentile_ranks(stock_returns), **percentile_ranks(etf_returns)}
    weekly = {**{row['symbol']: row.get('return_5d_pct') for row in source['rows']},
              **{symbol: monitor['products'][symbol]['returns_pct'].get('1w') for symbol in etf_names}}
    reference = inside(store, 'martin-reference.json')
    dated_caps = read(reference)['records'] if reference.is_file() else {}
    cached_caps = read(REFERENCE_CACHE)['tickers'] if REFERENCE_CACHE.is_file() else {}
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
        if not inside_day and pullback is None:
            continue
        close = bars[-1]['c']
        size = (stock_size(bars, day, dated_caps.get(symbol, {}), cached_caps.get(symbol, {})) if kind == 'stock'
                else fund_size(store, symbol, day, fund_assets or {}))
        week = weekly.get(symbol)
        row = dict(symbol=symbol, name=name or symbol, kind=kind, close=close,
                   daily_pct=round(100*(close/bars[-2]['c']-1), 4),
                   weekly_pct=round(week, 4) if finite(week) else None, rs_rank=ranks.get(symbol),
                   size_usd=size[0], size_date=size[1], size_basis=size[2])
        if inside_day:
            results['inside_day'].append(row)
        if pullback is not None:
            results['pullback'].append({**row, **pullback})
    for rows in results.values():
        rows.sort(key=lambda row: (-row['daily_pct'], row['symbol']))
    return {'meta': {'as_of_date': day, 'eod_version': version,
                     'stock_universe': sum(kind == 'stock' for kind, _ in candidates.values()),
                     'etf_universe': len(etf_names), 'min_untouched_sessions': MIN_UNTOUCHED_SESSIONS}, **results}
