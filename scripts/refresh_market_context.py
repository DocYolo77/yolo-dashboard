"""Refresh separately dated global context; never substitute the US EOD date."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import json
import io
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf
from scripts.build_data import TICKERS, calc_metrics, get_vix_zone


VIX_URL = 'https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv'


def vix_history(target):
    response = requests.get(VIX_URL, timeout=25)
    response.raise_for_status()
    rows = pd.read_csv(io.StringIO(response.text))
    days = pd.to_datetime(rows['DATE'], format='%m/%d/%Y', errors='raise')
    history = pd.DataFrame({'Close':pd.to_numeric(rows['CLOSE'], errors='raise').to_numpy()}, index=days)
    history = history.sort_index()
    history = history.loc[(history.index.date <= target) & (history.index.date >= target-timedelta(days=400))]
    if history.index.has_duplicates or history.empty or history.index[-1].date() != target:
        raise ValueError('Official VIX close is not available for the US session')
    if history.Close.isna().any() or not history.Close.gt(0).all():
        raise ValueError('Invalid official VIX history')
    return history


def refresh(day, *, us_session=None):
    target = date.fromisoformat(day)
    us_target = date.fromisoformat(us_session) if us_session else target
    if us_target > target:
        raise ValueError('US session cannot be later than the context date')
    tasks = [(cat, symbol, name) for cat, symbols in TICKERS.items() if cat != 'regime'
             for symbol, name in symbols.items()]

    def fetch(task):
        category, symbol, name = task
        try:
            cutoff = us_target if category == 'vix' else target
            source = 'Yahoo Finance'
            if category == 'vix':
                try:
                    history = vix_history(cutoff)
                    source = 'Cboe'
                except (ValueError, KeyError, requests.RequestException):
                    history = yf.Ticker(symbol).history(start=(cutoff-timedelta(days=400)).isoformat(),
                                                       end=(cutoff+timedelta(days=1)).isoformat(), auto_adjust=True)
            else:
                history = yf.Ticker(symbol).history(start=(cutoff-timedelta(days=400)).isoformat(),
                                                   end=(cutoff+timedelta(days=1)).isoformat(), auto_adjust=True)
            history = history.loc[[d.date() <= cutoff for d in history.index]]
            metrics = calc_metrics(history)
            if metrics is None:
                raise ValueError('No prices returned')
            last_day = history['Close'].dropna().index[-1].date().isoformat()
            closes = history['Close'].dropna()
            # The download includes extra warmup days; the label remains 52W.
            recent = closes.loc[[d.date() >= date.fromisoformat(last_day)-timedelta(weeks=52) for d in closes.index]]
            metrics['hi52w_pct'] = round(100*(closes.iloc[-1]/recent.max()-1), 2)
            year = closes.loc[[d.year == cutoff.year for d in closes.index]]
            metrics['ytd_pct'] = round(100*(closes.iloc[-1]/year.iloc[0]-1), 2) if len(year) else None
            metrics.update(symbol=symbol, name=name, as_of_date=last_day,
                           source=source, provisional=category != 'vix' and last_day == day)
            if category == 'vix':
                metrics['zone'] = get_vix_zone(metrics['price'])
            return category, metrics, None
        except Exception as error:
            return category, {'symbol':symbol, 'name':name, 'price':None, 'as_of_date':None,
                              'status':'unavailable', 'source':'Yahoo Finance'}, {'symbol': symbol, 'status': 'unavailable', 'error': type(error).__name__}

    result = {cat: [] for cat in TICKERS if cat != 'regime'}
    failures = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for category, metrics, failure in pool.map(fetch, tasks):
            if metrics:
                result[category].append(metrics)
            if failure:
                failures.append(failure)
    result['meta'] = {'updated_at': datetime.now(timezone.utc).isoformat(), 'requested_date': day,
                      'source': 'Yahoo Finance / Cboe', 'us_session': us_session, 'separate_market_timestamps': True,
                      'failures': failures}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date', required=True)
    parser.add_argument('--output', type=Path, default=Path('data/snapshot.json'))
    args = parser.parse_args()
    result = refresh(args.date)
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'rows': sum(len(result[c]) for c in TICKERS if c != 'regime'), 'failures': result['meta']['failures']}))
