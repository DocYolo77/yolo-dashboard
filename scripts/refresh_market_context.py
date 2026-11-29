"""Refresh separately dated global context; never substitute the US EOD date."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path

import yfinance as yf
from scripts.build_data import TICKERS, calc_metrics, get_vix_zone


def refresh(day):
    target = date.fromisoformat(day)
    tasks = [(cat, symbol, name) for cat, symbols in TICKERS.items() if cat != 'regime'
             for symbol, name in symbols.items()]

    def fetch(task):
        category, symbol, name = task
        try:
            history = yf.Ticker(symbol).history(start=(target-timedelta(days=400)).isoformat(),
                                               end=(target+timedelta(days=1)).isoformat(), auto_adjust=True)
            history = history.loc[[d.date() <= target for d in history.index]]
            metrics = calc_metrics(history)
            if metrics is None:
                raise ValueError('No prices returned')
            last_day = history['Close'].dropna().index[-1].date().isoformat()
            closes = history['Close'].dropna()
            # The download includes extra warmup days; the label remains 52W.
            recent = closes.loc[[d.date() >= date.fromisoformat(last_day)-timedelta(weeks=52) for d in closes.index]]
            metrics['hi52w_pct'] = round(100*(closes.iloc[-1]/recent.max()-1), 2)
            year = closes.loc[[d.year == target.year for d in closes.index]]
            metrics['ytd_pct'] = round(100*(closes.iloc[-1]/year.iloc[0]-1), 2) if len(year) else None
            metrics.update(symbol=symbol, name=name, as_of_date=last_day,
                           source='Yahoo Finance', provisional=last_day == day)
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
                      'source': 'Yahoo Finance', 'separate_market_timestamps': True,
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
