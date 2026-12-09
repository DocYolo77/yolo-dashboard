"""Legacy Yahoo adapter using the same missing-data-safe breadth engine."""
import json
from pathlib import Path

import pandas as pd

if __package__:
    from .nasdaq_breadth import calculate, export
    from .build_nasdaq_breadth import CONFIG
else:
    from nasdaq_breadth import calculate, export
    from build_nasdaq_breadth import CONFIG


def fetch(download):
    config = json.loads(CONFIG.read_text(encoding='utf8'))
    frames = []
    symbols = config['symbols']
    for offset in range(0, len(symbols), 50):
        batch = symbols[offset:offset+50]
        raw = download(batch, period='2y', progress=False, threads=True, auto_adjust=True)
        if raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            level = next((i for i in range(raw.columns.nlevels) if 'Close' in raw.columns.get_level_values(i)), None)
            if level is None:
                continue
            close = raw.xs('Close', level=level, axis=1)
        elif len(batch) == 1 and 'Close' in raw.columns:
            close = raw[['Close']].rename(columns={'Close': batch[0]})
        else:
            raise ValueError('Ambiguous Yahoo constituent quote layout')
        frames.append(close)
    if not frames:
        raise ValueError('No Nasdaq constituent quotes returned')
    prices = pd.concat(frames, axis=1)
    if prices.columns.duplicated().any():
        raise ValueError('Duplicate Nasdaq quote columns')
    prices = prices.reindex(columns=symbols).sort_index()
    prices.index = prices.index.strftime('%Y-%m-%d')
    result, coverage = calculate(prices, config)
    return export(result, coverage, config, day=prices.index[-1], version=None, source='Yahoo Finance adjusted closes')
