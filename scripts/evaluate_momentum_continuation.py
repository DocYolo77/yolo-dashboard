"""Exploratory continuation audit; never alters production scores or settings.

Uses existing score buckets and archived, dated Nasdaq membership. This is a
descriptive study of a Nasdaq leader proxy, not a backtest of the full screener.
All daily observations overlap; their counts are not independent trade counts.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .calibrate_market_history import load_history
    from .nasdaq_membership import mask, symbols
else:
    from calibrate_market_history import load_history
    from nasdaq_membership import mask, symbols


def summarize(frame, columns):
    result = {}
    for column in columns:
        values = frame[column].dropna()
        result[column] = {
            'days': len(values),
            'mean_pct': round(float(values.mean()), 3) if len(values) else None,
            'median_pct': round(float(values.median()), 3) if len(values) else None,
            'positive_days_pct': round(float(100 * values.gt(0).mean()), 2) if len(values) else None,
        }
    return result


def evaluate(store, output):
    prices, data, breadth, coverage, books, groups, cfg, manifest, checks = load_history(store)
    source = store / 'calibration/reports/multi-year-20261128.csv'
    scores = pd.read_csv(source, index_col='date')
    score_meta = json.loads(source.with_suffix('.json').read_text(encoding='utf8'))
    if (scores.index[-1] != manifest['as_of_date']
            or score_meta['eod_version'] != manifest['version']):
        raise ValueError('Score and price dates differ')
    scores = scores.reindex(prices.index)
    opens = pd.DataFrame({symbol: bars.o for symbol, bars in data.items()}, index=prices.index)
    members = mask(books, prices.index, symbols(books)).reindex(columns=prices.columns, fill_value=False)
    past_return = prices.div(prices.shift(21)).sub(1)
    ranks = past_return.where(members).rank(axis=1, pct=True, method='average') * 100
    selected = (members & ranks.gt(85)
                & past_return.gt(past_return.SPY, axis=0)
                & prices.gt(prices.rolling(50).mean())
                & prices.gt(prices.rolling(200).mean()))
    counts = selected.sum(axis=1)
    frame = scores[['qqq_health', 'market_regime']].copy()
    frame['leader_count'] = counts
    missing_forward = {}
    for horizon in (5, 21, 63):
        forward = prices.shift(-horizon).div(opens.shift(-1)).sub(1) * 100
        complete = forward.notna().where(selected, True).all(axis=1) & counts.gt(0)
        frame[f'qqq_{horizon}'] = forward.QQQ
        frame[f'leaders_{horizon}'] = forward.where(selected).mean(axis=1).where(complete)
        frame[f'leaders_excess_spy_{horizon}'] = frame[f'leaders_{horizon}'] - forward.SPY
        frame[f'leaders_positive_share_{horizon}'] = (100 * forward.gt(0).where(selected).mean(axis=1)).where(complete)
        lows = pd.concat([data['QQQ'].l.reindex(prices.index).shift(-offset)
                          for offset in range(1, horizon + 1)], axis=1)
        frame[f'qqq_adverse_{horizon}'] = (100 * (lows.min(axis=1) / opens.QQQ.shift(-1) - 1)).where(lows.notna().all(axis=1))
        missing_forward[str(horizon)] = int((selected & forward.isna()
            & forward.SPY.notna().to_numpy()[:, None]).loc[prices.index >= '2023-01-01'].sum().sum())
    frame = frame.loc[frame.index >= '2023-01-01'].copy()
    frame['health_bucket'] = pd.cut(frame.qqq_health, [-np.inf, 40, 55, 70, np.inf],
        right=False, labels=['below_40', '40_to_55', '55_to_70', '70_or_more']).astype('string')
    frame['regime_bucket'] = pd.cut(frame.market_regime, [-np.inf, 30, 45, 65, 80, np.inf],
        right=False, labels=['below_30', '30_to_45', '45_to_65', '65_to_80', '80_or_more']).astype('string')
    # Missing/uncertain scores are never placed in the lowest state bucket.
    if frame.loc[frame.qqq_health.isna(), 'health_bucket'].notna().any():
        raise AssertionError('Missing scores were classified')
    columns = [f'{target}_{h}' for h in (5, 21, 63)
               for target in ('qqq', 'qqq_adverse', 'leaders', 'leaders_excess_spy', 'leaders_positive_share')]
    result = {
        'status': 'exploratory_descriptive_not_untouched_validation',
        'as_of_date': manifest['as_of_date'],
        'eod_version': manifest['version'],
        'score_input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'decision': 'after session t close; entry t+1 open; exit t+h close',
        'leader_definition': 'historical Nasdaq members; 21-session return rank >85 within eligible-price membership; return >SPY; close >SMA50 and SMA200',
        'caveats': ['Not the full-US four-window screener; no ADR/liquidity screen.',
                    'Split-adjusted price returns, not total returns; no transaction costs.',
                    'Overlapping daily cohorts are not independent trades.',
                    'Previously examined years 2023-2026; no new out-of-sample claim.',
                    'Whole cohort-day excluded if any selected forward stock price is missing.',
                    'States are existing thresholds, not selected from these outcomes.',
                    'Current score history requires the configured ETF set; earlier ETF selection is retrospective.'],
        'missing_selected_forward_prices_excluding_unlabelled_tail': missing_forward,
        'all': summarize(frame, columns),
        'baselines_on_known_score_dates': {score: summarize(frame.loc[frame[score].notna()], columns)
                                          for score in ('qqq_health', 'market_regime')},
        'label_dates_21': {score: [str(frame.loc[frame[score].notna() & frame.qqq_21.notna()].index.min()),
                                   str(frame.loc[frame[score].notna() & frame.qqq_21.notna()].index.max())]
                           for score in ('qqq_health', 'market_regime')},
        'by_health': {str(key): summarize(sub, columns) for key, sub in frame.groupby('health_bucket', observed=True)},
        'by_regime': {str(key): summarize(sub, columns) for key, sub in frame.groupby('regime_bucket', observed=True)},
        'by_year_health': {str(year): {str(key): summarize(sub, columns) for key, sub in part.groupby('health_bucket', observed=True)}
                           for year, part in frame.groupby(frame.index.str[:4])},
        'leader_count': {'min': int(frame.leader_count.min()), 'max': int(frame.leader_count.max()),
                         'mean': round(float(frame.leader_count.mean()), 2)},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output.with_suffix('.csv'), index_label='date')
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    display = {'all': result['all'], 'by_health': result['by_health'], 'by_regime': result['by_regime']}
    compact = {group: {state: {key: value for key, value in values.items() if key.endswith('_21')}
                       for state, values in states.items()}
               for group, states in display.items() if group != 'all'}
    print(json.dumps({'all_21': {k: v for k, v in result['all'].items() if k.endswith('_21')},
                      **compact, 'missing': missing_forward}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.store, args.output)
