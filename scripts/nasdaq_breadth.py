"""Dated, coverage-aware Nasdaq breadth. Missing quotes never vote 'below'."""
import math

import pandas as pd


MOVING_AVERAGES = {'sma5': ('sma', 5), 'ema10': ('ema', 10),
                   'sma20': ('sma', 20), 'ema21': ('ema', 21),
                   'sma50': ('sma', 50), 'sma200': ('sma', 200)}


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def participation(prices, averages, minimum_coverage, population=None):
    valid = prices.notna() & averages.notna()
    denominator = valid.sum(axis=1)
    numerator = ((prices > averages) & valid).sum(axis=1)
    required = math.ceil(len(prices.columns)*minimum_coverage) if population is None else population.mul(minimum_coverage).map(math.ceil)
    enough = denominator.ge(required) & denominator.gt(0)
    return (100 * numerator / denominator.replace(0, float('nan'))).where(enough), denominator


def contiguous_ema(series, span, minimum=1):
    """A quote gap restarts initialization rather than bridging unknown prices."""
    groups=series.isna().cumsum()
    valid=series.dropna()
    return valid.groupby(groups.loc[valid.index],group_keys=False).transform(
        lambda part:part.ewm(span=span,adjust=False,min_periods=minimum).mean()).reindex(series.index)


def calculate(prices, config, membership=None):
    """Use explicit per-session membership and calendar; never fill quotes."""
    if not isinstance(prices, pd.DataFrame) or prices.empty or prices.columns.duplicated().any():
        raise ValueError('Breadth requires unique, dated constituent columns')
    if not prices.index.is_unique or not prices.index.is_monotonic_increasing:
        raise ValueError('Breadth sessions must be ordered and unique')
    prices = prices.astype(float)
    prices = prices.where(prices.gt(0) & prices.lt(float('inf')))
    minimum = config['minimum_coverage']
    if not 0 < minimum <= 1:
        raise ValueError('Invalid breadth minimum coverage')
    if membership is None:
        membership=pd.DataFrame(True,index=prices.index,columns=prices.columns)
    if (not membership.index.equals(prices.index) or not membership.columns.equals(prices.columns)
            or membership.isna().any().any()):
        raise ValueError('Membership must align exactly with dated price observations')
    membership=membership.astype(bool)
    population=membership.sum(axis=1)
    if population.le(0).any():raise ValueError('Empty historical Nasdaq membership')
    required=population.mul(minimum).map(math.ceil)
    observed=prices.where(membership)
    result = pd.DataFrame(index=prices.index)
    coverage = pd.DataFrame(index=prices.index)
    for key, (kind, window) in MOVING_AVERAGES.items():
        if kind == 'sma':
            average = prices.rolling(window, min_periods=window).mean()
        else:
            # Require a complete recent window as well as an initialized EMA.
            average = prices.apply(lambda series:contiguous_ema(series,window,window))
            average = average.where(prices.rolling(window).count().eq(window))
        result[key], coverage[key] = participation(observed, average.where(membership), minimum, population)
    change = prices.diff().where(prices.notna() & prices.shift().notna() & membership)
    pair_count = change.notna().sum(axis=1)
    result['advances'] = change.gt(0).sum(axis=1).where(pair_count.ge(required))
    result['declines'] = change.lt(0).sum(axis=1).where(pair_count.ge(required))
    total = result.advances + result.declines
    # All valid quotes unchanged is a genuine zero, missing quotes are not.
    rana = (1000 * (result.advances - result.declines) / total.where(total.ne(0), 1))
    result['mco'] = contiguous_ema(rana,19) - contiguous_ema(rana,39)
    result['mco'] = result.mco.where(rana.notna())
    result['summation'] = result.mco.cumsum()
    valid_sum = result.summation.dropna()
    if len(valid_sum) > 40:
        result['summation'] -= valid_sum.iloc[40]
    for raw, key in [('mco', 'mco_zscore'), ('summation', 'summation_zscore')]:
        rolling = result[raw].rolling(config['zscore_window'], min_periods=config['zscore_min_periods'])
        result[key] = (result[raw] - rolling.mean()) / rolling.std().replace(0, float('nan'))
    result['summation_zscore_sma10'] = result.summation_zscore.rolling(10).mean()
    result['summation_ema5'] = result.summation.ewm(span=5, adjust=False).mean().where(result.summation.notna())
    result['summation_ema10'] = result.summation.ewm(span=10, adjust=False).mean().where(result.summation.notna())
    window = config['high_low_sessions']
    high, low = prices.rolling(window).max(), prices.rolling(window).min()
    valid_hl = prices.notna() & high.notna() & low.notna() & membership
    hl_count = valid_hl.sum(axis=1)
    result['new_highs'] = (prices.ge(high) & valid_hl).sum(axis=1).where(hl_count.ge(required))
    result['new_lows'] = (prices.le(low) & valid_hl).sum(axis=1).where(hl_count.ge(required))
    result['hl_osc'] = result.new_highs - result.new_lows
    coverage['quotes'] = observed.notna().sum(axis=1)
    coverage['configured'] = population
    coverage['advance_decline'] = pair_count
    coverage['high_low'] = hl_count
    return result, coverage


def export(result, coverage, config, *, day, version, source='Massive EOD'):
    """Reject an incomplete terminal session or gaps in displayed breadth."""
    if str(result.index[-1])[:10] != day:
        raise ValueError('Breadth terminal session differs from pinned EOD day')
    tail = result.tail(config['history_days'])
    needed = [*MOVING_AVERAGES, 'mco', 'mco_zscore', 'summation', 'summation_zscore',
              'summation_zscore_sma10', 'hl_osc', 'new_highs', 'new_lows']
    if any(not finite(float(result[key].iloc[-1])) for key in needed):
        raise ValueError('Insufficient terminal Nasdaq coverage or indicator warmup')
    stable=result.tail(max(config['history_days'],config['zscore_window']))
    if stable[['mco', 'hl_osc', 'ema10', 'ema21', 'sma50']].isna().any().any():
        raise ValueError('Incomplete Nasdaq observations in displayed history')
    labels = [str(d)[:10] for d in tail.index]
    def values(key, digits=2):
        return [round(float(v), digits) if pd.notna(v) and math.isfinite(v) else None for v in tail[key]]
    payload = {key: round(float(result[key].iloc[-1]), 2) for key in needed if key not in MOVING_AVERAGES}
    payload.update({key: round(float(result[key].iloc[-1]), 2) for key in ['summation_ema5', 'summation_ema10']})
    for key in ['new_highs', 'new_lows', 'hl_osc']:
        payload[key] = int(payload[key])
    payload['kma_now'] = {key: round(float(result[key].iloc[-1]), 1) for key in MOVING_AVERAGES}
    payload['kma_history'] = {key: values(key, 1) for key in MOVING_AVERAGES}
    for key in ['mco', 'mco_zscore', 'summation', 'summation_zscore', 'summation_zscore_sma10',
                'summation_ema5', 'summation_ema10', 'hl_osc']:
        payload['hl_history' if key == 'hl_osc' else key + '_history'] = values(key)
    payload.update({key: labels for key in ['kma_dates', 'mco_zscore_dates', 'summation_zscore_dates', 'hl_dates']})
    payload['pct_above_sma20_ndx'] = payload['kma_now']['sma20']
    payload['pct_above_sma20_ndx_history'] = payload['kma_history']['sma20']
    payload['hl_component_history'] = [int(v) for v in coverage.high_low.tail(len(tail))]
    payload['n_components'] = int(coverage.quotes.iloc[-1])
    payload['meta'] = {'as_of_date': day, 'eod_version': version, 'source': source,
                       'methodology_id': config['methodology_id'], 'source_url': config['source_url'],
                       'membership_as_of': config['source_as_of'], 'membership_basis': config['membership_basis'],
                       'configured_components': len(config['symbols']), 'minimum_coverage': config['minimum_coverage'],
                       'high_low_sessions': config['high_low_sessions'], 'price_basis': 'split_adjusted_close',
                       'history_sessions': len(result), 'start_date': str(result.index[0])[:10]}
    payload['coverage_now'] = {key: int(coverage[key].iloc[-1]) for key in coverage}
    return payload
