from scripts.build_relative_setups import fund_size, setups, stock_size


SESSIONS = ['2026-12-10', '2026-12-11', '2026-12-14', '2026-12-15', '2026-12-16', '2026-12-17', '2026-12-18']


def bars():
    return [dict(date=date, l=12, h=16, c=14, ema10=11) for date in SESSIONS]


def test_inside_day_requires_both_bounds_strictly_inside_previous_session():
    daily = bars()
    daily[-1].update(l=13, h=15)
    assert setups(daily, SESSIONS)[0] is True
    daily[-1]['h'] = 16
    assert setups(daily, SESSIONS)[0] is False


def test_first_touch_is_inclusive_and_needs_five_consecutive_sessions_without_a_touch():
    daily = bars()
    daily[0]['ema10'] = 12
    daily[-1]['ema10'] = 12
    assert setups(daily, SESSIONS)[1] == dict(ema10=12, untouched_sessions=5, exact_streak=True, direction='above')
    daily[1]['ema10'] = 14
    assert setups(daily, SESSIONS)[1] is None
    daily[1]['ema10'] = 11
    del daily[2]
    assert setups(daily, SESSIONS)[1] is None


def test_touch_can_come_from_below_and_a_longer_streak_can_be_a_lower_bound():
    daily = bars()
    for bar in daily:
        bar['ema10'] = 17
    daily[-1]['ema10'] = 16
    assert setups(daily, SESSIONS)[1] == dict(ema10=16, untouched_sessions=6, exact_streak=False, direction='below')


def test_market_cap_labels_estimates_uses_a_recent_cache_and_skips_stale_values():
    daily = bars()
    daily[-1]['c'] = 15
    recent = {'as_of_date': SESSIONS[-2], 'market_cap': 14_000_000}
    old = {'cached_at': '2026-10-12T11:00:00Z', 'market_cap': 9_000_000}
    cached = {**old, 'cached_at': '2026-12-11T11:00:00Z'}
    assert stock_size(daily, SESSIONS[-1], recent, cached) == (15_000_000, SESSIONS[-2], 'estimated')
    assert stock_size(daily, SESSIONS[-1], {}, cached) == (9_000_000, '2026-12-11', 'cached')
    assert stock_size(daily, SESSIONS[-1], {}, old) == (None, None, None)


def test_fund_assets_use_a_dated_observation_available_at_the_signal(tmp_path):
    per_fund = {'SPY': {'aum': 800_000_000_000, 'asOf': '2026-12-17'},
                'QQQ': {'aum': 400_000_000_000, 'asOf': '2026-12-19'}}
    assert fund_size(tmp_path, 'SPY', SESSIONS[-1], per_fund) == (800_000_000_000, '2026-12-17', 'aum')
    assert fund_size(tmp_path, 'QQQ', SESSIONS[-1], per_fund) == (None, None, None)
