from scripts.build_relative_setups import setups


SESSIONS = ['2026-12-10', '2026-12-11', '2026-12-14', '2026-12-15', '2026-12-16', '2026-12-17', '2026-12-18']


def bars():
    return [dict(date=date, l=12, h=16, c=14, ema10=11) for date in SESSIONS]


def test_inside_day_requires_both_bounds_strictly_inside_previous_session():
    daily = bars()
    daily[-1].update(l=13, h=15)
    assert setups(daily, SESSIONS)[0] == dict(high=15, low=13, previous_high=16, previous_low=12)
    daily[-1]['h'] = 16
    assert setups(daily, SESSIONS)[0] is None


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
