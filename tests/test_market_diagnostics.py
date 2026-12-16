from copy import deepcopy
import json
from pathlib import Path
import unittest
from scripts.market_diagnostics import regime_state,trend,delta,CONFIG


class MarketDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads(CONFIG.read_text(encoding='utf8'))
        self.spy={'state':'uptrend','drawdown_63_pct':0,'return_5_pct':1}
        self.nasdaq={'sma50_pct':70,'delta_5_pp':6,'delta_20_pp':12}
        self.sectors={'above_sma50_pct':80}

    def test_broad_trend_and_narrowing_leadership_are_distinct(self):
        self.assertEqual(regime_state(self.spy,self.nasdaq,self.sectors,self.config)['state'],'broad_uptrend')
        self.nasdaq['delta_5_pp']=-7
        self.assertEqual(regime_state(self.spy,self.nasdaq,self.sectors,self.config)['state'],'selective_leadership')

    def test_recovery_after_drawdown_is_not_treated_as_confirmed_uptrend(self):
        self.spy.update(state='downtrend',drawdown_63_pct=-15,return_5_pct=4)
        self.nasdaq.update(sma50_pct=30,delta_5_pp=10,delta_20_pp=-20)
        self.assertEqual(regime_state(self.spy,self.nasdaq,self.sectors,self.config)['state'],'early_recovery')
        self.spy['return_5_pct']=-2
        self.assertEqual(regime_state(self.spy,self.nasdaq,self.sectors,self.config)['state'],'stress')

    def test_missing_participation_is_unknown_not_risk_off(self):
        self.nasdaq['sma50_pct']=None
        self.assertEqual(regime_state(self.spy,self.nasdaq,self.sectors,self.config)['state'],'unavailable')
        self.assertIsNone(delta([40,None],1));self.assertEqual(delta([40,0],1),-40)

    def test_direction_uses_ma_slope_and_rejects_future_candles(self):
        bars=[{'date':f'2026-10-{i+1:02}','c':150,'ema10':100,'ema20':100,'sma50':90+i,'sma200':90+i} for i in range(25)]
        chart={'as_of_date':bars[-1]['date'],'bars':bars}
        self.assertEqual(trend(chart,chart['as_of_date'])['state'],'uptrend')
        bars.append({'date':'2026-10-26','c':200})
        with self.assertRaisesRegex(ValueError,'stale or unordered'):trend(chart,chart['as_of_date'])

    def test_public_diagnostics_share_one_revision_and_do_not_claim_forecast_validity(self):
        root=Path(__file__).resolve().parents[1]/'data'
        d=json.loads((root/'market_diagnostics.json').read_text(encoding='utf8'))
        o=json.loads((root/'market_overview.json').read_text(encoding='utf8'))
        self.assertEqual(d,o['diagnostics'])
        self.assertEqual(d['meta']['eod_version'],o['meta']['eod_version'])
        self.assertFalse(d['meta']['predictive_validity_established'])
        self.assertEqual(d['sectors']['total'],11)
        self.assertIn(d['momentum']['status'],('collecting_history','ready','no_hits','incomplete_prices'))

    def test_all_products_once_with_historical_coverage(self):
        from scripts.market_diagnostics import etf_breadth
        groups=[dict(primary='A',comparisons=['B']),dict(primary='C',comparisons=['A'])]
        def chart(symbol):
            return dict(symbol=symbol,as_of_date='2',bars=[
                dict(date='1',c=2,sma50=None if symbol=='B' else 1),
                dict(date='2',c=2,sma50=1 if symbol=='B' else 2)])
        result=etf_breadth(groups,chart,['1','2'],'2')
        self.assertEqual(result['symbols'],['A','B','C'])
        self.assertEqual(result['eligible_history'],[2,3])
        self.assertEqual(result['history'],[100,33.33])
    def test_all_five_curves_with_young_etf(self):
        from scripts.market_diagnostics import etf_breadth
        def chart(symbol):
            return dict(symbol=symbol,as_of_date=220,bars=[
                dict(date=i,c=i,ema10=i-1,sma50=i-1 if i>=50 else None,sma200=i-1 if i>=200 else None)
                for i in range(1,221)])
        result=etf_breadth([dict(primary='A',comparisons=['B'])],chart,list(range(1,221)),220)
        self.assertEqual(len(result['averages']),5)
        for series in result['averages'].values():
            self.assertEqual(len(series),120)
            self.assertEqual(series[-1],100)
        self.assertIsNone(result['averages']['sma200'][0])
