import json
from pathlib import Path
import unittest

import pandas as pd

from scripts.nasdaq_breadth import calculate, export, participation, contiguous_ema
from scripts.build_market_overview import validate_active_breadth
from scripts.build_dashboard_states import calc_high_low_score


class NasdaqBreadthTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((Path(__file__).resolve().parents[1]/'config/nasdaq_breadth.json').read_text())
        self.config.update(symbols=['A','B'], minimum_coverage=1)
        self.prices = pd.DataFrame({'A':[100+i*.1+(i%7) for i in range(460)],
                                    'B':[200-i*.1+(i%11) for i in range(460)]},
                                   index=pd.bdate_range('2025-01-01', periods=460).strftime('%Y-%m-%d'))

    def test_missing_final_quotes_are_unavailable_not_zero(self):
        self.prices.iloc[-1] = float('nan')
        result, coverage = calculate(self.prices, self.config)
        for key in ['ema10','ema21','sma50','sma200','advances','declines','new_highs','new_lows','mco']:
            self.assertTrue(pd.isna(result[key].iloc[-1]), key)
        with self.assertRaisesRegex(ValueError, 'terminal Nasdaq coverage'):
            export(result,coverage,self.config,day=self.prices.index[-1],version='test')

    def test_genuine_zero_with_full_quotes_is_preserved(self):
        self.prices = self.prices.apply(lambda s: 1000-pd.Series(range(len(s)),index=s.index))
        result, coverage = calculate(self.prices,self.config)
        for key in ['ema10','ema21','sma50','sma200']:
            self.assertEqual(result[key].iloc[-1],0)
            self.assertEqual(coverage[key].iloc[-1],2)
        self.assertEqual(result.new_lows.iloc[-1],2)

    def test_denominator_uses_valid_comparisons_and_exposes_coverage(self):
        p=pd.DataFrame({'A':[10.],'B':[None],'C':[5.]})
        ma=pd.DataFrame({'A':[9.],'B':[8.],'C':[6.]})
        values,counts=participation(p,ma,.6)
        self.assertEqual(values.iloc[0],50)
        self.assertEqual(counts.iloc[0],2)
        self.assertTrue(pd.isna(participation(p,ma,1)[0].iloc[0]))

    def test_ema_restarts_after_missing_quotes_and_warms_up_again(self):
        values=pd.Series([100.,101.,float('nan'),10.,11.,12.])
        actual=contiguous_ema(values,2,2)
        self.assertTrue(pd.isna(actual.iloc[3]))
        self.assertAlmostEqual(actual.iloc[4],10+2/3)

    def test_sma200_warmup_does_not_count_short_history_as_below(self):
        self.prices.loc[self.prices.index[:-102],'B']=float('nan')
        result,coverage=calculate(self.prices,self.config)
        self.assertEqual(coverage.sma200.iloc[-1],1)
        self.assertTrue(pd.isna(result.sma200.iloc[-1]))

    def test_recalculation_at_past_date_does_not_read_future_prices(self):
        before,_=calculate(self.prices.iloc[:-20],self.config)
        after,_=calculate(self.prices,self.config)
        pd.testing.assert_frame_equal(before,after.loc[before.index])

    def test_new_member_has_no_vote_before_its_effective_date(self):
        membership=pd.DataFrame(True,index=self.prices.index,columns=self.prices.columns)
        membership.loc[membership.index[:-10],'B']=False
        result,coverage=calculate(self.prices,self.config,membership)
        self.assertEqual(coverage.configured.iloc[-11],1)
        self.assertEqual(coverage.configured.iloc[-1],2)
        # Its pre-inclusion price history can initialize its MA; its inclusion
        # never changes earlier daily breadth or its denominators.
        prior,_=calculate(self.prices[['A']],self.config)
        pd.testing.assert_series_equal(result.sma50.iloc[:-10],prior.sma50.iloc[:-10])

    def test_high_low_rank_uses_each_sessions_own_observed_population(self):
        self.assertEqual(calc_high_low_score([20]*10,100,120,[20]*9+[100]),10)
        self.assertIsNone(calc_high_low_score([20]*10,100,120,[20]*9+[0]))

    def test_export_carries_iso_sessions_source_and_indicator_coverage(self):
        result,coverage=calculate(self.prices,self.config)
        payload=export(result,coverage,self.config,day=self.prices.index[-1],version='test')
        self.assertEqual(payload['meta']['eod_version'],'test')
        self.assertEqual(payload['kma_dates'][-1],self.prices.index[-1])
        self.assertEqual(payload['coverage_now']['sma200'],2)
        self.assertEqual(len(payload['mco_history']),120)
        self.assertEqual(payload['mco_history'][-1],payload['mco'])
        json.dumps(payload,allow_nan=False)
        validate_active_breadth(payload,self.prices.index[-1],'test')
        payload['coverage_now']['sma200']=0
        with self.assertRaisesRegex(ValueError,'coverage for sma200'):
            validate_active_breadth(payload,self.prices.index[-1],'test')


if __name__=='__main__':unittest.main()
