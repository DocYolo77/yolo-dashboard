"""Boundary checks for the user's common gates, EMA filters and fifth union."""
import unittest
from scripts.fixed_screener_rules import passes_common_rules, ema_proximity, with_ema_flags, combine_presets


class FixedRulesTests(unittest.TestCase):
    def setUp(self):
        self.row = {"symbol":"ACME", "as_of_date":"2026-11-19", "close":100,
                    "sma50":90, "sma200":80, "adtv20_usd":10_000_000,
                    "adr20":4.1, "atr_extension":4.99, "ema10":90, "ema20":91}

    def test_exact_thresholds(self):
        self.assertTrue(passes_common_rules(self.row))
        for field,value in (("close",90),("sma200",100),("adtv20_usd",9_999_999),("adr20",4),("atr_extension",5)):
            with self.subTest(field=field):
                self.assertFalse(passes_common_rules({**self.row,field:value}))

    def test_missing_or_invalid_required_input_never_passes(self):
        for field in ("close","sma50","sma200","adtv20_usd","adr20","atr_extension"):
            for value in (None,float('nan'),float('inf'),True,'100'):
                with self.subTest(field=field,value=value):
                    self.assertFalse(passes_common_rules({**self.row,field:value}))

    def test_ema_is_optional_for_common_results(self):
        enriched=with_ema_flags(self.row)
        self.assertFalse(enriched['near_either_ema'])
        self.assertTrue(passes_common_rules(enriched))
        enriched=with_ema_flags({**self.row,'ema10':None,'ema20':None})
        self.assertFalse(enriched['near_either_ema'])
        self.assertTrue(passes_common_rules(enriched))

    def test_ema_proximity_is_symmetric_and_inclusive(self):
        for close in (96,100,104):
            self.assertTrue(ema_proximity(close,100)['near'])
        for close in (95.999,104.001):
            self.assertFalse(ema_proximity(close,100)['near'])
        self.assertEqual(ema_proximity(96,100)['distance_pct'],-4)
        self.assertEqual(ema_proximity(100,None),{'distance_pct':None,'near':False})

    def test_union_deduplicates_and_retains_membership(self):
        b={**self.row,'symbol':'B'}
        result=combine_presets({'one':[self.row,self.row,b],'two':[self.row],'three':[],'four':[b]})
        self.assertEqual([r['symbol'] for r in result],['ACME','B'])
        self.assertEqual(result[0]['matched_presets'],['one','two'])
        self.assertEqual(result[1]['matched_presets'],['one','four'])
        self.assertEqual(combine_presets({}),[])

    def test_union_rejects_mixed_dates_and_conflicting_prices(self):
        for field,value in (('as_of_date','2026-11-18'),('close',101)):
            with self.assertRaisesRegex(ValueError,'Conflicting'):
                combine_presets({'one':[self.row],'two':[{**self.row,field:value}]})


if __name__=='__main__':
    unittest.main()
