import json
from pathlib import Path
import unittest
from scripts.etf_market_regime import build_inputs
from scripts.build_etf_narratives import apply_regime

ROOT=Path(__file__).resolve().parents[1]

class EtfRegimeTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((ROOT/'config/market_regime_etf.json').read_text(encoding='utf8'))
        self.config.pop('theme_symbols')
        self.groups=[{'primary':s,'category':'theme'} for s in ('A','B')]+[{'primary':s,'category':'market'} for s in ('M','N')]
        self.latest={'A':{'c':100,'ema10':90,'ema20':90,'sma50':90},'B':{'c':100,'ema10':110,'ema20':110,'sma50':110}}
        self.products={'M':{'returns_pct':{'1w':2,'1m':-2,'3m':2}},'N':{'returns_pct':{'1w':-2,'1m':2,'3m':2}}}

    def test_breadth_uses_only_theme_etfs_and_momentum_only_market_etfs(self):
        result=build_inputs(self.groups,self.products,self.latest,self.config)
        self.assertEqual(result['breadth']['score'],50)
        self.assertEqual(result['breadth']['symbols'],['A','B'])
        self.assertEqual(result['momentum']['symbols'],['M','N'])
        self.assertEqual(result['momentum']['score'],66.7)
        self.assertNotIn('pct_positive_thrust_1w',result['momentum'])

    def test_equality_is_not_above_average_and_missing_data_never_becomes_zero(self):
        self.latest['A']['ema10']=100
        result=build_inputs(self.groups,self.products,self.latest,self.config)
        self.assertEqual(result['breadth']['pct_above_ema10'],0)
        del self.latest['B']['ema20']
        result=build_inputs(self.groups,self.products,self.latest,self.config)
        self.assertIsNone(result['breadth']['score'])
        self.products['M']['returns_pct']['1m']=None
        self.assertIsNone(build_inputs(self.groups,self.products,self.latest,self.config)['momentum']['score'])

    def test_display_additions_do_not_silently_change_pinned_regime_baseline(self):
        config={**self.config,'theme_symbols':['A','B']}
        before=build_inputs(self.groups,self.products,self.latest,config)
        extra={'primary':'NEW','category':'theme'}
        latest={**self.latest,'NEW':{'c':1000,'ema10':1,'ema20':1,'sma50':1}}
        after=build_inputs([*self.groups,extra],self.products,latest,config)
        self.assertEqual(before,after)
        self.assertEqual(after['breadth']['total_etfs'],2)

    def test_historical_stock_scores_and_selection_size_cannot_affect_new_regime(self):
        inputs=build_inputs(self.groups,self.products,self.latest,self.config)
        payload={'meta':{'methodology_id':'etf-relative-strength-v3'},'environment':{'score':60},'regime_inputs':inputs}
        config=json.loads((ROOT/'config/narrative_engine.json').read_text(encoding='utf8'))
        a=apply_regime({'components':{'breadth':{'score':0}},'eligible_universe_size':879},payload,config)
        b=apply_regime({'components':{'breadth':{'score':100}},'eligible_universe_size':100000},payload,config)
        self.assertEqual(a,b);self.assertFalse(a['legacy_stock_selection_used'])
        self.assertEqual(a['score'],58)

    def test_checked_in_export_has_no_old_stock_selection_and_health_formula_is_preserved(self):
        d=json.loads((ROOT/'data/market_overview.json').read_text(encoding='utf8'))
        r=d['regime'];self.assertFalse(r['legacy_stock_selection_used'])
        self.assertEqual(r['methodology_id'],'etf-market-regime-v4')
        self.assertEqual(r['components']['breadth']['total_etfs'],45)
        self.assertEqual(r['components']['momentum']['total_etfs'],8)
        self.assertNotIn('eligible_universe_size',r);self.assertNotIn('universe_size',d['breadth'])
        self.assertEqual(d['breadth']['basis'],'nasdaq_100')
        for row in d['leadership']:
            self.assertGreater(row['momentum_places'],0)
            self.assertNotIn('rs_3m',row)
        h=d['health'];weights=d['methodology']['qqq_health']['final_weights']
        self.assertEqual(h['score'],round(sum(weights[k]*h['components'][k] for k in weights),1))

if __name__=='__main__':unittest.main()
