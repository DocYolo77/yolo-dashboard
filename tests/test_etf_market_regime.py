import json
from datetime import date,timedelta
from pathlib import Path
import unittest
from scripts.etf_market_regime import build_comparisons,build_inputs,build_environment
from scripts.build_etf_narratives import apply_regime

ROOT=Path(__file__).resolve().parents[1]

class EtfRegimeTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((ROOT/'config/market_regime_etf.json').read_text(encoding='utf8'))
        self.config.pop('theme_symbols')
        self.groups=[{'primary':s,'category':'theme'} for s in ('A','B')]+[{'primary':s,'category':'market'} for s in ('M','N')]
        self.latest={'A':{'c':100,'ema10':90,'ema20':90,'sma50':90},'B':{'c':100,'ema10':110,'ema20':110,'sma50':110}}
        self.latest.update(M=self.latest["A"].copy(),N=self.latest["B"].copy())
        self.products={'M':{'returns_pct':{'1w':2,'1m':-2,'3m':2}},'N':{'returns_pct':{'1w':-2,'1m':2,'3m':2}}}

    def test_breadth_uses_all_etfs_and_momentum_only_market_etfs(self):
        result=build_inputs(self.groups,self.products,self.latest,self.config)
        self.assertEqual(result['breadth']['score'],50)
        self.assertEqual(result['breadth']['symbols'],['A','B','M','N'])
        self.assertEqual(result['momentum']['symbols'],['M','N'])
        self.assertEqual(result['momentum']['score'],66.7)
        self.assertNotIn('pct_positive_thrust_1w',result['momentum'])

    def test_equality_is_not_above_average_and_missing_data_never_becomes_zero(self):
        self.latest['A']['ema10']=100
        result=build_inputs(self.groups,self.products,self.latest,self.config)
        self.assertEqual(result['breadth']['pct_above_ema10'],25)
        del self.latest['B']['ema20']
        result=build_inputs(self.groups,self.products,self.latest,self.config)
        self.assertIsNone(result['breadth']['score'])
        self.products['M']['returns_pct']['1m']=None
        self.assertIsNone(build_inputs(self.groups,self.products,self.latest,self.config)['momentum']['score'])

    def test_configured_regime_cannot_omit_a_display_theme(self):
        config={**self.config,'theme_symbols':['A','B']}
        before=build_inputs(self.groups,self.products,self.latest,config)
        extra={'primary':'NEW','category':'theme'}
        latest={**self.latest,'NEW':{'c':1000,'ema10':1,'ema20':1,'sma50':1}}
        with self.assertRaisesRegex(ValueError,'every configured theme'):
            build_inputs([*self.groups,extra],self.products,latest,config)
        config['theme_symbols'].append('NEW')
        after=build_inputs([*self.groups,extra],self.products,latest,config)
        self.assertEqual(before['breadth']['score'],50)
        self.assertEqual(after['breadth']['total_etfs'],5)
        self.assertEqual(after['breadth']['score'],60)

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
        self.assertEqual(r['methodology_id'],'etf-market-regime-v5')
        self.assertEqual(r['components']['breadth']['total_etfs'],52)
        groups=json.loads((ROOT/'config/etf_universe.json').read_text(encoding='utf-8'))['groups']
        self.assertEqual(set(r['components']['breadth']['symbols']),{g['primary'] for g in groups if g['category']=='theme'})
        self.assertEqual(r['components']['momentum']['total_etfs'],8)
        self.assertNotIn('eligible_universe_size',r);self.assertNotIn('universe_size',d['breadth'])
        self.assertEqual(d['breadth']['basis'],'nasdaq_100')
        for row in d['leadership']:
            self.assertGreater(row['momentum_places'],0)
            self.assertNotIn('rs_3m',row)
        h=d['health'];weights=d['methodology']['qqq_health']['final_weights']
        self.assertEqual(h['score'],round(sum(weights[k]*h['components'][k] for k in weights),1))

class CompleteThemeEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((ROOT/'config/market_regime_etf.json').read_text(encoding='utf-8'))
        self.config['theme_symbols']=['A','B','NEW']
        self.calendar=[(date(2026,1,1)+timedelta(days=i)).isoformat() for i in range(160)]
        self.groups=[{'primary':'A','category':'theme'},{'primary':'B','category':'theme'},
                     {'primary':'NEW','category':'theme','inception_date':self.calendar[-83]}]
        self.products={'A':{'returns_pct':{'1m':6,'3m':3,'6m':-2}},
                       'B':{'returns_pct':{'1m':0,'3m':-1,'6m':3}},
                       'NEW':{'returns_pct':{'1m':5,'3m':-2,'6m':None}},
                       'SPY':{'returns_pct':{'1m':0,'3m':0,'6m':0}}}
        self.weights={'1m':.4,'3m':.3,'6m':.3}

    def build(self):return build_environment(self.groups,self.products,self.calendar,self.weights,self.config)

    def test_new_theme_contributes_to_available_horizons_without_fake_six_month_return(self):
        result=self.build()
        self.assertEqual(result['total_themes'],3)
        self.assertEqual(result['ready_themes'],2)
        self.assertEqual(result['score'],51.7)
        self.assertEqual([result['coverage_by_horizon'][h]['ready_themes'] for h in self.weights],[3,3,2])
        self.assertEqual(result['coverage_by_horizon']['6m']['pending_history'],['NEW'])
        self.assertEqual(result['outperformance_spy_pct']['6m'],50)

    def test_missing_seasoned_return_blocks_score_instead_of_shrinking_denominator(self):
        self.products['B']['returns_pct']['6m']=None
        result=self.build()
        self.assertIsNone(result['score']);self.assertIsNone(result['outperformance_spy_pct']['6m'])
        self.assertEqual(result['coverage_by_horizon']['6m']['missing_returns'],['B'])

    def test_eligibility_boundary_requires_own_real_return(self):
        self.groups[-1]['inception_date']=self.calendar[-127]
        self.assertIsNone(self.build()['score'])
        self.products['NEW']['returns_pct']['6m']=10
        result=self.build()
        self.assertEqual(result['ready_themes'],3)
        self.assertEqual(result['coverage_by_horizon']['6m']['pending_history'],[])
        self.assertAlmostEqual(result['outperformance_spy_pct']['6m'],200/3)

    def test_missing_benchmark_does_not_redistribute_horizon_weight(self):
        self.products['SPY']['returns_pct']['1m']=None
        self.assertIsNone(self.build()['score'])

    def test_comparisons_use_exact_prior_sessions_and_require_complete_inputs(self):
        groups=[*self.groups,{'primary':'SPY','category':'market'}]
        histories={g['primary']:{day:100+i for i,day in enumerate(self.calendar)} for g in groups}
        bars={day:{symbol:{'c':100,'ema10':90,'ema20':90,'sma50':90} for symbol in histories}
              for day in (self.calendar[-2],self.calendar[-6])}
        build=lambda:build_comparisons(groups,histories,self.calendar,bars,self.weights,self.config)
        expected={'1':{'date':self.calendar[-2],'score':70.0},
                  '5':{'date':self.calendar[-6],'score':70.0}}
        self.assertEqual(build(),expected)
        histories['SPY'][self.calendar[-1]]=1_000_000
        self.assertEqual(build(),expected)
        del bars[self.calendar[-2]]['A']
        self.assertIsNone(build()['1']['score'])
        self.assertEqual(build()['5'],expected['5'])

    def test_configured_basket_matches_every_theme_once(self):
        cfg=json.loads((ROOT/'config/market_regime_etf.json').read_text(encoding='utf-8'))
        groups=json.loads((ROOT/'config/etf_universe.json').read_text(encoding='utf-8'))['groups']
        expected={g['primary'] for g in groups if g['category']=='theme'}
        self.assertEqual(len(cfg['theme_symbols']),52)
        self.assertEqual(set(cfg['theme_symbols']),expected)
        self.assertFalse(cfg['calibration']['predictive_validity_established'])

if __name__=='__main__':unittest.main()
