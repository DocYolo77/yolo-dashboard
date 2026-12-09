from datetime import date,timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from scripts.etf_relative_strength import rotation,spy_environment,rank_positions,admitted_groups
from scripts.build_etf_narratives import build
from scripts.etf_universe import load_universe,reference_symbols

WEIGHTS={'1m':0.4,'3m':0.3,'6m':0.3}

class RelativeStrengthTests(unittest.TestCase):
    def setUp(self):
        self.days=[(date(2026,11,19)-timedelta(days=159-i)).isoformat() for i in range(160)]
        self.groups=[{'id':s,'primary':s} for s in 'ABC']
        self.prices={s:{d:100*(1+rate)**i for i,d in enumerate(self.days)} for s,rate in zip('ABC',[0.0002,0.001,0.002])}
        for day in self.days[-5:]:self.prices['A'][day]*=1.5

    def test_rising_rank_has_positive_speed_and_falling_rank_negative_speed(self):
        rows,_=rotation(self.groups,self.prices,self.days,WEIGHTS)
        self.assertEqual(rows['A']['previous_rs_rank'],3)
        self.assertEqual(rows['A']['rs_rank'],1)
        self.assertEqual(rows['A']['momentum_places'],2)
        self.assertEqual(rows['A']['momentum_per_session'],0.4)
        self.assertEqual(rows['B']['momentum_places'],-1)
        self.assertEqual(rows['A']['momentum_comparison_date'],self.days[-6])

    def test_exact_requested_weighting(self):
        for s in self.prices:self.prices[s]={d:100 for d in self.days}
        self.prices['A'][self.days[-22]]=50
        self.prices['A'][self.days[-64]]=200
        rows,_=rotation(self.groups,self.prices,self.days,WEIGHTS)
        a=rows['A'];h=a['horizon_percentiles']
        self.assertEqual(a['rs_score'],round(0.4*h['1m']+0.3*h['3m']+0.3*h['6m'],2))
        self.assertNotEqual(a['rs_score'],round(0.25*h['1m']+0.4*h['3m']+0.35*h['6m'],2))

    def test_tied_etfs_have_identical_score_rank_and_zero_momentum(self):
        prices={s:{d:100 for d in self.days} for s in 'ABC'}
        rows,_=rotation(self.groups,prices,self.days,WEIGHTS)
        self.assertEqual({r['rs_score'] for r in rows.values()},{50})
        self.assertEqual({r['rs_rank'] for r in rows.values()},{2})
        self.assertEqual({r['momentum_places'] for r in rows.values()},{0})
        self.assertEqual(rank_positions({'A':90,'B':90,'C':20}),{'A':1.5,'B':1.5,'C':3})

    def test_latest_price_cannot_rewrite_past_ranks(self):
        before,_=rotation(self.groups,self.prices,self.days,WEIGHTS)
        self.prices['B'][self.days[-1]]*=2
        after,_=rotation(self.groups,self.prices,self.days,WEIGHTS)
        for s in 'ABC':self.assertEqual(before[s]['rank_history'][:-1],after[s]['rank_history'][:-1])

    def test_missing_prior_peer_history_does_not_fake_zero_or_compare_different_populations(self):
        del self.prices['A'][self.days[-132]]
        rows,_=rotation(self.groups,self.prices,self.days,WEIGHTS)
        for row in rows.values():
            self.assertIsNotNone(row['rs_score'])
            self.assertIsNone(row['momentum_places'])
            self.assertEqual(row['momentum_status'],'insufficient_history')

    def test_missing_current_peer_history_suppresses_the_whole_cohort_rank(self):
        del self.prices['A'][self.days[-1]]
        rows,_=rotation(self.groups,self.prices,self.days,WEIGHTS)
        self.assertTrue(all(row['rs_score'] is None for row in rows.values()))

    def test_new_launch_waits_without_blocking_seasoned_peers(self):
        young={'id':'NEW','primary':'NEW','inception_date':self.days[-75]}
        prices={**self.prices,'NEW':{d:100 for d in self.days[-75:]}}
        rows,_=rotation([*self.groups,young],prices,self.days,WEIGHTS)
        self.assertEqual(rows['NEW']['status'],'insufficient_history')
        self.assertIsNone(rows['NEW']['rs_score'])
        self.assertTrue(all(rows[s]['rs_score'] is not None for s in 'ABC'))
        self.assertEqual({rows[s]['peer_count'] for s in 'ABC'},{3})

    def test_launch_admission_requires_the_same_full_peers_at_both_dates(self):
        group={'id':'NEW','primary':'NEW','inception_date':self.days[-132]}
        active,pending=admitted_groups([group],self.days)
        self.assertEqual(active,[group]);self.assertEqual(pending,[])
        group={**group,'inception_date':self.days[-131]}
        self.assertEqual(admitted_groups([group],self.days),([],[group]))

    def test_regime_is_dynamic_spy_breadth_not_constant_average_peer_rank(self):
        _,returns=rotation(self.groups,self.prices,self.days,WEIGHTS)
        weak=spy_environment(self.groups,returns,{h:-100 for h in WEIGHTS},WEIGHTS,'test')
        strong=spy_environment(self.groups,returns,{h:1000 for h in WEIGHTS},WEIGHTS,'test')
        self.assertEqual(weak['score'],100);self.assertEqual(strong['score'],0)
        missing=spy_environment(self.groups,returns,{},WEIGHTS,'test')
        self.assertIsNone(missing['score'])

    def test_seasoned_scores_work_without_holdings_while_known_new_launch_waits(self):
        with TemporaryDirectory() as tmp:
            store=Path(tmp);version=self.days[-1]+'-'+'a'*32;revision=store/'snapshots'/version
            (revision/'charts').mkdir(parents=True)
            manifest={'as_of_date':self.days[-1],'version':version,'screener':f'snapshots/{version}/screener.json'}
            (store/'latest.json').write_text(json.dumps(manifest))
            groups=load_universe()['groups'];products={}
            for index,symbol in enumerate(sorted(reference_symbols())):
                prices=[100*(1+0.0001*(index+1))**i for i in range(160)]
                bars=[{'date':d,'c':c} for d,c in zip(self.days,prices)]
                (revision/'charts'/f'{symbol}.json').write_text(json.dumps({'symbol':symbol,'as_of_date':self.days[-1],'bars':bars}))
                products[symbol]={'close':prices[-1],'returns_pct':{h:round(100*(prices[-1]/prices[-n-1]-1),6) for h,n in {'1m':21,'3m':63,'6m':126}.items()}}
            monitor={'meta':{'as_of_date':self.days[-1],'eod_version':version,'selection_id':load_universe()['selection_id']},'products':products}
            result=build(store,monitor)
            self.assertEqual(result['environment']['ready_themes'],51)
            self.assertEqual(result['environment']['total_themes'],52)
            self.assertEqual([result['environment']['coverage_by_horizon'][h]['ready_themes'] for h in ('1m','3m','6m')],[52,52,51])
            self.assertIsNotNone(result['environment']['score'])
            for g in result['groups']:
                self.assertEqual(g['members'],[])
                if g['category'] in ('theme','sector'):
                    if g['primary']=='LYTE':
                        self.assertIsNone(g['assessment']['rs_score'])
                        continue
                    self.assertIsNotNone(g['assessment']['rs_score'])
                    self.assertIsNotNone(g['assessment']['momentum_places'])
                    self.assertEqual(g['assessment']['peer_count'],51 if g['category']=='theme' else 11)

if __name__=='__main__':unittest.main()
