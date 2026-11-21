import copy,json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from scripts.build_etf_narratives import ranks,score_members,apply_regime,load_book,CONFIG

ROOT=Path(__file__).resolve().parents[1]

class EtfNarrativeTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads(CONFIG.read_text())

    def member(self,positive=True):
        return {'symbol':'TEST','is_equity':True,'weight_pct':1,'structural_rs':90 if positive else 20,
                'above_rising_sma50':positive,'returns_pct':{'1m':1 if positive else -1}}

    def test_equal_proportions_have_no_raw_size_bonus(self):
        a=score_members([self.member(i%2==0) for i in range(6)],50,self.config)
        b=score_members([self.member(i%2==0) for i in range(60)],50,self.config)
        self.assertEqual(a['raw_shares_pct'],b['raw_shares_pct'])
        self.assertEqual(a['structural_score'],b['structural_score'])
        self.assertTrue(a['small_sample']);self.assertFalse(b['small_sample'])

    def test_small_extreme_sample_is_pulled_toward_neutral_on_both_sides(self):
        small=score_members([self.member() for _ in range(6)],50,self.config)
        large=score_members([self.member() for _ in range(59)],50,self.config)
        self.assertAlmostEqual(small['components']['trend_participation'],68.75)
        self.assertGreater(large['structural_score'],small['structural_score'])
        small_bad=score_members([self.member(False) for _ in range(6)],50,self.config)
        large_bad=score_members([self.member(False) for _ in range(59)],50,self.config)
        self.assertGreater(small_bad['structural_score'],large_bad['structural_score'])

    def test_incomplete_and_stale_data_never_produce_full_score(self):
        members=[self.member() for _ in range(10)]
        missing={**self.member(),'structural_rs':None}
        for result in [score_members(members,70,self.config,holdings_fresh=False),
                       score_members(members,70,self.config,complete=False),
                       score_members(members+[missing]*10,70,self.config),
                       score_members(members,None,self.config)]:
            self.assertIsNone(result['structural_score']);self.assertEqual(result['status'],'unavailable')

    def test_missing_heavy_holding_blocks_even_with_high_count_coverage(self):
        members=[{**self.member(),'weight_pct':1} for _ in range(20)]
        members.append({**self.member(),'weight_pct':80,'structural_rs':None})
        result=score_members(members,70,self.config)
        self.assertGreater(result['member_coverage_pct'],80)
        self.assertIn('insufficient_weight_coverage',result['reasons'])
        self.assertIsNone(result['structural_score'])

    def test_cash_never_changes_member_score(self):
        members=[self.member() for _ in range(6)]
        expected=score_members(members,80,self.config)
        self.assertEqual(expected,score_members(members+[{'is_equity':False,'weight_pct':99}],80,self.config))

    def test_tied_returns_are_not_ranked_alphabetically(self):
        self.assertEqual(ranks({'Z':10,'A':10,'B':20}),{'Z':100/3,'A':100/3,'B':250/3})

    def test_regime_does_not_fall_back_to_old_baskets_or_renormalize(self):
        legacy={'score':99,'score_delta':5,'components':{'breadth':{'score':40},'momentum':{'score':50},'narrative_environment':{'score':100}}}
        new={'environment':{'score':None},'meta':{'methodology_id':'etf-holdings-structural-v2'}}
        config=json.loads((ROOT/'config/narrative_engine.json').read_text(encoding='utf8'))
        result=apply_regime(legacy,new,config)
        self.assertIsNone(result['score']);self.assertIsNone(result['score_delta'])
        self.assertIsNone(result['components']['narrative_environment']['score'])
        new['environment']['score']=60;result=apply_regime(legacy,new,config)
        self.assertEqual(result['score'],49)
        self.assertEqual(legacy['score'],99)

    def test_future_holdings_are_never_used_to_backfill_old_sessions(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for day in ['2026-11-18','2026-11-20']:
                (root/f'HACK-{day}.json').write_text(json.dumps({'book':{'t':'HACK','asOf':day,'h':[]}}))
            self.assertEqual(load_book(root,'HACK','2026-11-19')['book']['asOf'],'2026-11-18')

    def test_checked_in_export_has_only_new_groups_and_same_price_session(self):
        data=json.loads((ROOT/'data/etf_narratives.json').read_text(encoding='utf8'))
        monitor=json.loads((ROOT/'data/etf_monitor.json').read_text(encoding='utf8'))
        overview=json.loads((ROOT/'data/market_overview.json').read_text(encoding='utf8'))
        self.assertEqual(data['meta']['eod_version'],monitor['meta']['eod_version'])
        self.assertEqual(data['meta']['eod_version'],overview['meta']['eod_version'])
        self.assertFalse(data['meta']['legacy_memberships_used'])
        self.assertEqual(len([g for g in data['groups'] if g['category']=='theme']),45)
        self.assertNotIn('beauty_cosmetics_products',{g['id'] for g in data['groups']})
        hack=next(g for g in data['groups'] if g['primary']=='HACK')
        self.assertIn('CRWD',{m['symbol'] for m in hack['members']})
        self.assertEqual(hack['holdings']['provider'],'ETFIQ')
        for group in data['groups']:
            for member in group['members']:
                if member['price_status']=='available':self.assertEqual(member['as_of_date'],data['meta']['as_of_date'])
        self.assertEqual(overview['regime']['components']['narrative_environment'],data['environment'])

if __name__=='__main__':unittest.main()
