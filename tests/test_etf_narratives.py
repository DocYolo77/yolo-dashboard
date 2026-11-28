import copy,json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from scripts.build_etf_narratives import ranks,apply_regime,load_book,CONFIG

ROOT=Path(__file__).resolve().parents[1]

class EtfNarrativeTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads(CONFIG.read_text())

    def test_tied_returns_are_not_ranked_alphabetically(self):
        self.assertEqual(ranks({'Z':10,'A':10,'B':20}),{'Z':100/3,'A':100/3,'B':250/3})

    def test_regime_does_not_fall_back_to_old_baskets_or_renormalize(self):
        legacy={'score':99,'score_delta':5,'components':{'breadth':{'score':40},'momentum':{'score':50},'narrative_environment':{'score':100}}}
        new={'environment':{'score':None},'meta':{'methodology_id':'etf-relative-strength-v3'},'regime_inputs':{'breadth':{'score':40},'momentum':{'score':50}}}
        config=json.loads((ROOT/'config/narrative_engine.json').read_text(encoding='utf8'))
        result=apply_regime(legacy,new,config)
        self.assertIsNone(result['score']);self.assertIsNone(result['score_delta'])
        self.assertIsNone(result['components']['narrative_environment']['score'])
        new['environment']['score']=60;result=apply_regime(legacy,new,config)
        self.assertEqual(result['score'],49)
        self.assertEqual(legacy['score'],99)
        self.assertFalse(result['legacy_stock_selection_used'])
        self.assertNotIn('eligible_universe_size',result)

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
        self.assertEqual(len([g for g in data['groups'] if g['category']=='theme']),52)
        self.assertNotIn('beauty_cosmetics_products',{g['id'] for g in data['groups']})
        hack=next(g for g in data['groups'] if g['primary']=='HACK')
        self.assertIn('CRWD',{m['symbol'] for m in hack['members']})
        self.assertEqual(hack['holdings']['provider'],'ETFIQ')
        for group in data['groups']:
            for member in group['members']:
                if member['price_status']=='available':self.assertEqual(member['as_of_date'],data['meta']['as_of_date'])
        self.assertEqual(overview['regime']['components']['narrative_environment'],data['environment'])
        self.assertEqual(data['scoring']['etf_strength_weights'],{'1m':0.4,'3m':0.3,'6m':0.3})
        for g in data['groups']:
            if g['category'] in ('theme','sector'):
                if g['primary']=='LYTE':
                    self.assertIsNone(g['assessment']['rs_score'])
                    self.assertEqual(g['assessment']['status'],'insufficient_history')
                    continue
                self.assertIsNotNone(g['assessment']['rs_score'])
                self.assertIsNotNone(g['assessment']['momentum_places'])
                self.assertEqual(g['assessment']['peer_count'],51 if g['category']=='theme' else 11)

if __name__=='__main__':unittest.main()
