from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.build_martin_screeners import metrics, qualifies, cap_for, build, refresh_reference
from scripts.build_fixed_screeners import write_output
from scripts.refresh_martin_premarket import build as premarket


class MartinRulesTests(unittest.TestCase):
    def row(self):
        return {'symbol':'ABC','as_of_date':'2026-12-07','close':100,'market_cap_usd':100_000_001,
                'avg_volume_10d':500_001,'turnover_day_usd':50_000_001,'turnover_week_usd':300_000_001,
                'volatility_1w_pct':3.51,'performance_1m_pct':-20,'ema21':100,'ema50':99,
                'change_from_open_pct':-.51,'change_pct':-1,'_closes':{'2026-12-07':100}}

    def test_strict_boundaries_and_negative_moves(self):
        for preset in ('premarket','leader','potent'):self.assertTrue(qualifies(self.row(),preset))
        for key,boundary,presets in [('market_cap_usd',100_000_000,('premarket','leader','potent')),
                ('avg_volume_10d',500_000,('premarket','leader')),
                ('turnover_day_usd',50_000_000,('premarket','potent')),
                ('volatility_1w_pct',3.5,('premarket','potent')),
                ('turnover_week_usd',300_000_000,('leader',)),
                ('change_from_open_pct',-.5,('potent',)),('ema50',100,('potent',))]:
            for preset in presets:
                with self.subTest(key=key,preset=preset):self.assertFalse(qualifies({**self.row(),key:boundary},preset))
        self.assertTrue(qualifies({**self.row(),'avg_volume_10d':0},'potent'))
        self.assertTrue(qualifies({**self.row(),'sma200':999,'adr20':0,'rs_rank':0},'leader'))
        # Performance is a sort key, not another gate for young IPOs.
        self.assertTrue(qualifies({**self.row(),'performance_1m_pct':None},'leader'))
        self.assertFalse(qualifies({**self.row(),'market_cap_usd':None},'leader'))

    def test_calendar_week_and_calendar_month_are_not_rolling_yolo_fields(self):
        day=datetime(2026,12,7)
        bars=[{'date':(day-timedelta(days=i)).date().isoformat(),'o':50,'h':102,'l':100,'c':100,'v':1_000_000}
              for i in reversed(range(61)) if (day-timedelta(days=i)).weekday()<5]
        bars[-1]['c']=110
        result=metrics(bars,'2026-12-07')
        self.assertEqual(result['turnover_week_usd'],110_000_000) # Monday, one weekly bar
        self.assertEqual(result['volatility_1w_pct'],2)
        self.assertAlmostEqual(result['performance_1m_pct'],120) # historical OPEN, not close
        self.assertIsNone(result['ema50']) # insufficient bars; no SMA50 substitution
        with self.assertRaisesRegex(ValueError,'Stale'):metrics(bars,'2026-12-08')

    def test_cached_market_cap_uses_adjusted_reference_close_and_expires(self):
        row={**self.row(),'_closes':{'2026-12-02':50}}
        record={'as_of_date':'2026-12-02','market_cap':200_000_000}
        self.assertEqual(cap_for(row,record),400_000_000)
        self.assertIsNone(cap_for(row,{**record,'as_of_date':'2026-12-08'}))
        self.assertIsNone(cap_for(row,{**record,'as_of_date':'2026-10-01'}))
        self.assertIsNone(cap_for(row,{**record,'market_cap':None}))

    def test_missing_cap_is_excluded_and_reported_without_waiving_rule(self):
        with TemporaryDirectory() as folder:
            store=Path(folder); row=self.row()
            manifest={'as_of_date':'2026-12-07','version':'revision'}
            result=build(store,(manifest,[row],5000))
            self.assertEqual(result['rows'],[]);self.assertEqual(result['meta']['missing_reference_count'],1)
            write_output(store/'martin-reference.json',{'records':{'ABC':{'as_of_date':'2026-12-07','market_cap':200_000_000}}})
            result=build(store,(manifest,[row],5000))
            self.assertEqual(result['presets']['potent']['symbols'],['ABC'])
            self.assertEqual(result['meta']['status'],'ready')
            self.assertNotIn('_closes',result['rows'][0])

    def test_reference_cache_is_reused_and_refresh_budget_is_bounded(self):
        class Client:
            calls=[]
            def get(self,path,**params):
                self.calls.append(path)
                return {'results':{'market_cap':200_000_000}}
        with TemporaryDirectory() as folder:
            store=Path(folder);client=Client()
            manifest={'as_of_date':'2026-12-08'}
            rows=[{**self.row(),'symbol':s,'as_of_date':'2026-12-08',
                   '_closes':{'2026-12-07':100,'2026-12-08':100}} for s in ('A','B','C')]
            write_output(store/'martin-reference.json',{'records':{'A':{'as_of_date':'2026-12-07','market_cap':200_000_000}}})
            refresh_reference(store,manifest,rows[:1],client)
            self.assertEqual(client.calls,[])
            records=refresh_reference(store,manifest,rows,client,max_requests=1)
            self.assertEqual(client.calls,['/v3/reference/tickers/B'])
            self.assertNotIn('C',records)
            self.assertEqual(records['B']['as_of_date'],'2026-12-08')


class PremarketTests(unittest.TestCase):
    def setUp(self):
        self.now=datetime(2026,12,8,15,0,tzinfo=timezone.utc)
        self.screen={'meta':{'as_of_date':'2026-12-07','eod_version':'revision'},
                     'presets':{'premarket':{'symbols':['ABC']}},'rows':[{'symbol':'ABC','close':100}]}
        self.snapshot={'ticker':'ABC','session':{'previous_close':100,'early_trading_change':0,
                       'early_trading_change_percent':0,'last_updated':int(self.now.timestamp()*1e9)},
                       'last_trade':{'timeframe':'DELAYED'}}

    def test_zero_is_valid_and_regular_change_is_never_used(self):
        self.snapshot['session']['change_percent']=42
        result=premarket(self.screen,[self.snapshot],self.now)
        self.assertEqual(result['rows'][0]['premarket_change_pct'],0)
        self.assertEqual(result['meta']['phase'],'completed')
        self.assertEqual(result['rows'][0]['premarket_price'],100)
        del self.snapshot['session']['early_trading_change']
        self.assertEqual(premarket(self.screen,[self.snapshot],self.now)['rows'],[])

    def test_stale_basis_stale_snapshot_and_split_mismatch_are_excluded(self):
        self.screen['meta']['as_of_date']='2026-12-02'
        self.assertEqual(premarket(self.screen,[self.snapshot],self.now)['rows'],[])
        self.screen['meta']['as_of_date']='2026-12-07'
        self.snapshot['session']['previous_close']=50
        result=premarket(self.screen,[self.snapshot],self.now)
        self.assertEqual(result['rows'],[]);self.assertEqual(result['meta']['previous_close_mismatches'],1)
        self.snapshot['session']['previous_close']=100
        self.snapshot['session']['last_updated']-=24*3600*10**9
        self.assertEqual(premarket(self.screen,[self.snapshot],self.now)['rows'],[])

    def test_duplicate_rows_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'Duplicate'):premarket(self.screen,[self.snapshot,self.snapshot],self.now)


if __name__=='__main__':unittest.main()
