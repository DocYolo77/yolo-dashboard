from contextlib import closing
from datetime import date,timedelta
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from scripts.etf_universe import load_universe,reference_symbols
from scripts.build_etf_monitor import build,map_history
from scripts import build_eod_snapshot as eod


class EtfMonitorTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.store=Path(self.temp.name);self.day='2026-11-19';self.version=self.day+'-'+'a'*32
        self.revision=self.store/'snapshots'/self.version
        (self.revision/'charts').mkdir(parents=True)
        self.manifest={'as_of_date':self.day,'version':self.version}
        (self.store/'latest.json').write_text(json.dumps(self.manifest))
        self.dates=[(date.fromisoformat(self.day)-timedelta(days=159-i)).isoformat() for i in range(160)]
        with closing(sqlite3.connect(self.store/'market_history.sqlite3')) as db:
            db.executescript('CREATE TABLE sessions(session TEXT PRIMARY KEY,row_count INTEGER);CREATE TABLE bars(symbol TEXT,session TEXT,o REAL,h REAL,l REAL,c REAL,v REAL,vw REAL,PRIMARY KEY(symbol,session));')
            db.executemany('INSERT INTO sessions VALUES (?,92)',[(d,) for d in self.dates])
            db.executemany('INSERT INTO bars VALUES (?,?,?,?,?,?,?,?)',[(s,self.day,259,260,258,259,1000,259) for s in reference_symbols()]);db.commit()
        for symbol in ['SPY','SOXX','HACK']:
            self.save_chart(symbol,[{'date':d,'c':100+i} for i,d in enumerate(self.dates)])

    def save_chart(self,symbol,bars):
        (self.revision/'charts'/(symbol+'.json')).write_text(json.dumps({'symbol':symbol,'as_of_date':self.day,'bars':bars}))

    def test_original_selection_adds_the_requested_eight_products_and_preserves_anchors(self):
        config=load_universe();self.assertEqual(len(reference_symbols()),100)
        self.assertEqual([c['expected_products'] for c in config['categories']],[8,11,61,10,10])
        self.assertEqual(len([g for g in config['groups'] if g['category']=='theme']),52)
        cyber=next(g for g in config['groups'] if g['name']=='Cybersecurity')
        self.assertEqual([cyber['primary'],*cyber['comparisons']],['HACK','CIBR','BUG'])
        bitcoin=next(g for g in config['groups'] if g['name']=='Bitcoin')
        self.assertEqual(bitcoin['category'],'macro');self.assertFalse(bitcoin['stock_group'])
        self.assertTrue({'MSOS','DRNZ','GNOM','DRAM','LYTE','QTUM','REMX','SLV'} <= reference_symbols())
        self.assertFalse({'WGMI','IONQ','RGTI','QBTS'} & reference_symbols())

    def test_unadjusted_close_never_becomes_a_return_or_fake_zero(self):
        result=build(self.store)
        self.assertEqual(result['meta']['quotes_available'],100)
        self.assertEqual(result['meta']['ready_histories'],3)
        self.assertEqual(result['products']['CIBR']['close'],259)
        self.assertEqual(result['products']['CIBR']['history_status'],'pending_adjusted_history')
        self.assertIsNone(result['products']['CIBR']['returns_pct']['1m'])
        self.assertAlmostEqual(result['products']['SOXX']['returns_pct']['1m'],(259/238-1)*100,places=5)
        self.assertEqual(result['products']['SOXX']['outperformance_spy_pp']['1m'],0)

    def test_mixed_dates_and_chart_quote_mismatch_fail_closed(self):
        path=self.revision/'charts/HACK.json';chart=json.loads(path.read_text());chart['as_of_date']='2026-11-18';path.write_text(json.dumps(chart))
        with self.assertRaisesRegex(ValueError,'stale'):build(self.store)
        chart['as_of_date']=self.day;chart['bars'][-1]['c']=100;path.write_text(json.dumps(chart))
        with self.assertRaisesRegex(ValueError,'disagree'):build(self.store)

    def test_missing_calendar_session_suppresses_affected_return(self):
        path=self.revision/'charts/HACK.json';chart=json.loads(path.read_text());chart['bars'].pop(-10);path.write_text(json.dumps(chart))
        result=build(self.store)['products']['HACK']
        self.assertIsNone(result['returns_pct']['1m']);self.assertIsNotNone(result['returns_pct']['1w'])

    def test_map_history_uses_the_benchmark_and_return_windows_at_each_historical_date(self):
        own={day:100+i+i*i*.01 for i,day in enumerate(self.dates)}
        spy={day:100+i*.5 for i,day in enumerate(self.dates)}
        history=map_history(own,spy,self.dates)
        self.assertEqual([p['date'] for p in history],self.dates[-6:])
        for row,index in [(history[0],154),(history[-1],159)]:
            for axis,window in [('x',21),('y',63)]:
                expected=round(round(100*(own[self.dates[index]]/own[self.dates[index-window]]-1),6)-round(100*(spy[self.dates[index]]/spy[self.dates[index-window]]-1),6),6)
                self.assertEqual(row[axis],expected)
        self.assertNotEqual(history[0]['x'],history[-1]['x'])
        own['2099-01-01']=1000000;spy['2099-01-01']=1
        self.assertEqual(map_history(own,spy,self.dates),history)
        own.pop(self.dates[-10])
        self.assertTrue(all(p['x'] is None and p['y'] is None for p in map_history(own,spy,self.dates)))

    def test_map_export_matches_current_coordinates_and_never_uses_unadjusted_history(self):
        data=build(self.store)
        for symbol in ['HACK','SOXX','SPY']:
            product=data['products'][symbol]
            self.assertEqual(product['map_history'][-1]['x'],product['outperformance_spy_pp']['1m'])
            self.assertEqual(product['map_history'][-1]['y'],product['outperformance_spy_pp']['3m'])
            self.assertEqual(product['map_returns'][-1],
                             {'date':self.day,'x':product['returns_pct']['1m'],'y':product['returns_pct']['3m']})
        self.assertEqual(data['meta']['map_comparison_date'],self.dates[-6])
        self.assertTrue(all(p['x'] is None for p in data['products']['CIBR']['map_history']))

    def test_ingest_exports_split_adjusted_reference_without_adding_it_to_stock_screener(self):
        # Exercise the existing ingester; reference symbols use the SAME split events.
        with closing(sqlite3.connect(self.store/'market_history.sqlite3')) as db:
            for s in ['ACME',*eod.BENCHMARKS]:
                db.execute('INSERT OR REPLACE INTO bars VALUES (?,?,?,?,?,?,?,?)',(s,self.day,259,260,258,259,1000,259))
            db.execute('INSERT INTO bars VALUES (?,?,?,?,?,?,?,?)',('HACK',self.dates[0],200,202,198,200,1000,200))
            target=self.store/'new-snapshot';target.mkdir()
            eod.stage_snapshot(db,target,[self.dates[0],self.day],{'ACME':{'name':'Acme','type':'CS'}},{'HACK':[(self.day,.5)]})
        chart=json.loads((target/'charts/HACK.json').read_text())
        self.assertEqual(chart['bars'][0]['c'],100)
        self.assertEqual(chart['bars'][0]['v'],2000)
        rows=json.loads((target/'screener.json').read_text())['rows']
        self.assertEqual([r['symbol'] for r in rows],['ACME'])


class EtfExportAudit(unittest.TestCase):
    def test_checked_in_export_matches_exact_config_and_one_session(self):
        root=Path(__file__).resolve().parents[1]
        data=json.loads((root/'data/etf_monitor.json').read_text(encoding='utf-8'))
        self.assertEqual(data['groups'],load_universe()['groups'])
        self.assertEqual(set(data['products']),reference_symbols())
        for product in data['products'].values():
            self.assertEqual(product['as_of_date'],data['meta']['as_of_date'])
            if product['history_status']!='ready':self.assertTrue(all(v is None for v in product['returns_pct'].values()))


if __name__=='__main__':unittest.main()
