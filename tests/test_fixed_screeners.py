import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.build_fixed_screeners import build, read, write_output, percentile_ranks, export_hover_charts
from scripts.fixed_screener_rules import passes_common_rules
from scripts.run_nightly_screeners import run, prune_snapshots


class BuilderTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.store=Path(self.temp.name)/'eod';self.store.mkdir()
        self.day='2026-11-19';self.version=self.day+'-'+'a'*32
        self.revision=self.store/'snapshots'/self.version
        (self.revision/'charts').mkdir(parents=True)
        self.manifest={'as_of_date':self.day,'version':self.version,
                       'screener':f'snapshots/{self.version}/screener.json','charts':f'snapshots/{self.version}/charts/'}
        self.save(self.store/'latest.json',self.manifest)
        self.rows=[]
        for i in range(20):
            symbol=f'A{i:02}'
            row={'symbol':symbol,'name':f'Company {i}','close':104,'sma50':100,'sma200':90,
                 'ema10':100,'ema20':100,'adr20':4.1,'adtv20_usd':10_000_000,
                 **{f'return_{n}d_pct':i for n in (5,21,63,126)}}
            self.rows.append(row)
            candles=[{'date':(date.fromisoformat(self.day)-timedelta(days=126-j)).isoformat(),
                      'o':104,'h':108,'l':100,'c':104,'v':1000,'ema10':100,'ema20':100,'sma50':100,'sma200':90} for j in range(127)]
            self.save(self.revision/'charts'/f'{symbol}.json',{'as_of_date':self.day,'symbol':symbol,'bars':candles})
        self.write_rows()
        self.spy={'as_of_date':self.day,'symbol':'SPY','bars':[
            {'date':(date.fromisoformat(self.day)-timedelta(days=126-j)).isoformat(),'c':100} for j in range(127)]}
        self.save(self.revision/'charts/SPY.json',self.spy)

    def save(self,path,value):
        path.write_text(json.dumps(value),encoding='utf-8')

    def write_rows(self):
        self.save(self.revision/'screener.json',{'as_of_date':self.day,'rows':self.rows})

    def test_four_timeframes_and_union_use_same_rules(self):
        result=build(self.store)
        self.assertEqual({h:p['count'] for h,p in result['presets'].items()},{'1w':3,'1m':3,'3m':3,'6m':3})
        self.assertEqual(result['union']['symbols'],['A17','A18','A19'])
        self.assertEqual(result['union']['count'],3)
        self.assertEqual(result['rows'][0]['matched_presets'],['1w','1m','3m','6m'])
        self.assertEqual(result['meta']['eod_version'],self.version)

    def test_hover_export_pins_revision_and_rejects_mismatched_close(self):
        payload=build(self.store)
        output=self.store/'exports/result.json'
        self.save(self.store/'latest.json',{'version':'a different newer revision'})
        export_hover_charts(self.store,payload,output)
        chart=read(output.parent/'screener_charts'/self.version/'A19.json')
        self.assertEqual(len(chart['bars']),126)
        self.assertEqual(chart['eod_version'],self.version)
        self.assertEqual(chart['bars'][-1]['date'],self.day)
        source=read(self.revision/'charts/A19.json')
        source['bars'][-1]['c']=105
        self.save(self.revision/'charts/A19.json',source)
        with self.assertRaisesRegex(ValueError,'differs'):
            export_hover_charts(self.store,payload,output)

    def test_rs_boundary_is_strict_and_missing_returns_are_not_ranked(self):
        self.assertEqual(percentile_ranks({'A':1,'B':None,'C':2}),{'A':50,'C':100})
        result=build(self.store)
        self.assertNotIn('A16',result['presets']['1w']['symbols']) # rank exactly 85

    def test_high_rs_without_spy_outperformance_is_not_a_hit(self):
        self.spy['bars'][-1]['c']=200
        self.save(self.revision/'charts/SPY.json',self.spy)
        self.assertEqual(build(self.store)['union']['count'],0)

    def test_ema_nearness_is_not_a_required_gate(self):
        self.rows[-1]['ema10']=90;self.rows[-1]['ema20']=90
        self.write_rows()
        chart=read(self.revision/'charts/A19.json')
        chart['bars'][-1]['ema10']=90;chart['bars'][-1]['ema20']=90
        self.save(self.revision/'charts/A19.json',chart)
        result=build(self.store)
        hit=next(r for r in result['rows'] if r['symbol']=='A19')
        self.assertFalse(hit['near_either_ema'])
        self.assertIn('A19',result['union']['symbols'])

    def test_stale_chart_cannot_enter_new_session(self):
        chart=read(self.revision/'charts/A19.json');chart['bars'][-1]['date']='2026-11-18'
        self.save(self.revision/'charts/A19.json',chart)
        with self.assertRaisesRegex(ValueError,'Stale chart'):
            build(self.store)

    def test_benchmark_must_end_on_same_day(self):
        self.spy['bars'][-1]['date']='2026-11-18'
        self.save(self.revision/'charts/SPY.json',self.spy)
        with self.assertRaisesRegex(ValueError,'SPY history'):
            build(self.store)

    def test_duplicate_symbols_and_mixed_revisions_are_rejected(self):
        self.rows.append(self.rows[0]);self.write_rows()
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            build(self.store)
        self.rows.pop();self.write_rows()
        self.manifest['charts']='snapshots/other/charts/'
        self.save(self.store/'latest.json',self.manifest)
        with self.assertRaisesRegex(ValueError,'Mixed snapshot revisions'):
            build(self.store)

    def test_nightly_reuses_seeded_store_without_api_or_new_import(self):
        (self.store/'market_history.sqlite3').touch()
        output=self.store/'exports/fixed_screeners.json'
        now=datetime(2026,11,20,12,tzinfo=timezone.utc)
        with patch('scripts.run_nightly_screeners.eod.build') as ingest:
            first=run(self.store,output,now=now)
            second=run(self.store,output,now=now)
            ingest.assert_not_called()
        self.assertEqual(first['status'],'built');self.assertEqual(second['status'],'already_current')

    def test_failed_new_build_preserves_last_successful_output(self):
        (self.store/'market_history.sqlite3').touch()
        output=self.store/'result.json'
        write_output(output,{'meta':{'eod_version':'older'},'keep':'last successful export'})
        before=output.read_bytes()
        self.spy['bars'][-1]['date']='2026-11-18';self.save(self.revision/'charts/SPY.json',self.spy)
        with self.assertRaises(ValueError):
            run(self.store,output,now=datetime(2026,11,20,12,tzinfo=timezone.utc))
        self.assertEqual(output.read_bytes(),before)

    def test_missing_store_never_silently_triggers_a_cold_import(self):
        with patch('scripts.run_nightly_screeners.eod.build') as ingest:
            with self.assertRaisesRegex(ValueError,'No cold import'):
                run(self.store,self.store/'result.json')
            ingest.assert_not_called()

    def test_retention_protects_current_snapshot_and_one_fallback(self):
        other=[]
        for i in range(3):
            path=self.store/'snapshots'/('2026-11-18-'+str(i)*32)
            path.mkdir();(path/'generated.json').write_text('{}')
            os.utime(path,(100+i,100+i));other.append(path)
        manual=self.store/'snapshots/manual-notes';manual.mkdir()
        removed=prune_snapshots(self.store,2)
        self.assertEqual(len(removed),2)
        self.assertTrue(self.revision.exists());self.assertTrue(other[-1].exists())
        self.assertTrue(manual.exists())
        self.assertFalse(other[0].exists());self.assertFalse(other[1].exists())
        with self.assertRaisesRegex(ValueError,'at least'):
            prune_snapshots(self.store,1)


class ExportAudit(unittest.TestCase):
    def test_all_hover_assets_match_result_prices_and_averages(self):
        root=Path(__file__).resolve().parents[1]/'data'
        data=read(root/'fixed_screeners.json')
        for row in data['rows']:
            chart=read(root/'screener_charts'/data['meta']['eod_version']/(row['symbol']+'.json'))
            self.assertEqual(chart['symbol'],row['symbol'])
            self.assertEqual(chart['as_of_date'],row['as_of_date'])
            self.assertEqual(chart['bars'][-1]['date'],row['as_of_date'])
            self.assertEqual(len(chart['bars']),126)
            for key,field in [('c','close'),('ema10','ema10'),('ema20','ema20'),('sma50','sma50')]:
                self.assertAlmostEqual(chart['bars'][-1][key],row[field])

    def test_versioned_results_obey_all_rules_and_exact_union(self):
        d=read(Path(__file__).resolve().parents[1]/'data/fixed_screeners.json')
        rows={r['symbol']:r for r in d['rows']}
        expected=set()
        for horizon,preset in d['presets'].items():
            self.assertEqual(preset['count'],len(preset['symbols']))
            for symbol in preset['symbols']:
                row=rows[symbol];expected.add(symbol)
                self.assertTrue(passes_common_rules(row))
                self.assertGreater(row['rs_rank'][horizon],85)
                self.assertGreater(row['outperformance_spy_pp'][horizon],0)
                self.assertEqual(row['as_of_date'],d['meta']['as_of_date'])
        self.assertEqual(set(d['union']['symbols']),expected)
        self.assertEqual(d['union']['count'],len(expected))
        self.assertEqual(len(d['rows']),len(expected))


if __name__=='__main__':
    unittest.main()
