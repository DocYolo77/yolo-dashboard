"""Daily release validation and failure preservation; no live API requests."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import run_daily_dashboard as daily
from scripts.build_fixed_screeners import read, write_output


ROOT=Path(__file__).resolve().parents[1]
DAY=read(ROOT/'data/market_overview.json')['meta']['as_of_date']
NOW=datetime.fromisoformat(DAY+'T12:00:00+00:00')+timedelta(days=1)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.data=Path(temp.name)/'data'
        for name in (*daily.EXPORTS,'snapshot'):
            write_output(self.data/(name+'.json'),read(ROOT/'data'/(name+'.json')))
        # A compact, genuine two-hit selection keeps rejection tests inexpensive.
        screen=read(self.data/'fixed_screeners.json')
        screen['rows']=screen['rows'][:2]
        symbols=[r['symbol'] for r in screen['rows']]
        for preset in screen['presets'].values():
            preset['symbols']=[s for s in preset['symbols'] if s in symbols]
            preset['count']=len(preset['symbols'])
        screen['union']={'count':len(symbols),'symbols':symbols}
        write_output(self.data/'fixed_screeners.json',screen)
        martin=read(self.data/'martin_screeners.json')
        martin['rows']=martin['rows'][:2]
        kept={r['symbol'] for r in martin['rows']}
        for preset in martin['presets'].values():
            preset['symbols']=[s for s in preset['symbols'] if s in kept]
            preset['count']=len(preset['symbols'])
        write_output(self.data/'martin_screeners.json',martin)
        for symbol in kept:
            relative=Path('screener_charts')/screen['meta']['eod_version']/(symbol+'.json')
            write_output(self.data/relative,read(ROOT/'data'/relative))
        self.version=screen['meta']['eod_version']
        self.symbol=symbols[0]
        for symbol in symbols:
            relative=Path('screener_charts')/self.version/(symbol+'.json')
            write_output(self.data/relative,read(ROOT/'data'/relative))

    def change(self,name,edit):
        path=self.data/(name+'.json');payload=read(path);edit(payload);write_output(path,payload)

    def test_complete_real_export_is_consistent(self):
        audit=daily.validate_exports(ROOT/'data',DAY)
        self.assertEqual(audit['etf_quotes'],read(ROOT/'data/etf_monitor.json')['meta']['product_count'])
        self.assertEqual(audit['unique_hits'],read(ROOT/'data/fixed_screeners.json')['union']['count'])
        self.assertEqual(audit['qqq_close'],read(ROOT/'data/market_overview.json')['qqq_chart']['bars'][-1]['c'])
        self.assertIn('fixed_screeners.json',audit['files'])

    def test_mixed_session_and_unsafe_revision_are_rejected(self):
        self.change('etf_monitor',lambda d:d['meta'].update(as_of_date='2000-01-03'))
        with self.assertRaisesRegex(ValueError,'Mixed or stale'):daily.validate_exports(self.data,DAY)
        self.change('etf_monitor',lambda d:d['meta'].update(as_of_date=DAY))
        self.change('market_overview',lambda d:d['meta'].update(eod_version='../outside'))
        with self.assertRaisesRegex(ValueError,'Invalid daily export revision'):daily.validate_exports(self.data,DAY)

    def test_price_disagreement_and_stale_vix_are_rejected(self):
        self.change('market_diagnostics',lambda d:d['qqq'].update(close=651))
        with self.assertRaisesRegex(ValueError,'QQQ chart and scores'):daily.validate_exports(self.data,DAY)
        write_output(self.data/'market_diagnostics.json',read(ROOT/'data/market_diagnostics.json'))
        self.change('snapshot',lambda d:d['vix'][0].update(as_of_date='2000-01-03'))
        with self.assertRaisesRegex(ValueError,'VIX context'):daily.validate_exports(self.data,DAY)

    def test_incomplete_quotes_and_incorrect_union_are_rejected(self):
        self.change('etf_monitor',lambda d:d['products']['QQQ'].update(close=None))
        with self.assertRaisesRegex(ValueError,'Incomplete ETF'):daily.validate_exports(self.data,DAY)
        write_output(self.data/'etf_monitor.json',read(ROOT/'data/etf_monitor.json'))
        self.change('fixed_screeners',lambda d:d['union'].update(count=99))
        with self.assertRaisesRegex(ValueError,'union is inconsistent'):daily.validate_exports(self.data,DAY)

    def test_hover_average_or_missing_chart_is_rejected(self):
        path=self.data/'screener_charts'/self.version/(self.symbol+'.json')
        chart=read(path);chart['bars'][-1]['ema20']+=1;write_output(path,chart)
        with self.assertRaisesRegex(ValueError,'Hover chart differs'):daily.validate_exports(self.data,DAY)
        path.unlink()
        with self.assertRaises(FileNotFoundError):daily.validate_exports(self.data,DAY)

    def test_extra_martin_screen_is_rejected(self):
        self.change('martin_screeners',lambda d:d['presets'].update(intraday={'count':0,'symbols':[]}))
        with self.assertRaisesRegex(ValueError,'Unexpected Martin screener presets'):
            daily.validate_exports(self.data,DAY)


class DailyRunTests(unittest.TestCase):
    def setUp(self):
        context_patch=patch.object(daily,'refresh_context',return_value=read(ROOT/'data/snapshot.json'))
        self.context=context_patch.start();self.addCleanup(context_patch.stop)
        temp=TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.store=Path(temp.name)/'private';self.store.mkdir()
        (self.store/'market_history.sqlite3').touch()
        self.manifest=read(ROOT/'data/market_overview.json')['meta']
        write_output(self.store/'latest.json',{'as_of_date':DAY,'version':self.manifest['eod_version']})

    def test_failed_build_preserves_previous_pointer(self):
        pointer=self.store/'daily-latest.json'
        write_output(pointer,{'as_of_date':'2000-01-03','directory':'keep previous release'})
        before=pointer.read_bytes()
        with patch.object(daily,'run_screeners',side_effect=ValueError('upstream failed')):
            with self.assertRaisesRegex(ValueError,'upstream failed'):daily.run(self.store,now=NOW)
        self.assertEqual(pointer.read_bytes(),before)
        self.assertEqual(list((self.store/'daily-staging').iterdir()),[])

    def test_validation_failure_keeps_previous_release(self):
        pointer=self.store/'daily-latest.json'
        write_output(pointer,{'as_of_date':'2000-01-03','directory':'keep previous release'})
        before=pointer.read_bytes()
        with patch.object(daily,'run_screeners'), patch.object(daily,'run_martin'), \
                patch.object(daily,'build_overview',return_value={}), \
                patch.object(daily,'validate_exports',side_effect=ValueError('mixed sessions')):
            with self.assertRaisesRegex(ValueError,'mixed sessions'):daily.run(self.store,now=NOW)
        self.assertEqual(pointer.read_bytes(),before)
        self.assertFalse((self.store/'daily-releases').exists())
        self.assertEqual(list((self.store/'daily-staging').iterdir()),[])

    def test_success_switches_once_and_retry_skips_fetching(self):
        version=self.manifest['eod_version']
        audit={'as_of_date':DAY,'eod_version':version,'files':{'data.json':'sha256'},
               'martin_methodology_id':daily.MARTIN_METHOD,'regime_methodology_id':read(daily.REGIME_CONFIG)['methodology_id']}
        started_wall=datetime.now(timezone.utc)
        with patch.object(daily,'run_screeners') as build, patch.object(daily,'run_martin'), \
                patch.object(daily,'build_overview',return_value={}), patch.object(daily,'validate_exports',return_value=audit):
            first=daily.run(self.store,now=NOW)
            second=daily.run(self.store,now=NOW)
            self.assertEqual(build.call_count,1);self.assertEqual(self.context.call_count,1)
            self.assertEqual(self.context.call_args.kwargs['us_session'],DAY)
        finished_wall=datetime.now(timezone.utc)
        self.assertEqual(first['status'],'built');self.assertEqual(second['status'],'already_current')
        receipt=read(Path(first['directory'])/'receipt.json')
        self.assertFalse(receipt['deployment_performed'])
        self.assertEqual(receipt['started_at'],NOW.isoformat())
        # Completion is wall-clock time, independent of the simulated session clock.
        completed=datetime.fromisoformat(receipt['completed_at'])
        self.assertLessEqual(started_wall,completed)
        self.assertLessEqual(completed,finished_wall)
        self.assertEqual(read(self.store/'daily-latest.json')['files'],audit['files'])

    def test_bad_context_stops_before_paid_market_requests(self):
        self.context.return_value={'vix':[{'as_of_date':'2000-01-03','price':20}]}
        with patch.object(daily,'run_screeners') as build:
            with self.assertRaisesRegex(ValueError,'VIX context'):
                daily.run(self.store,now=NOW)
            build.assert_not_called()

    def test_checksum_failure_does_not_fetch_or_replace_release(self):
        release=self.store/'daily-releases'/'previous';release.mkdir(parents=True)
        pointer=self.store/'daily-latest.json'
        write_output(pointer,{'as_of_date':DAY,'eod_version':self.manifest['eod_version'],
                              'export_schema_version':daily.EXPORT_SCHEMA_VERSION,
                              'martin_methodology_id':daily.MARTIN_METHOD,'regime_methodology_id':read(daily.REGIME_CONFIG)['methodology_id'],
                              'diagnostic_methodology_id':read(daily.DIAGNOSTIC_CONFIG)['methodology_id'],
                              'directory':'daily-releases/previous','files':{'data.json':'expected'}})
        before=pointer.read_bytes()
        with patch.object(daily,'validate_exports',return_value={'files':{'data.json':'changed'}}), \
                patch.object(daily,'run_screeners') as build:
            with self.assertRaisesRegex(ValueError,'checksum mismatch'):daily.run(self.store,now=NOW)
            build.assert_not_called()
        self.assertEqual(pointer.read_bytes(),before)

    def test_unseeded_store_does_not_start_first_import(self):
        (self.store/'latest.json').unlink()
        with patch.object(daily,'run_screeners') as build:
            with self.assertRaisesRegex(ValueError,'no cold import'):daily.run(self.store,now=NOW)
            build.assert_not_called()

    def test_same_session_export_upgrade_reuses_validated_non_etf_data(self):
        release=self.store/'daily-releases'/'previous'
        (release/'data').mkdir(parents=True)
        write_output(release/'data'/'snapshot.json',{'source':'saved'})
        audit={'as_of_date':DAY,'eod_version':self.manifest['eod_version'],'files':{'snapshot.json':'saved'},
               'martin_methodology_id':daily.MARTIN_METHOD,'regime_methodology_id':read(daily.REGIME_CONFIG)['methodology_id']}
        write_output(self.store/'daily-latest.json',{**audit,'diagnostic_methodology_id':read(daily.DIAGNOSTIC_CONFIG)['methodology_id'],
                                                      'directory':'daily-releases/previous'})
        with (
            patch.object(daily,'run_screeners') as screeners,
            patch.object(daily,'run_martin') as martin,
            patch.object(daily,'build_monitor',return_value={'new':'monitor'}),
            patch.object(daily,'build_narratives',return_value={'new':'narratives'}),
            patch.object(daily,'build_overview',return_value={}),
            patch.object(daily,'validate_exports',return_value=audit),
        ):
            rebuilt=daily.run(self.store,now=NOW)
            self.context.assert_not_called()
            screeners.assert_not_called()
            martin.assert_not_called()
        data=Path(rebuilt['directory'])/'data'
        self.assertEqual(read(data/'snapshot.json'),{'source':'saved'})
        self.assertEqual(read(data/'etf_narratives.json'),{'new':'narratives'})
        self.assertEqual(read(self.store/'daily-latest.json')['export_schema_version'],daily.EXPORT_SCHEMA_VERSION)

    def test_model_change_rebuilds_an_existing_eod_release(self):
        pointer=self.store/'daily-latest.json'
        write_output(pointer,{'as_of_date':DAY,'eod_version':self.manifest['eod_version'],
                              'regime_methodology_id':'etf-market-regime-v4','directory':'daily-releases/older',
                              'files':{}})
        before=pointer.read_bytes()
        with patch.object(daily,'run_screeners',side_effect=ValueError('new model build started')) as build:
            with self.assertRaisesRegex(ValueError,'new model build started'):daily.run(self.store,now=NOW)
            build.assert_called_once()
        self.assertEqual(pointer.read_bytes(),before)

    def test_martin_schema_change_rebuilds_the_same_eod_release(self):
        pointer=self.store/'daily-latest.json'
        write_output(pointer,{'as_of_date':DAY,'eod_version':self.manifest['eod_version'],
                              'regime_methodology_id':read(daily.REGIME_CONFIG)['methodology_id'],
                              'martin_methodology_id':'martin-massive-v1','directory':'daily-releases/older',
                              'files':{}})
        before=pointer.read_bytes()
        with patch.object(daily,'run_screeners',side_effect=ValueError('EOD schema rebuild started')) as build:
            with self.assertRaisesRegex(ValueError,'EOD schema rebuild started'):daily.run(self.store,now=NOW)
            build.assert_called_once()
        self.assertEqual(pointer.read_bytes(),before)


if __name__=='__main__':unittest.main()
