from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import pandas as pd
from scripts.momentum_followthrough import archive,evaluate


class MomentumCohortTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.store=Path(self.temp.name)
        self.days=pd.bdate_range('2026-01-05',periods=30).strftime('%Y-%m-%d').tolist();self.day=self.days[-1]
        self.payload={'meta':{'as_of_date':self.days[0],'eod_version':self.days[0]+'-'+'a'*32,'benchmark':'SPY','common_filters':{'adr20_gt':4}},
                      'presets':{h:{'symbols':['A','B'],'count':2} for h in ('1w','1m','3m','6m')},
                      'union':{'symbols':['A','B'],'count':2},'rows':[{'symbol':'A'},{'symbol':'B'}]}
        self.current=deepcopy(self.payload);self.current['meta']['as_of_date']=self.day;self.current['meta']['eod_version']=self.day+'-'+'b'*32
        self.charts={s:{'symbol':s,'as_of_date':self.day,'bars':[{'date':d,'o':100,'c':c} for d in self.days]} for s,c in [('A',120),('B',80),('SPY',101)]}
        self.capture=datetime(2026,1,5,22,tzinfo=timezone.utc)

    def result(self):return evaluate(self.store,self.current,self.charts.get,self.days)

    def test_completed_actual_cohort_uses_following_open_and_deduplicated_union(self):
        archive(self.store,self.payload,self.capture)
        value=self.result()['horizons']['21'];union=value['presets']['union']
        self.assertEqual(value['entry_date'],self.days[1]);self.assertEqual(value['exit_date'],self.days[21])
        self.assertEqual(union['mean_return_pct'],0);self.assertEqual(union['positive_share_pct'],50)
        self.assertEqual(union['excess_spy_pp'],-1);self.assertEqual(union['selected_count'],2)

    def test_missing_loser_cannot_inflate_the_cohort_result(self):
        archive(self.store,self.payload,self.capture)
        self.charts['B']['bars']=[b for b in self.charts['B']['bars'] if b['date']!=self.days[21]]
        result=self.result()['horizons']['21']
        self.assertEqual(result['status'],'incomplete_prices')
        self.assertIsNone(result['presets']['union']['mean_return_pct'])
        self.assertEqual(result['presets']['union']['missing_count'],1)

    def test_late_initialized_historical_selection_is_not_live_evidence(self):
        archive(self.store,self.payload,datetime(2026,2,1,tzinfo=timezone.utc))
        result=self.result();self.assertEqual(result['status'],'collecting_history')
        self.assertEqual(result['late_capture_cohorts'],1)
        self.assertEqual(result['horizons']['21']['presets'],{})

    def test_unfinished_labels_and_different_rules_are_not_used(self):
        archive(self.store,self.current,self.capture)
        self.assertEqual(self.result()['horizons']['5']['status'],'collecting_history')
        self.current['meta']['common_filters']['adr20_gt']=5
        self.assertEqual(self.result()['archive_cohorts'],0)

    def test_capture_is_immutable_and_hover_export_does_not_change_identity(self):
        a=archive(self.store,self.payload,self.capture)
        self.payload['meta']['hover_chart_sessions']=126
        b=archive(self.store,self.payload,datetime(2026,2,1,tzinfo=timezone.utc))
        self.assertEqual(a['recorded_at'],b['recorded_at'])
        self.payload['rows'][0]['symbol']='CHANGED'
        with self.assertRaisesRegex(ValueError,'changed after capture'):archive(self.store,self.payload,self.capture)

    def test_empty_cohort_and_nonfinite_price_are_not_zero_returns(self):
        self.payload['presets']['1w']['symbols']=[];self.payload['presets']['1w']['count']=0
        archive(self.store,self.payload,self.capture)
        self.charts['A']['bars'][21]['c']=float('nan')
        result=self.result()['horizons']['21']['presets']
        self.assertEqual(result['1w']['status'],'no_hits');self.assertIsNone(result['1w']['mean_return_pct'])
        self.assertEqual(result['union']['status'],'missing_prices')

    def test_tampered_archive_is_rejected_and_no_hits_is_not_a_performance_score(self):
        for preset in self.payload['presets'].values():preset.update(symbols=[],count=0)
        self.payload['union'].update(symbols=[],count=0);self.payload['rows']=[]
        archive(self.store,self.payload,self.capture)
        self.assertEqual(self.result()['status'],'no_hits')
        import json
        path=next((self.store/'momentum-cohorts').glob('*/*.json'))
        record=json.loads(path.read_text());record['payload']['union']['symbols']=['A']
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError,'integrity mismatch'):self.result()
