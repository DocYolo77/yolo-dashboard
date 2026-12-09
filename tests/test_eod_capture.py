import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zoneinfo import ZoneInfo

from scripts.import_eod_capture import CapturedMassive
from scripts.build_eod_snapshot import DataError


class CaptureTests(unittest.TestCase):
    def capture(self, root):
        def save(name, rows):
            with (root/name).open('w',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            return {'file':name,'rows':len(rows),'sha256':sha256((root/name).read_bytes()).hexdigest()}
        stamp=int(datetime(2026,11,27,tzinfo=ZoneInfo('America/New_York')).timestamp()*1000)
        bar=save('bars.csv',[{'T':'QQQ','o':100,'h':102,'l':99,'c':101,'v':10000,'vw':100.5,'t_2':stamp}])
        tickers=save('tickers.csv',[{'ticker':'A','name':'Alpha, Inc.','primary_exchange':'XNAS','type':'CS','active':1},
                                     {'ticker':'SPY','name':'ETF','primary_exchange':'ARCX','type':'ETF','active':1}])
        splits=save('splits.csv',[{'id':'split','ticker':'A','execution_date':'2026-11-20','split_from':1,'split_to':8}])
        manifest={'schema_version':1,'bars_adjusted':False,'include_otc':False,'as_of_date':'2026-11-27',
                  'bars':[{**bar,'date':'2026-11-27'}],
                  'universe':{'date':'2026-11-27','complete':True,'pages':[{**tickers,'next':False}]},
                  'splits':{'start':'2025-01-30','end':'2026-11-27','complete':True,'pages':[splits]}}
        (root/'manifest.json').write_text(json.dumps(manifest))
        return manifest

    def test_capture_preserves_real_values_and_quoted_names_without_extra_split_adjustment(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);self.capture(root);source=CapturedMassive(root)
            self.assertEqual(source.bars('2026-11-27')['results'][0]['c'],101.)
            self.assertEqual(source.universe('2026-11-27')['A']['name'],'Alpha, Inc.')
            self.assertNotIn('SPY',source.universe('2026-11-27'))
            self.assertEqual(list(source.splits('2025-01-30','2026-11-27'))[0]['split_to'],8.)

    def test_tampered_counts_incomplete_pages_and_wrong_dates_are_rejected(self):
        for failure in ('tamper','count','page','date','adjusted'):
            with self.subTest(failure=failure), TemporaryDirectory() as tmp:
                root=Path(tmp);manifest=self.capture(root)
                if failure=='tamper':(root/'bars.csv').write_text('tampered')
                if failure=='count':manifest['bars'][0]['rows']=2
                if failure=='page':manifest['universe']['pages'][0]['next']=True
                if failure=='date':manifest['bars'][0]['date']='2026-11-25'
                if failure=='adjusted':manifest['bars_adjusted']=True
                (root/'manifest.json').write_text(json.dumps(manifest))
                with self.assertRaises(DataError):
                    source=CapturedMassive(root)
                    source.bars('2026-11-25' if failure=='date' else '2026-11-27')
                    source.universe('2026-11-27')


if __name__=='__main__':unittest.main()
