import json
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from scripts.extend_calibration_archive import extend
from scripts.calibrate_market_history import read_series


class ArchiveExtensionTests(unittest.TestCase):
    def test_adjusted_download_with_future_split_is_not_adjusted_twice(self):
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt), TemporaryDirectory() as directory:
                store=Path(directory);prices=store/'calibration/prices';prices.mkdir(parents=True)
                import pandas as pd
                days=pd.bdate_range('2026-11-02',periods=12).strftime('%Y-%m-%d').tolist()
                archive=pd.DataFrame({'date':days[:-1], 'o':50.,'h':51.,'l':49.,'c':50.,'v':2000.})
                archive['t']=[int(pd.Timestamp(d,tz='America/New_York').timestamp()*1000) for d in archive.date]
                archive.to_csv(prices/'SPY.csv',index=False)
                if corrupt:archive.loc[0,'c']=49.5
                archive.to_csv(prices/'A.csv',index=False)
                manifest={'version':'revision','as_of_date':days[-1]}
                revision=store/'snapshots/revision';revision.mkdir(parents=True)
                (revision/'splits.json').write_text(json.dumps({'complete':True,'start':days[1],'end':days[-1],'events':{'A':[[days[-1],.5]]}}))
                with closing(sqlite3.connect(store/'market_history.sqlite3')) as db:
                    db.execute('CREATE TABLE sessions(session TEXT)')
                    db.executemany('INSERT INTO sessions VALUES (?)',[(d,) for d in days[1:]])
                    db.execute('CREATE TABLE bars(symbol TEXT,session TEXT,o REAL,h REAL,l REAL,c REAL,v REAL,vw REAL)')
                    for symbol in ['SPY','A']:
                        for d in days[1:]:
                            c=100 if symbol=='A' and d!=days[-1] else 50
                            db.execute('INSERT INTO bars VALUES (?,?,?,?,?,?,?,?)',(symbol,d,c,c*1.02,c*.98,c,1000,None))
                    db.commit()
                if corrupt:
                    # A changed old anchor cannot be mistaken for an already adjusted split.
                    archive.loc[1,'c']=49.5;archive.to_csv(prices/'A.csv',index=False)
                    with self.assertRaisesRegex(ValueError,'Inconsistent historical'):
                        extend(store,manifest)
                else:
                    result=extend(store,manifest)
                    self.assertEqual(result['previously_adjusted_splits'],['A'])
                    final=read_series(prices/'A.csv')
                    self.assertEqual(final.c.tolist(),[50]*12)
                    self.assertEqual(final.v.iloc[0],2000)

    def test_incremental_split_adjustment_is_applied_once_without_network(self):
        with TemporaryDirectory() as directory:
            store=Path(directory);prices=store/'calibration/prices';prices.mkdir(parents=True)
            # Archive ends before a two-for-one split; the raw store contains
            # old-price shares before the split and new-price shares after it.
            for symbol in ['SPY','A']:
                (prices/f'{symbol}.csv').write_text('o,h,l,c,v,t\n100,101,99,100,1000,1794891600000\n')
            manifest={'version':'revision','as_of_date':'2026-11-18'}
            revision=store/'snapshots/revision';revision.mkdir(parents=True)
            (revision/'splits.json').write_text(json.dumps({'complete':True,'start':'2026-11-17','end':'2026-11-18','events':{'A':[['2026-11-18',.5]]}}))
            with closing(sqlite3.connect(store/'market_history.sqlite3')) as db:
                db.execute('CREATE TABLE sessions(session TEXT)')
                db.executemany('INSERT INTO sessions VALUES (?)',[('2026-11-17',),('2026-11-18',)])
                db.execute('CREATE TABLE bars(symbol TEXT,session TEXT,o REAL,h REAL,l REAL,c REAL,v REAL,vw REAL)')
                for symbol in ['SPY','A']:
                    db.execute('INSERT INTO bars VALUES (?,?,?,?,?,?,?,?)',(symbol,'2026-11-17',100,101,99,100,1000,None))
                    c=51 if symbol=='A' else 102
                    db.execute('INSERT INTO bars VALUES (?,?,?,?,?,?,?,?)',(symbol,'2026-11-18',c,c+1,c-1,c,1000,None))
                db.commit()
            result=extend(store,manifest)
            self.assertEqual(result['status'],'extended')
            first=read_series(prices/'A.csv')
            self.assertEqual(first.c.tolist(),[50,51])
            self.assertEqual(first.v.tolist(),[2000,1000])
            self.assertEqual(extend(store,manifest)['status'],'already_current')
            self.assertEqual(read_series(prices/'A.csv').c.tolist(),[50,51])
            corrected={**manifest,'version':'corrected'}
            (store/'snapshots/corrected').mkdir()
            (store/'snapshots/corrected/splits.json').write_bytes((revision/'splits.json').read_bytes())
            with closing(sqlite3.connect(store/'market_history.sqlite3')) as db:
                db.execute("UPDATE bars SET o=52,h=53,l=51,c=52 WHERE symbol='A' AND session='2026-11-18'")
                db.commit()
            self.assertEqual(extend(store,corrected)['status'],'extended')
            self.assertEqual(read_series(prices/'A.csv').c.tolist(),[50,52])


if __name__=='__main__':unittest.main()
