from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from scripts.calibrate_market_history import fixed_splits,read_series,select_candidate,block_bootstrap_difference


class MarketHistoryTests(unittest.TestCase):
    def test_fixed_years_keep_training_and_validation_labels_out_of_later_periods(self):
        dates=pd.bdate_range('2022-01-03','2026-11-19').strftime('%Y-%m-%d')
        frame=pd.DataFrame(index=dates)
        frame['label_end_21']=pd.Series(dates,index=dates).shift(-21)
        split=fixed_splits(frame)
        self.assertGreaterEqual(split['training'].index[0],'2023-01-01')
        self.assertLess(split['training'].label_end_21.max(),'2025-01-01')
        self.assertLess(split['validation'].label_end_21.max(),'2026-01-01')
        self.assertGreaterEqual(split['subsequent_test'].index[0],'2026-01-01')
        self.assertTrue(split['subsequent_test'].label_end_21.notna().all())

    def test_candidate_selection_uses_only_supplied_training_observations(self):
        x=np.tile(np.arange(100,dtype=float),5)
        frame=pd.DataFrame({f'qqq_{k}':x for k in ['trend','breadth','mco','mcsi','high_low']})
        frame['qqq_adverse_21']=np.where(x<35,-10.,-1.)
        chosen,_=select_candidate(frame,'qqq_health')
        self.assertEqual(chosen['cutoff'],35)
        self.assertEqual(chosen['weight_candidate'],0)

    def test_archived_prices_keep_new_york_session_dates_and_reject_invalid_ohlc(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/'stock.csv'
            path.write_text('v,vw,o,c,h,l,t,n\n100,10,10,11,12,9,1641186000000,20\n')
            self.assertEqual(read_series(path).index[0],'2022-01-03')
            path.write_text('v,vw,o,c,h,l,t,n\n100,10,10,11,9,9,1641186000000,20\n')
            with self.assertRaisesRegex(ValueError,'OHLC bounds'):
                read_series(path)


if __name__=='__main__':unittest.main()
