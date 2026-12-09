from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from scripts.nasdaq_membership import parse_book,membership_on,mask


class MembershipTests(unittest.TestCase):
    def test_effective_dates_apply_without_using_future_changes(self):
        books=[{'year':2023,'baseline':['A','B'],'events':{'2023-06-20':{'remove':['B'],'add':['C']}}}]
        self.assertEqual(membership_on(books,'2023-06-19'),{'A','B'})
        self.assertEqual(membership_on(books,'2023-06-20'),{'A','C'})
        dates=pd.Index(['2023-06-19','2023-06-20'])
        actual=mask(books,dates,['A','B','C'])
        self.assertEqual(actual.B.tolist(),[True,False])
        self.assertEqual(actual.C.tolist(),[False,True])
        with self.assertRaisesRegex(ValueError,'No dated Nasdaq membership'):
            membership_on(books,'2022-12-30')

    def test_downloaded_data_cannot_construct_yaml_objects_or_execute_code(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/'history.yaml'
            path.write_text('year: 2023\ntickers_on_Jan_1:\n  - A\nchanges:\n  !!python/object:danger\n')
            with self.assertRaisesRegex(ValueError,'Unsupported membership data'):
                parse_book(path)

    def test_missing_historical_price_columns_are_rejected(self):
        books=[{'year':2023,'baseline':['A','B'],'events':{}}]
        with self.assertRaisesRegex(ValueError,'lacks a price column'):
            mask(books,pd.Index(['2023-01-03']),['A'])


if __name__=='__main__':unittest.main()
