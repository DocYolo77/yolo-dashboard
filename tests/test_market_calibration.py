import unittest

import pandas as pd

from scripts.calibrate_market_scores import forward_outcomes, split_sample, threshold_diagnostic


class MarketCalibrationTests(unittest.TestCase):
    def test_forward_labels_exclude_current_day_and_require_complete_horizon(self):
        close=pd.Series([100.,100.,100.,100.])
        low=pd.Series([1.,95.,90.,99.])
        labels=forward_outcomes(close,low,2)
        self.assertAlmostEqual(labels.adverse_excursion.iloc[0],-10)
        self.assertAlmostEqual(labels.adverse_excursion.iloc[1],-10)
        self.assertTrue(pd.isna(labels.adverse_excursion.iloc[2]))
        self.assertTrue(pd.isna(labels['return'].iloc[3]))

    def test_chronological_holdout_purges_labels_crossing_its_boundary(self):
        frame=pd.DataFrame({'value':range(200)})
        train,validation=split_sample(frame,21)
        self.assertEqual(train.index[-1],98)
        self.assertEqual(validation.index[0],120)
        self.assertLess(train.index[-1]+21,validation.index[0])

    def test_validation_labels_cannot_change_selected_training_candidate(self):
        frame=pd.DataFrame({'score':[float(i%100) for i in range(300)],
                            'adverse_excursion':[-10 if i%100<40 else -1 for i in range(300)]})
        first=threshold_diagnostic(frame,'score',40)
        frame.loc[180:,'adverse_excursion']=-20
        second=threshold_diagnostic(frame,'score',40)
        self.assertEqual(first['training_only_candidate'],second['training_only_candidate'])
        self.assertFalse(first['promotion_allowed'])
        self.assertIn('fixed_current_cohort_not_point_in_time_membership',first['not_promoted_reasons'])

    def test_overlapping_daily_labels_are_not_counted_as_independent_windows(self):
        frame=pd.DataFrame({'score':[10.]*100,'adverse_excursion':[-10.,-1.]*50})
        report=threshold_diagnostic(frame,'score',40)
        self.assertEqual(report['training_disjoint_windows'],1)
        self.assertEqual(report['validation_disjoint_windows'],1)
        self.assertFalse(report['promotion_allowed'])


if __name__=='__main__':unittest.main()
