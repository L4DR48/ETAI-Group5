"""Run from the project root with python -m unittest discover -s tests."""
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

from src.cleaning import TARGET, rebuild_rolling_spend
from src.data import mark_rolling_spend_missing, past_repeat_features
from src.preprocessing import NumericPipeline
from src.validation import time_folds


class HistoryTests(unittest.TestCase):
    def test_smoothing_uses_only_completed_labels(self):
        day = pd.Timestamp("2024-07-01")
        labelled = pd.DataFrame({
            "customer_id": [1, 1, 2, 1, 1],
            "purchase_date": [day - pd.Timedelta(days=d) for d in (90, 91, 120, 0, -4)],
            TARGET: [0, 1, 0, 1, 1],
        })
        rows = pd.DataFrame({"customer_id": [1, 3], "purchase_date": [day, day]}, index=[9, 2])
        result = past_repeat_features(rows, labelled, smoothing=2)
        self.assertEqual(result.index.tolist(), [9, 2])
        self.assertEqual(result.past_labels_known.tolist(), [1, 0])
        np.testing.assert_allclose(result.past_repeat_rate, [2 / 3, 0.5])
        labelled.loc[[0, 3, 4], TARGET] = [1, 0, 0]
        pd.testing.assert_frame_equal(result, past_repeat_features(rows, labelled, smoothing=2))
        cold = past_repeat_features(rows, labelled.iloc[:0], smoothing=0)
        self.assertTrue(cold.past_repeat_rate.eq(0.5).all())

    def test_annual_balance_requires_consistent_earlier_history(self):
        row = pd.DataFrame({
            "ID": [10], "customer_id": [7], "purchase_date": ["2025-01-01"],
            "prior_purchase_count": [10], "purchase_count_365d": [4],
            "prior_total_spend": [1500.0], "spend_365d": [np.nan],
            "purchase_count_180d": [2], "spend_180d": [500.0],
        }, index=[42])
        anchor = pd.DataFrame({
            "ID": [6], "customer_id": [7], "purchase_date": ["2024-01-01"],
            "prior_purchase_count": [5], "prior_total_spend": [600.0], "Total a Pagar": [200.0],
        })

        def recover(history, data=row):
            cleaned, audit = mark_rolling_spend_missing(data, history, windows=(365,))
            return rebuild_rolling_spend(cleaned, audit).at[42, "spend_365d"]

        self.assertEqual(recover(anchor), 700)
        self.assertEqual(recover(anchor, row.assign(spend_365d=1e9)), 700)
        self.assertTrue(np.isnan(row.at[42, "spend_365d"]))
        # 2024 is a leap year: 2 January is exactly 365 days earlier and is inside the window.
        for change in ({"purchase_date": "2024-01-02"}, {"purchase_date": "2025-01-02"},
                       {"customer_id": 8}, {"prior_purchase_count": 4}, {"Total a Pagar": -1},
                       {"prior_total_spend": 1100.0}):
            with self.subTest(change=change):
                self.assertTrue(np.isnan(recover(anchor.assign(**change))))
        self.assertTrue(np.isnan(recover(pd.concat([anchor, anchor.assign(ID=9)]))))
        self.assertTrue(np.isnan(recover(anchor.drop(columns="prior_total_spend"))))

    def test_only_imputed_amounts_are_bounded(self):
        data = pd.DataFrame({"spend_180d": [1., 3., 10., 130., 1.],
                             "spend_365d": [10., 100., 200., np.nan, np.nan],
                             "prior_total_spend": [20., 200., 400., 400., 50.]})
        pipe = NumericPipeline([("scale", RobustScaler()), ("impute", SimpleImputer())])
        pipe.set_output(transform="pandas")
        for fitted in (pipe.fit(data), clone(pipe).fit(data.iloc[:3])):
            values = fitted["scale"].inverse_transform(fitted.transform(data))
            np.testing.assert_allclose(values[:, 1], [10, 100, 200, 130, 50])
        trained = pipe.fit_transform(data)
        pd.testing.assert_frame_equal(trained, pipe.transform(data))

    def test_selector_holdout_keeps_dates_together_and_purges_labels(self):
        dates = pd.Series(pd.date_range("2020-01-01", periods=20, freq="30D").repeat(3))
        for train, val, history in time_folds(dates, 1, 0.74, 90):
            start = dates.iloc[val].min()
            self.assertLess(dates.iloc[train].max() + pd.Timedelta(days=90), start)
            self.assertTrue(dates.iloc[history].lt(start).all())
            self.assertEqual((dates.iloc[val] == start).sum(), 3)


if __name__ == "__main__":
    unittest.main()
