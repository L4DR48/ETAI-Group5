"""Temporal safeguards for the repurchase classifier. Run with unittest discover."""
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from predict import main as predict_main, prediction_paths

from src.data import LABEL, add_candidate_features
from src.evaluate import evaluate_folds
from src.validation import Fold


class Version13Tests(unittest.TestCase):
    def test_calendar_cost_and_history_are_row_independent(self):
        rows = pd.DataFrame({
            "customer_id": [7, 7, 8], "purchase_date": ["2024-01-22", "2023-08-03", "2024-01-22"],
            "Custo": [25, 30, np.nan], "Total Liquido": [100, 0, 40], "Total Imp_": 0,
            "days_since_previous_purchase": 20, "prior_mean_gap_days": 10, "prior_purchase_count": 2,
            "spend_90d": 1, "spend_180d": 2, "spend_365d": 12,
            "purchase_count_90d": 1, "purchase_count_180d": 2,
        }, index=[12, 4, 17])
        customers = pd.DataFrame({"customer_id": [7, 8], "island": [1, 2]})
        # The second historical purchase is exactly 90 days old. Only the first counts.
        history = pd.DataFrame({"customer_id": [7] * 4, LABEL: [1, 0, 1, 0],
                                "purchase_date": ["2023-01-22", "2023-10-24", "2024-01-23", None]})
        full = add_candidate_features(rows, customers, labelled=history)
        alone = add_candidate_features(rows.iloc[[0]], customers, labelled=history)
        pd.testing.assert_frame_equal(full.iloc[[0]], alone)
        self.assertEqual(full.index.tolist(), [12, 4, 17])
        self.assertEqual(full.at[12, "purchase_weekday"], "0")
        self.assertEqual(full.at[12, "purchase_month_category"], "1")
        self.assertAlmostEqual(full.at[12, "peak_distance"], 1)
        self.assertAlmostEqual(full.at[12, "alignment"], 0.5)
        self.assertEqual(full.at[17, "alignment"], 0)
        np.testing.assert_allclose(full.cost_fraction, [0.25, 0, 0])
        np.testing.assert_allclose(full.spend_pace_ratio, 0.5)

    def test_outer_labels_do_not_select_their_own_threshold(self):
        def fold(start):
            x = pd.DataFrame({"x": [0, 1]}, index=[start, start + 1])
            y = pd.Series([0, 1], index=x.index)
            return Fold(x, y, x, y)

        def predictions(split, values):
            p = pd.Series(values, index=split.y_val.index)
            return [(p, p)]

        outer, inner = fold(10), fold(1)
        scores = [predictions(outer, [0.4, 0.5]), predictions(inner, [0.2, 0.3])]
        config = {"optimize": True, "grid": {"low": 0.1, "high": 0.9, "step": 0.1}}
        with patch("src.evaluate.fit_predict_folds", side_effect=scores):
            table, _, final = evaluate_folds(None, [outer], ["f1"], "f1", config, inner=[[inner]])
        self.assertAlmostEqual(table.loc[0, "threshold"], 0.3)
        self.assertAlmostEqual(table.loc[0, "f1"], 2 / 3)
        self.assertAlmostEqual(final, 0.5)


class PredictionPathTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "test.csv"
        self.orders = self.root / "orders.csv"
        self.submission = self.root / "official.csv"
        self.spend = self.root / "official_spend.csv"
        self.config = {
            "data": {"test_path": str(self.source), "train_path": str(self.root / "train.csv"),
                     "customers_path": str(self.root / "customers.csv")},
            "output": {"model_path": str(self.root / "model.joblib"), "submission_path": str(self.submission),
                       "regression_predictions_path": str(self.spend)},
        }

    def test_custom_exports_leave_official_paths_reserved(self):
        self.assertEqual(prediction_paths(self.config), (self.source, self.submission, self.spend))
        self.assertEqual(prediction_paths(self.config, self.orders),
                         (self.orders, self.root / "orders_predictions.csv", self.root / "orders_predictions_regression.csv"))
        out = self.root / "forecast.csv"
        self.assertEqual(prediction_paths(self.config, self.source, out)[2], self.root / "forecast_regression.csv")
        other = self.root / "spend.csv"
        self.assertEqual(prediction_paths(self.config, self.orders, out, other), (self.orders, out, other))

    def test_output_collisions_are_rejected(self):
        out = self.root / "out.csv"
        for a, b in [(self.submission, None), (self.spend, None), (out, self.submission), (out, self.spend),
                     (self.orders, None), (out, self.orders), (out, self.source), (out, self.root / "dir/../out.csv")]:
            with self.subTest(outputs=(a, b)), self.assertRaises(ValueError):
                prediction_paths(self.config, self.orders, a, b)

    def test_missing_model_never_pairs_fresh_decisions_with_stale_spend(self):
        config_path = self.root / "config.yaml"
        config_path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        self.submission.write_text("prior decisions", encoding="utf-8")
        self.spend.write_text("prior spend", encoding="utf-8")
        with patch("predict.load_artifacts", return_value={"bundle": {}, "regression": None}), \
                patch("sys.stderr", new_callable=StringIO) as stderr, self.assertRaises(SystemExit):
            predict_main(["--config", str(config_path)])
        self.assertIn("No files were written", stderr.getvalue())
        self.assertEqual(self.submission.read_text(encoding="utf-8"), "prior decisions")
        self.assertEqual(self.spend.read_text(encoding="utf-8"), "prior spend")
