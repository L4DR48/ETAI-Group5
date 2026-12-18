"""Tests for repurchase features, temporal validation and prediction paths."""
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from predict import main as predict_main, prediction_paths
from predict_regression import main as spend_main, spend_paths

from src.client import (calibration_table, campaign, campaign_list, check_history, load_oof,
                        parse_customer_ids, relative_position)
from src.data import LABEL, SPENDING_FEATURES, add_candidate_features
from src.evaluate_classification import evaluate_folds
from src.validation import Fold


class ClassificationTests(unittest.TestCase):
    def test_only_regression_requests_the_four_new_spending_features(self):
        from main import load_config, model_features

        config = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
        classifier = model_features(config)
        regression = {**config["preprocessing"], **config["regression"]["preprocessing"]}
        spend = model_features({**config, "preprocessing": regression})
        self.assertTrue(set(SPENDING_FEATURES).isdisjoint(classifier))
        self.assertEqual(set(spend) - set(classifier),
                         {"annual_sin", "annual_cos", "recent_excess", "historical_pace"})
        self.assertEqual(set(classifier) - set(spend),
                         {"peak_distance", "alignment", "cost_fraction", "purchase_weekday", "purchase_month_category",
                          "country_or_region", "commercial_region"})

    def test_customer_geography_is_looked_up_by_id(self):
        rows = pd.DataFrame({
            "customer_id": [7, 9, 8, 7], "purchase_date": "2024-01-22",
            "Custo": 20, "Total Liquido": 40, "Total Imp_": 0,
            "days_since_previous_purchase": 20, "prior_mean_gap_days": 10, "prior_purchase_count": 2,
            "spend_90d": 1, "spend_180d": 2, "spend_365d": 12,
            "purchase_count_90d": 1, "purchase_count_180d": 2, LABEL: 0,
        }, index=[12, 4, 17, 3])
        profiles = pd.DataFrame({"customer_id": [8, 7], "island": [None, "IS1"],
                                 "country_or_region": ["CT1", "CT2"], "commercial_region": [None, "RG4"]})
        fields = ["country_or_region", "commercial_region"]
        joined = add_candidate_features(rows, profiles, requested_features=fields)
        self.assertTrue(joined.index.equals(rows.index))
        self.assertEqual(joined["country_or_region"].fillna("-").tolist(), ["CT2", "-", "CT1", "CT2"])
        self.assertEqual(joined["commercial_region"].fillna("-").tolist(), ["RG4", "-", "-", "RG4"])
        self.assertEqual(joined["island_missing"].tolist(), [0, 1, 1, 0])
        base = add_candidate_features(rows, profiles, requested_features=["island_missing"])
        pd.testing.assert_frame_equal(joined.drop(columns=fields), base)
        with self.assertRaises(pd.errors.MergeError):
            add_candidate_features(rows, pd.concat([profiles, profiles]), requested_features=fields)

    def test_calendar_cost_and_history_are_row_independent(self):
        rows = pd.DataFrame({
            "customer_id": [7, 7, 8], "purchase_date": ["2024-01-22", "2023-08-03", "2024-01-22"],
            "Custo": [25, 30, np.nan], "Total Liquido": [100, 0, 40], "Total Imp_": 0,
            "days_since_previous_purchase": 20, "prior_mean_gap_days": 10, "prior_purchase_count": 2,
            "spend_90d": 1, "spend_180d": 2, "spend_365d": 12,
            "purchase_count_90d": 1, "purchase_count_180d": 2,
            "purchase_count_365d": 3, "prior_total_spend": 30, "customer_tenure_days": 180,
        }, index=[12, 4, 17])
        customers = pd.DataFrame({"customer_id": [7, 8], "island": [1, 2]})
        # The second historical purchase is exactly 90 days old. Only the first counts.
        history = pd.DataFrame({"customer_id": [7] * 4, LABEL: [1, 0, 1, 0],
                                "purchase_date": ["2023-01-22", "2023-10-24", "2024-01-23", None]})
        full = add_candidate_features(rows, customers, labelled=history)
        forest = add_candidate_features(rows, customers, labelled=history, requested_features=["alignment"])
        pd.testing.assert_frame_equal(forest, full.drop(columns=list(SPENDING_FEATURES)))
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
        np.testing.assert_allclose(full.recent_excess, -3)
        np.testing.assert_allclose(full.historical_pace, 10)
        angle = 2 * np.pi * 21 / 365.25
        self.assertAlmostEqual(full.at[12, "annual_sin"], 12 * np.sin(angle))
        self.assertAlmostEqual(full.at[12, "annual_cos"], 12 * np.cos(angle))
        first = rows.iloc[[0]].assign(spend_365d=0, purchase_count_365d=0, spend_90d=0,
                                      purchase_count_90d=0, prior_total_spend=0, customer_tenure_days=0)
        cold = add_candidate_features(first, customers, labelled=history)
        np.testing.assert_allclose(cold[["annual_sin", "annual_cos", "recent_excess", "historical_pace"]], 0)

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
        with patch("src.evaluate_classification.fit_predict_folds", side_effect=scores):
            table, _, final = evaluate_folds(None, [outer], ["f1"], "f1", config, inner=[[inner]])
        self.assertAlmostEqual(table.loc[0, "threshold"], 0.3)
        self.assertAlmostEqual(table.loc[0, "f1"], 2 / 3)
        self.assertAlmostEqual(final, 0.5)


class ClientTests(unittest.TestCase):
    def test_lime_preserves_the_classified_purchase(self):
        from sklearn.base import BaseEstimator, ClassifierMixin
        from src.explain import lime_explanations

        class Classifier(ClassifierMixin, BaseEstimator):
            def predict_proba(self, X):
                # Each condition changes the probability, even before LIME fits its approximation.
                unseen = X["region"].eq("new").fillna(False).to_numpy(dtype=float)
                p = 0.1 + 0.4 * X["gap"].isna().to_numpy() + 0.3 * unseen
                return np.column_stack([1 - p, p]).astype(float)

        model = Classifier()
        background = pd.DataFrame({"gap": [5., 10., 20., np.nan] * 8, "region": ["a", "b"] * 16})
        purchases = pd.DataFrame({"gap": [np.nan, 10., np.nan], "region": ["new", "a", None]})
        explanations = lime_explanations(model, background, purchases, num_features=2, num_samples=100,
                                         random_state=42)
        np.testing.assert_allclose([e.predict_proba for e in explanations], model.predict_proba(purchases))

    def test_upload_customer_ids_are_whole_numbers(self):
        values = pd.Series([" 007 ", "99999999", "123.0", "9007199254740993"])
        expected = pd.Series([7, 99999999, 123, 9007199254740993], dtype="int64")
        pd.testing.assert_series_equal(parse_customer_ids(values), expected)
        for bad in ["NEW", "", None, "1.5", "inf", "9223372036854775808"]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "customer_id"):
                parse_customer_ids(pd.Series(["7", bad]))

    def test_history_edits_keep_recorded_purchases(self):
        recorded = {"prior_purchase_count": 2, "prior_total_spend": 100,
                    "days_since_previous_purchase": 500, "past_repeat_rate": 0.8}
        for days in (30, 90, 180, 365):
            recorded[f"purchase_count_{days}d"] = recorded[f"spend_{days}d"] = 0
        erased = dict(recorded, prior_purchase_count=0, prior_total_spend=0, days_since_previous_purchase=None)
        self.assertTrue(check_history(erased, recorded))
        self.assertEqual(check_history(erased, erased), [])
        self.assertTrue(check_history(dict(erased, prior_max_purchase_value=90)))
        self.assertEqual(check_history(recorded, dict(recorded, days_since_previous_purchase=-4)), [])
        self.assertTrue(check_history(dict(recorded, days_since_previous_purchase=600), recorded))
        recent = dict(recorded, days_since_previous_purchase=300, purchase_count_365d=1,
                      spend_365d=50, prior_total_spend=150)
        self.assertTrue(check_history(recent, recorded))
        self.assertEqual(check_history(dict(recent, prior_purchase_count=3), recorded), [])

    def test_only_matching_validation_scores_are_loaded(self):
        rows = pd.DataFrame({"model_run": ["a", "a"], "fold": [1, 2], "ID": [1, 2],
                             "label": [1, 0], "probability": [0.7, 0.2]})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scores.csv"
            rows.to_csv(path, index=False)
            pd.testing.assert_frame_equal(load_oof(path, "a"), rows)
            self.assertIsNone(load_oof(path, "b"))
            for bad in (rows.drop(columns="model_run"), rows.assign(model_run=["a", "b"]),
                        rows.assign(probability=[1.2, 0.2]), rows.assign(ID=1)):
                bad.to_csv(path, index=False)
                self.assertIsNone(load_oof(path, "a"))

    def test_campaign_ranks_one_latest_purchase_per_customer(self):
        # The lowest score belongs to an old purchase. Two rows share a date.
        batch = pd.DataFrame({"ID": [3, 5, 2, 1, 4], "customer_id": [20, 30, 10, 10, 20],
                              "purchase_date": ["2026-03-01", "2026-01-02", "2026-02-01",
                                                "2026-01-01", "2026-03-01"],
                              "probability": [0.9, 0.2, 0.8, 0.01, 0.15]})
        validation = pd.DataFrame({"probability": [0.2, 0.2, 0.8, 0.8], "label": [0, 1, 1, 1]})
        for orders in (batch, batch.iloc[::-1]):
            selected, rate, count = campaign(orders, validation, 0.5)
            self.assertEqual(campaign_list(selected)["ID"].tolist(), [4, 5])
            self.assertAlmostEqual(rate, 0.5)
            self.assertAlmostEqual(count, 1)
            everyone, _, _ = campaign(orders, validation, 1)
            self.assertEqual(everyone["ID"].tolist(), [4, 5, 2])
        self.assertEqual(relative_position(0.8, validation), 50)
        self.assertEqual(calibration_table(validation)["rows"].sum(), 4)
        one_group = validation.assign(probability=0.4)
        self.assertEqual(len(calibration_table(one_group)), 1)
        self.assertAlmostEqual(campaign(batch, one_group, 1)[2], 0.75)

    def test_history_window_boundaries_and_impossible_edits(self):
        for recency in [20, 30, 31, 90, 91, 180, 181, 365, 366]:
            values = {"days_since_previous_purchase": recency, "past_repeat_rate": 0.5,
                      "prior_purchase_count": 1, "prior_total_spend": 10}
            for days in (30, 90, 180, 365):
                values[f"purchase_count_{days}d"] = int(recency <= days)
                values[f"spend_{days}d"] = 10 * int(recency <= days)
            self.assertEqual(check_history(values), [])
            for days in (30, 90, 180, 365):
                wrong = {f"purchase_count_{days}d": int(recency > days)}
                self.assertTrue(check_history(values | wrong))
        for edit in ({"spend_30d": 1}, {"past_repeat_rate": None}, {"purchase_count_365d": 0.5},
                     {"days_since_previous_purchase": 20}, {"days_since_previous_purchase": -1}):
            self.assertTrue(check_history(values | edit))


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
        self.assertEqual(prediction_paths(self.config), (self.source, self.submission))
        self.assertEqual(prediction_paths(self.config, self.orders),
                         (self.orders, self.root / "orders_predictions.csv"))
        self.assertEqual(spend_paths(self.config), (self.submission, self.source, self.spend))
        out = self.root / "forecast.csv"
        self.assertEqual(spend_paths(self.config, out, self.orders), (out, self.orders, self.root / "forecast_regression.csv"))
        other = self.root / "spend.csv"
        self.assertEqual(spend_paths(self.config, out, self.orders, other), (out, self.orders, other))

    def test_other_submission_with_default_test_data_cannot_replace_official_spend(self):
        other = self.root / "version13.csv"
        self.assertEqual(spend_paths(self.config, other),
                         (other, self.source, self.root / "version13_regression.csv"))
        self.assertEqual(spend_paths(self.config, self.submission), spend_paths(self.config))
        with self.assertRaises(ValueError):
            spend_paths(self.config, other, output_path=self.spend)

    def test_output_collisions_are_rejected(self):
        out = self.root / "out.csv"
        oof = self.root / "validation.csv"
        self.config["client"] = {"oof_path": str(oof)}
        for target in (oof, self.submission, self.spend, self.orders, self.source):
            with self.subTest(classification=target), self.assertRaises(ValueError):
                prediction_paths(self.config, self.orders, target)
        for target in (oof, self.submission, self.spend, out, self.orders, self.source,
                       self.root / "dir/../out.csv"):
            with self.subTest(spend=target), self.assertRaises(ValueError):
                spend_paths(self.config, out, self.orders, target)

    def test_missing_model_leaves_the_spend_file_untouched(self):
        config_path = self.root / "config.yaml"
        config_path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        self.spend.write_text("prior spend", encoding="utf-8")
        self.source.write_text("ID\n1\n", encoding="utf-8")
        self.submission.write_text("ID,repeat_purchase_90d\n1,1\n", encoding="utf-8")
        with patch("predict_regression.load_artifacts", return_value={"bundle": {}, "regression": None}), \
                patch("sys.stderr", new_callable=StringIO) as stderr, self.assertRaises(SystemExit):
            spend_main(["--config", str(config_path)])
        self.assertIn("No spend model found", stderr.getvalue())
        self.assertEqual(self.spend.read_text(encoding="utf-8"), "prior spend")
