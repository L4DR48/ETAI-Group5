"""Run from the project root with python -m unittest discover -s tests."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

from src.cleaning import SPEND, TARGET, rebuild_rolling_spend
from src.data import mark_prior_maximum_missing, mark_rolling_spend_missing, past_repeat_features
from src.evaluate_regression import evaluate_folds, fallback_settings, to_euros
from src.model import MultiSelectorVote
from src.preprocessing import NEEDS_PAST_PURCHASES, NumericPipeline, build_preprocessor, load_config
from src.results import regression_scoreboard, regression_verdict, save_regression_run, save_scores
from src.validation import Fold, regression_folds, regression_selector_fit_params, spend_targets, time_folds


class SpendForecastTests(unittest.TestCase):
    def test_scoring_uses_training_median_and_the_same_weight_as_prediction(self):
        x = pd.DataFrame({"spend_365d": [800, 0, 0]}, index=[4, 7, 9])
        train = pd.Series([50, 70, 900], index=x.index)
        truth = pd.Series([150, 100, 100], index=x.index)
        rule = {"column": "spend_365d", "divisor": 4, "weight": 0.5}
        fold = Fold(x, train, x, truth)
        model = make_pipeline(DummyRegressor(strategy="constant", constant=100))
        scores, oof = evaluate_folds(model, [fold], ["rmse"], "rmse", rule=rule)
        self.assertEqual(scores.rmse.item(), 0)
        np.testing.assert_allclose(oof, truth)
        model = make_pipeline(DummyRegressor(strategy="constant", constant=-1))
        _, oof = evaluate_folds(model, [fold], ["rmse"], "rmse", rule=rule)
        np.testing.assert_allclose(oof, [200, 70, 70])

    def test_blend_uses_positive_history_after_the_training_fallback(self):
        x = pd.DataFrame({"spend_365d": [800, 800, 0, np.nan, 0, np.nan]})
        raw = np.array([100, -10, 100, 100, -10, 0])
        rule = {"column": "spend_365d", "divisor": 4, "weight": 0.5}
        policy = fallback_settings(rule, pd.Series([50, 70, 900]))
        np.testing.assert_allclose(to_euros(raw, False, x, policy), [150, 200, 100, 100, 70, 70])
        old = {k: v for k, v in policy.items() if k != "weight"}
        np.testing.assert_allclose(to_euros(raw, False, x, old), [100, 200, 100, 100, 70, 70])
        np.testing.assert_allclose(to_euros(raw, False, x, dict(policy, weight=0)),
                                   to_euros(raw, False, x, old))

    def test_rule_weight_is_independent_of_fallback_and_uses_euros(self):
        rule = {"column": "spend_365d", "divisor": 4, "weight": 0.25, "zero_fallback": False}
        train = pd.Series([50, 70])
        x = pd.DataFrame({"spend_365d": [800, 0]})
        policy = fallback_settings(rule, train)
        np.testing.assert_allclose(to_euros(np.log1p([100, 0]), True, x, policy), [125, 0])
        for weight in [-0.1, 1.1, np.nan]:
            with self.assertRaises(ValueError):
                fallback_settings(dict(rule, weight=weight), train)
        with self.assertRaises(ValueError):
            fallback_settings(dict(rule, divisor=0), train)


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

    def test_spend_recovery_stops_at_each_training_boundary(self):
        # ID 70 is recoverable only after the outcome of ID 10 has matured.
        raw = pd.DataFrame({
            "ID": [70, 50, 10, 90, 80], "customer_id": [1, 2, 1, 3, 4],
            "purchase_date": pd.Timestamp("2022-01-01") + pd.to_timedelta([0, 5, 20, 110, 111], unit="D"),
            "Total a Pagar": [12., 3., 25., 4., 7.], "prior_purchase_count": [0, 0, 1, 0, 0],
            "prior_total_spend": [0., 0., 12., 0., 0.], TARGET: [1, 1, 0, 1, 1],
            SPEND: [np.nan, 40., np.nan, 30., 80.],
        })
        inputs = raw.set_index("ID")[["Total a Pagar"]]
        repeat = raw.set_index("ID")[TARGET]

        def split(train, val):
            return Fold(inputs.loc[train], repeat.loc[train], inputs.loc[val], repeat.loc[val])

        cfg = {"label_horizon_days": 90}
        full = spend_targets(raw)
        self.assertEqual(full.at[70], 25.)
        early, late = regression_folds([split([70, 50], [90]), split([70, 50, 10], [80])],
                                       full, raw=raw, cv_config=cfg)
        self.assertEqual(early.y_train.to_dict(), {50: 40.})
        self.assertEqual(late.y_train.to_dict(), {70: 25., 50: 40.})
        self.assertTrue(late.X_train.index.equals(late.y_train.index))
        # An invoice exactly 90 days before validation has an unfinished label.
        with self.assertRaisesRegex(ValueError, "mature"):
            regression_folds([split([70, 50, 10], [90])], full, raw=raw, cv_config=cfg)

    def test_inner_spend_scoring_respects_outer_training_labels(self):
        raw = pd.DataFrame({
            "ID": [11, 12, 13, 14, 15], "customer_id": [2, 1, 3, 1, 4],
            "purchase_date": pd.Timestamp("2022-01-01") + pd.to_timedelta([0, 100, 105, 120, 210], unit="D"),
            "Total a Pagar": [9., 7., 8., 50., 9.], "prior_purchase_count": [0, 0, 0, 1, 0],
            "prior_total_spend": [0., 0., 0., 7., 0.], TARGET: [1, 1, 1, 0, 1],
            SPEND: [10., np.nan, 30., np.nan, 20.],
        })
        x = raw.set_index("ID")[["Total a Pagar"]]
        y = raw.set_index("ID")[TARGET]
        kwargs = {"raw": raw, "cv_config": {"label_horizon_days": 90}}
        full = spend_targets(raw)
        self.assertEqual(full.at[12], 50.)
        outer = Fold(x.iloc[:3], y.iloc[:3], x.iloc[4:], y.iloc[4:])
        inner = Fold(x.iloc[:1], y.iloc[:1], x.iloc[1:3], y.iloc[1:3])
        outer_fit, = regression_folds([outer], full, **kwargs)
        inner_fit, = regression_folds([inner], outer_fit.y_train, **kwargs)
        self.assertEqual(inner_fit.y_val.to_dict(), {13: 30.})

    def test_spend_rfe_positions_follow_filtered_rows_and_verified_labels(self):
        raw = pd.DataFrame({
            "ID": np.arange(100, 140), "customer_id": np.arange(40),
            "purchase_date": pd.date_range("2020-01-01", periods=40, freq="30D"),
            "Total a Pagar": 10., "prior_purchase_count": 0, "prior_total_spend": 0.,
            TARGET: np.tile([1, 0], 20), SPEND: np.tile([20., np.nan], 20),
        })
        # In the first split day 180 is eligible but the confirming invoice on day 210 is not.
        raw.loc[6, SPEND] = np.nan
        raw.loc[7, ["customer_id", "prior_purchase_count", "prior_total_spend"]] = [6, 1, 10.]
        known = spend_targets(raw).dropna()
        cfg = {"label_horizon_days": 90}
        selection = {"enabled": True, "method": "multi_vote"}
        params = regression_selector_fit_params(raw, known.index, cfg, selection)
        dates = raw.set_index("ID").loc[known.index, "purchase_date"]
        self.assertEqual(len(params["select__cv"]), 3)
        for train, val in params["select__cv"]:
            self.assertLess(dates.iloc[train].max() + pd.Timedelta(days=90), dates.iloc[val].min())
        self.assertNotIn(106, known.index[params["select__cv"][0][0]])
        self.assertIn(106, known.index[params["select__cv"][1][0]])
        self.assertEqual(regression_selector_fit_params(raw, known.index, cfg, {"enabled": False}), {})

    def test_rfe_preprocessing_never_sees_internal_validation_labels(self):
        # The outer encoder legitimately uses these labels at refit. RFE must
        # learn its own encoder before it scores a candidate on the later rows.
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.uniform(1, 10, (40, len(NEEDS_PAST_PURCHASES))),
                         columns=list(NEEDS_PAST_PURCHASES))
        X["prior_purchase_count"] = 4
        X["transport_method"] = ["a", "b", "c", "d"] * 10
        X.loc[39, "transport_method"] = "new"
        y = pd.Series(rng.normal(100, 10, len(X)))
        train, val = np.arange(25), np.arange(30, 40)
        config = {"numeric_features": ["prior_mean_purchase_value"], "categorical_features": ["transport_method"],
                  "encoder": "target", "encoder_random_state": 42, "no_history_days": 4000, "no_history_ratio": 10}
        selector = MultiSelectorVote(task="regression", preprocessing=config)
        original = selector._rfe_split
        seen = []

        def capture(x_train, x_val, y_train):
            pair = original(x_train, x_val, y_train)
            seen.append(pair)
            return pair

        def run(target):
            outer = build_preprocessor(config, task="regression").fit_transform(X, target)
            with patch.object(selector, "_rfe_split", side_effect=capture):
                selector._rfe_vote(outer.to_numpy(), target.to_numpy(), [(train, val)], [(X.iloc[train], X.iloc[val])])
            return outer

        baseline = run(y)
        changed = y.copy()
        changed.iloc[val] += 100
        other = run(changed)
        self.assertFalse(baseline.iloc[train].equals(other.iloc[train]))
        pd.testing.assert_frame_equal(seen[0][0], seen[1][0])
        pd.testing.assert_frame_equal(seen[0][1], seen[1][1])
        self.assertAlmostEqual(seen[0][1].loc[39, "categorical__transport_method"], y.iloc[train].mean())

    def test_flagged_maxima_use_only_earlier_purchases_and_defer_repair(self):
        history = pd.DataFrame({
            "customer_id": [7, 7, 7, 8],
            "purchase_date": ["2024-01-01", "2024-01-02", "2024-02-01", "2024-01-01"],
            "Total a Pagar": [10., 30., 999., -1.],
        })
        rows = pd.DataFrame({
            "ID": [10, 11, 12, 13, 14], "customer_id": [7, 7, 7, 8, 7],
            "purchase_date": "2024-02-01", "prior_purchase_count": [2, 3, 3, 1, 2],
            "prior_total_spend": [40.01, 70., 70.02, 5., 40.],
            "prior_max_purchase_value": [999., 999., 999., 999., 30.],
        }, index=[4, 8, 2, 9, 3])
        cleaned, audit = mark_prior_maximum_missing(rows, history, [10, 11, 12, 13])
        self.assertTrue(cleaned.iloc[:4].prior_max_purchase_value.isna().all())
        self.assertEqual(cleaned.at[3, "prior_max_purchase_value"], 30.)
        self.assertEqual(rows.at[4, "prior_max_purchase_value"], 999.)
        self.assertEqual(audit.prior_transactions_found.tolist(), [2, 2, 2, 1])
        # A missing purchase worth 30 cannot change the maximum. At 30.02 it could.
        self.assertEqual(audit.recovery_status.tolist(), [
            "complete_history", "incomplete_but_max_verified", "unresolved", "unresolved",
        ])
        self.assertEqual(audit.verified_maximum.dropna().tolist(), [30., 30.])
        self.assertIn("unusable purchase amount", audit.at[3, "reason"])

    def test_annual_recovery_checks_shorter_spend_without_changing_it(self):
        rows = pd.DataFrame({
            "ID": [10, 11], "customer_id": [7, 8], "purchase_date": "2025-01-01",
            "prior_purchase_count": 4, "prior_total_spend": 100.,
            "purchase_count_180d": 2, "spend_180d": [45., -45.],
            "purchase_count_365d": 2, "spend_365d": np.nan,
        }, index=[12, 5])
        history = pd.DataFrame(columns=["customer_id", "purchase_date", "Total a Pagar"])
        cleaned, audit = mark_rolling_spend_missing(rows, history, windows=(365,))
        pd.testing.assert_frame_equal(cleaned, rows)
        self.assertEqual(audit.ID.tolist(), [10])
        self.assertEqual(audit.at[0, "verified_spend"], 45.)
        self.assertEqual(audit.at[0, "reason"], "verified_missing_annual_spend")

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


class ScoreboardTests(unittest.TestCase):
    def test_local_runs_keep_reviewed_scores_unchanged(self):
        with TemporaryDirectory() as folder:
            shared = Path(folder) / "runs_classification.csv"
            local = Path(folder) / "local" / "runs_classification.csv"
            shared.write_text("run,mean\nreference,0.8\n", encoding="utf-8")
            original = shared.read_bytes()
            for run in ("experiment1", "experiment2"):
                board = save_scores(local, {"run": run, "mean": 0.7}, reference=shared)
            self.assertEqual(list(board.run), ["reference", "experiment1", "experiment2"])
            self.assertEqual(list(pd.read_csv(local).run), ["experiment1", "experiment2"])
            with self.assertRaises(ValueError):
                save_scores(shared, {"run": "oops"}, reference=shared)
            self.assertEqual(shared.read_bytes(), original)


class RegressionReportingTests(unittest.TestCase):
    def test_scoreboard_and_verdict_follow_metric_direction(self):
        metrics = ["rmse", "mae", "r2"]
        for metric in metrics:
            with self.subTest(metric=metric):
                row = dict(data="train", metric=metric, spend_recovery="training_window", gap_rows_as_history=False,
                           model="ridge", tuned=False, log_target=False, spend_log_cap=False, feature_selection="off",
                           std=0.1, rmse=1., mae=1., r2=0.1, untuned=1., floor=1., rule=1.)
                runs = pd.DataFrame([dict(row, run="A", mean=0.1), dict(row, run="B", mean=0.8)])
                board = regression_scoreboard(runs, row, metrics)
                self.assertTrue(board.columns.is_unique)
                self.assertEqual(board.iloc[0]["run"], "B" if metric == "r2" else "A")
                verdict = regression_verdict(metric, board.iloc[0][metric], "rule", 0.4, 0.5)
                self.assertEqual(verdict.count("beats"), 2)

    def test_report_distinguishes_requested_and_actual_tuning(self):
        config = load_config()
        config["regression"]["tuning"]["enabled"] = True
        config["regression"]["model"] = {"type": "linear_regression", "params": {}}
        config["regression"]["selection_metric"] = "r2"
        with TemporaryDirectory() as directory:
            path = save_regression_run(directory, "skipped", config, "", tuning_trials=0)
            report = Path(path).read_text(encoding="utf-8")
            self.assertIn("r2 (higher is better)", report)
            self.assertIn("Tuning: skipped", report)
            self.assertNotIn("Optuna", report)
            config["regression"]["model"] = {"type": "ridge", "params": {}}
            path = save_regression_run(directory, "tuned", config, "", tuning_trials=2)
            self.assertIn("Optuna, 2 trials", Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
