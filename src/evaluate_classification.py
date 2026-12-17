"""Evaluation on prepared time-based folds, with a decision threshold.

The model gives a probability of a repeat purchase; the decision is "repeat" when that
probability is at least the threshold. Threshold metrics (accuracy, precision, recall, F1,
F-beta) depend on it; roc_auc and average_precision use the probabilities and do not.
"""
from functools import partial

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, fbeta_score, precision_score, recall_score, roc_auc_score,
)

PROBABILITY_METRICS = {"roc_auc": roc_auc_score, "average_precision": average_precision_score}
DECISION_METRICS = {
    "accuracy": accuracy_score,
    "balanced_accuracy": balanced_accuracy_score,
    "precision": partial(precision_score, zero_division=0),
    "recall": partial(recall_score, zero_division=0),
    "f1": partial(f1_score, zero_division=0),
}


def metric(name):
    """(function, uses_threshold) for a metric name; `fbeta_<beta>` weighs recall beta times
    as much as precision (fbeta_2: twice)."""
    if name in PROBABILITY_METRICS:
        return PROBABILITY_METRICS[name], False
    if name in DECISION_METRICS:
        return DECISION_METRICS[name], True
    if name.startswith("fbeta_"):
        return partial(fbeta_score, beta=float(name.split("_", 1)[1]), zero_division=0), True
    raise ValueError(f"Unknown metric: {name}. Options: {list(PROBABILITY_METRICS) + list(DECISION_METRICS)} "
                     "or fbeta_<beta>")


def score(name, y_true, proba, threshold):
    """The metric `name` for probabilities `proba`, deciding "repeat" when proba >= threshold."""
    function, uses_threshold = metric(name)
    return function(y_true, (proba >= threshold).astype(int)) if uses_threshold else function(y_true, proba)


def threshold_grid(threshold_config):
    grid = threshold_config.get("grid", {})
    return np.round(np.arange(grid.get("low", 0.05), grid.get("high", 0.95) + 1e-9, grid.get("step", 0.01)), 4)


def choose_threshold(y_true, proba, selection_metric, threshold_config):
    """The threshold to use: the grid value with the best `selection_metric` on these
    (validation) predictions when threshold.optimize is true, otherwise threshold.default.
    Metrics that don't use a threshold keep the default. Ties go to the value closest to 0.5."""
    default = threshold_config.get("default", 0.5)
    if not threshold_config.get("optimize", False) or not metric(selection_metric)[1]:
        return default
    grid = threshold_grid(threshold_config)
    scores = np.array([score(selection_metric, y_true, proba, t) for t in grid])
    best = np.flatnonzero(np.isclose(scores, scores.max()))
    return float(grid[best[np.argmin(np.abs(grid[best] - 0.5))]])


THRESHOLD_RULES = ("all", "last")


def threshold_rule(threshold_config):
    """How the threshold is chosen, for reports: "all" / "last" (threshold.choose_on), or "fixed"."""
    if not threshold_config.get("optimize", False):
        return "fixed"
    rule = threshold_config.get("choose_on", "all")
    if rule not in THRESHOLD_RULES:
        raise ValueError(f"Unknown threshold.choose_on: {rule}. Options: {list(THRESHOLD_RULES)}")
    return rule


def threshold_predictions(folds, probabilities, threshold_config):
    """The validation labels and probabilities the threshold is chosen on: every fold pooled
    (threshold.choose_on: "all") or only the most recent fold ("last": the folds are in time
    order, so the last one is the closest to test.csv)."""
    rule = threshold_rule(threshold_config)
    chosen = [len(folds) - 1] if rule == "last" else range(len(folds))
    proba = pd.concat([probabilities[i][1] for i in chosen])
    labels = pd.concat([folds[i].y_val for i in chosen]).loc[proba.index]
    return labels, proba


def fit_predict_folds(pipeline, folds):
    """Fits a fresh copy of `pipeline` on each fold's training rows. Returns, per fold, the
    probabilities on its training rows and on its validation rows (pandas Series by ID)."""
    probabilities = []
    for fold in folds:
        params = fold.fit_params if "select" in pipeline.named_steps else {}
        model = clone(pipeline).fit(fold.X_train, fold.y_train, **params)
        probabilities.append((pd.Series(model.predict_proba(fold.X_train)[:, 1], index=fold.X_train.index),
                              pd.Series(model.predict_proba(fold.X_val)[:, 1], index=fold.X_val.index)))
    return probabilities


def fold_table(folds, probabilities, metrics, selection_metric, thresholds):
    """One row per fold: train and validation score of `selection_metric`, their gap, the
    threshold used and the validation score of every metric. `thresholds`: one per fold."""
    rows = []
    for number, (fold, (train_proba, val_proba), t) in enumerate(zip(folds, probabilities, thresholds), start=1):
        train = score(selection_metric, fold.y_train, train_proba.to_numpy(), t)
        validation = {name: score(name, fold.y_val, val_proba.to_numpy(), t) for name in metrics}
        rows.append({"fold": number, "threshold": t, "train": train,
                     "validation": validation[selection_metric],
                     "gap": train - validation[selection_metric], **validation})
    return pd.DataFrame(rows)


def evaluate_folds(pipeline, folds, metrics, selection_metric, threshold_config, inner=None):
    """Cross-validates `pipeline` on prepared folds.

    Returns (fold_scores, oof_proba, threshold):
      - threshold: chosen (choose_threshold) on the validation predictions of all folds pooled, or
        of the most recent fold only, as threshold.choose_on says (threshold_predictions);
      - fold_scores: when inner folds are provided, each validation period is scored at a
        threshold chosen on its own training window. Otherwise the final threshold is reused
        and scores can be optimistic if it was optimised on the same labels.
      - oof_proba: the validation probability of every validation row (Series by ID).
    """
    def select_threshold(splits, predictions):
        labels, scores = threshold_predictions(splits, predictions, threshold_config)
        return choose_threshold(labels, scores.to_numpy(), selection_metric, threshold_config)

    probabilities = fit_predict_folds(pipeline, folds)
    oof_proba = pd.concat([val_proba for _, val_proba in probabilities])
    threshold = select_threshold(folds, probabilities)
    thresholds = [threshold] * len(folds)
    if inner is not None and threshold_config.get("optimize"):
        if len(inner) != len(folds):
            raise ValueError("Each validation fold needs its own inner folds.")
        thresholds = [select_threshold(splits, fit_predict_folds(pipeline, splits)) for splits in inner]
    fold_scores = fold_table(folds, probabilities, metrics, selection_metric, thresholds)
    return fold_scores, oof_proba, threshold


def validation_labels(folds, index):
    """The labels of the validation rows, in the order of `index`."""
    return pd.concat([fold.y_val for fold in folds]).loc[index]


def corrected_paired_test(scores_a, scores_b, test_train_ratio: float) -> dict:
    """
    Corrected paired t-test (Nadeau & Bengio, 2003) for two models scored on the same CV folds.
    Folds share most of their training rows, so their scores are correlated and the plain
    t-test is overconfident; the variance of the differences is inflated by `test_train_ratio`
    (validation rows / training rows per fold: 1 / (k - 1) for k-fold).

    Returns the mean difference (a - b), the folds where a scores higher, t and the two-sided
    p-value.
    """
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    k = len(diff)
    se = np.sqrt((1 / k + test_train_ratio) * diff.var(ddof=1))
    t = float(diff.mean() / se) if se > 0 else 0.0
    p_value = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"mean_diff": float(diff.mean()), "wins": f"{int((diff > 0).sum())}/{k}", "t": t, "p_value": p_value}


def cv_report(fold_scores: pd.DataFrame, metrics: list, selection_metric: str, title: str) -> str:
    """Per-fold table and the mean and std of every metric, as text."""
    lines = [
        f"{title} ({len(fold_scores)} time-based folds, selection metric: {selection_metric})",
        "",
        fold_scores.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:.3f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+.3f}",
    ]
    return "\n".join(lines)


def errors_by_history(y_true, oof_proba, thresholds, prior_count):
    """Audit the outer predictions using the decision threshold of each fold."""
    truth = y_true.loc[oof_proba.index].eq(1)
    predicted = oof_proba.ge(thresholds.loc[oof_proba.index])
    groups = pd.cut(prior_count.loc[oof_proba.index], [-1, 1, 19, 49, np.inf],
                    labels=["0-1", "2-19", "20-49", "50+"])
    rows = pd.DataFrame({"purchases": 1, "errors": truth.ne(predicted),
                         "missed_returns": truth & ~predicted, "false_alarms": ~truth & predicted})
    summary = rows.groupby(groups.rename("prior purchases"), observed=True, dropna=False).sum()
    summary["error_rate"] = summary["errors"] / summary["purchases"]
    return summary


def oof_classification_report(y_true, oof_proba, threshold=0.5) -> str:
    """Confusion matrix and classification report of the validation predictions, as text.
    `threshold`: one value, or one per row (e.g. each fold's own threshold)."""
    thresholds = np.broadcast_to(np.asarray(threshold, dtype=float), np.shape(oof_proba))
    y_pred = (np.asarray(oof_proba) >= thresholds).astype(int)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred), index=["true 0", "true 1"],
                      columns=["predicted 0", "predicted 1"])
    used = ", ".join(f"{t:.2f}" for t in pd.unique(thresholds.ravel()))
    return (f"Validation predictions of all folds (threshold: {used}):\n\n"
            f"{cm.to_string()}\n\n{classification_report(y_true, y_pred, zero_division=0)}")
