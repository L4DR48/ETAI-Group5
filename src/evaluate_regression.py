import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


# Every metric: (function, higher is better). All in EUR (r2 has no unit).
METRICS = {
    "rmse": (_rmse, False),
    "mae": (mean_absolute_error, False),
    "r2": (r2_score, True),
}


def metric(name):
    """(function, higher_is_better) for a metric name."""
    if name not in METRICS:
        raise ValueError(f"Unknown regression metric: {name}. Options: {list(METRICS)}")
    return METRICS[name]


def higher_is_better(name):
    return metric(name)[1]


def score(name, y_true, y_pred):
    """The metric `name` for the spends `y_pred` (EUR) against the real ones."""
    return metric(name)[0](np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float))


def to_model_scale(y, log_target):
    """The target the pipeline is fitted on: log1p(spend) with log_target, the spend in EUR otherwise."""
    return np.log1p(y) if log_target else y


def fallback_settings(rule, y_train):
    """Freeze the rule and the training-only median for one fit."""
    if rule is None:
        return None
    weight = float(rule.get("weight", 0))
    divisor = float(rule["divisor"])
    if not 0 <= weight <= 1:
        raise ValueError("regression.rule.weight must be between 0 and 1.")
    if not np.isfinite(divisor) or divisor <= 0:
        raise ValueError("regression.rule.divisor must be positive and finite.")
    median = float(y_train.median()) if rule.get("zero_fallback", True) else None
    if median is None and weight == 0:
        return None
    return {"column": rule["column"], "divisor": divisor, "median": median, "weight": weight}


def to_euros(prediction, log_target, X=None, fallback=None):
    """Convert to EUR, repair nonpositive forecasts, then blend only where the rule is positive."""
    prediction = np.expm1(prediction) if log_target else prediction
    spend = np.clip(prediction, 0, None)
    if fallback is None:
        return spend
    rule = X[fallback["column"]].to_numpy(dtype=float) / fallback["divisor"]
    usable = np.isfinite(rule) & (rule > 0)
    if fallback["median"] is not None:
        replacement = np.where(usable, rule, fallback["median"])
        spend = np.where(spend <= 0, replacement, spend)
    # Bundles saved before the blend used the annual rule only for nonpositive predictions.
    weight = fallback.get("weight", 0)
    if not weight:
        return spend
    return np.where(usable, (1 - weight) * spend + weight * rule, spend)


def fit_predict_folds(pipeline, folds, log_target=False, rule=None):
    """Fits a fresh copy of `pipeline` on each fold's training rows. Returns, per fold, the predicted
    spend in EUR on its training rows and on its validation rows (pandas Series by ID)."""
    predictions = []
    for fold in folds:
        params = fold.fit_params if "select" in pipeline.named_steps else {}
        model = clone(pipeline).fit(fold.X_train, to_model_scale(fold.y_train, log_target), **params)
        fallback = fallback_settings(rule, fold.y_train)
        predictions.append(tuple(pd.Series(to_euros(model.predict(X), log_target, X, fallback), index=X.index)
                                 for X in (fold.X_train, fold.X_val)))
    return predictions


def fold_table(folds, predictions, metrics, selection_metric):
    """One row per fold: train and validation score of `selection_metric`, their gap and the
    validation score of every metric."""
    rows = []
    for number, (fold, (train_pred, val_pred)) in enumerate(zip(folds, predictions), start=1):
        train = score(selection_metric, fold.y_train, train_pred.to_numpy())
        validation = {name: score(name, fold.y_val, val_pred.to_numpy()) for name in metrics}
        rows.append({"fold": number, "rows": len(fold.y_val), "train": train,
                     "validation": validation[selection_metric],
                     "gap": validation[selection_metric] - train if not higher_is_better(selection_metric)
                     else train - validation[selection_metric], **validation})
    return pd.DataFrame(rows)


def mean_scores(folds, metrics, selection_metric):
    """fold_table of the first floor: the mean spend of the training returners for everyone (no model, no
    fitting), on the same folds as the models."""
    predictions = [(pd.Series(fold.y_train.mean(), index=fold.X_train.index),
                    pd.Series(fold.y_train.mean(), index=fold.X_val.index)) for fold in folds]
    return fold_table(folds, predictions, metrics, selection_metric)


def rule_predictions(X, y_train, column="spend_365d", divisor=4):
    """The simple rule: a customer spends in the next 90 days about a quarter of what they spent in the last
    365 days (`column` / `divisor`; 365 days = 4 blocks of about 90). No model, no fitting. Where the column
    is missing the rule has no answer, so the mean spend of the training returners is used."""
    prediction = pd.to_numeric(X[column], errors="coerce") / divisor
    return prediction.fillna(y_train.mean()).clip(lower=0)


def rule_scores(folds, metrics, selection_metric, column="spend_365d", divisor=4):
    """fold_table of the rule on the same folds as the models (nothing to fit, so train is scored too)."""
    predictions = [(rule_predictions(fold.X_train, fold.y_train, column, divisor),
                    rule_predictions(fold.X_val, fold.y_train, column, divisor)) for fold in folds]
    return fold_table(folds, predictions, metrics, selection_metric)


def evaluate_folds(pipeline, folds, metrics, selection_metric, log_target=False, rule=None):
    
    predictions = fit_predict_folds(pipeline, folds, log_target, rule)
    oof = pd.concat([val_pred for _, val_pred in predictions])
    return fold_table(folds, predictions, metrics, selection_metric), oof


def validation_targets(folds, index):
    """The real spends of the validation rows, in the order of `index`."""
    return pd.concat([fold.y_val for fold in folds]).loc[index]


def cv_report(fold_scores, metrics, selection_metric, title):
    """Per-fold table and the mean and std of every metric, as text. `gap` is how much worse the
    validation score is than the training score (positive = overfitting), whatever the metric."""
    lines = [
        f"{title} ({len(fold_scores)} time-based folds, selection metric: {selection_metric})",
        "",
        fold_scores.to_string(index=False, float_format=lambda v: f"{v:,.3f}"),
        "",
        fold_scores[metrics].agg(["mean", "std"]).T.to_string(float_format=lambda v: f"{v:,.3f}"),
        f"\n{selection_metric}: train-validation gap mean = {fold_scores['gap'].mean():+,.3f}",
    ]
    return "\n".join(lines)


def errors_by_spend(y_true, oof, bins=(0, 250, 1000, 3000, np.inf)):
    """Where the model is wrong: rows, MAE, RMSE and mean signed error (prediction - real; negative =
    under-predicts) per band of real spend, in EUR. Spend is skewed, so a single RMSE hides that the big
    customers are the ones under-predicted."""
    truth = y_true.loc[oof.index]
    band = pd.cut(truth, list(bins), include_lowest=True).rename("real spend (EUR)")
    error = oof - truth
    frame = pd.DataFrame({"rows": 1, "mae": error.abs(), "mse": error ** 2, "bias": error})
    grouped = frame.groupby(band, observed=True).agg({"rows": "sum", "mae": "mean", "mse": "mean", "bias": "mean"})
    grouped["rmse"] = np.sqrt(grouped.pop("mse"))
    return grouped[["rows", "mae", "rmse", "bias"]]
