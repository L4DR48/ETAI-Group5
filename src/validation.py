"""Time-based validation folds, each cleaned the way test.csv is cleaned.

test.csv holds purchases made after the training period (it starts 98 days after the last
training purchase), so validation copies that:
  - training rows: purchases more than `label_horizon_days` before the validation block, so
    their labels (which look 90 days ahead) never look into it;
  - validation rows: the next block of purchases, cleaned with is_train=False (no row dropped);
  - history: what the validation rows may be checked against during cleaning. Every purchase
    before the validation block is already known by then, so with gap_rows_as_history the
    gap rows are included too, with their targets removed. The validation rows never use each
    other, as a test row never uses other test rows.

time_folds is the function from notebook 04, Section 4, with the history rows added.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.cleaning import SPEND, TARGET, predictors, recover_spending_targets
from src.preprocessing import build_preprocessor, numeric_columns


@dataclass
class Fold:
    """One validation split, already cleaned: model inputs (indexed by ID) and the target."""
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    fit_params: dict = field(default_factory=dict)


def prepare_raw(raw, date_column="purchase_date"):
    """Training rows ready to be split by time: the empty rows (only ID, customer and target
    filled, notebook 01 Section 2) removed, dates parsed, sorted by date."""
    raw = raw.copy()
    inputs = raw.columns.drop(["ID", "customer_id", TARGET, SPEND], errors="ignore")
    raw = raw.loc[~raw[inputs].isna().all(axis=1)]
    raw[date_column] = pd.to_datetime(raw[date_column], errors="raise")
    if raw[date_column].isna().any() or raw[TARGET].isna().any():
        raise ValueError("Time-based validation needs a date and a label on every row.")
    if raw["ID"].isna().any() or not raw["ID"].is_unique:
        raise ValueError("Time-based validation needs unique, non-missing IDs.")
    return raw.sort_values(date_column, kind="stable").reset_index(drop=True)


def time_folds(dates, n_splits, initial_train_fraction, label_horizon_days, gap_rows_as_history=True):
    """Expanding training windows, validation blocks that start at a new date, and a label gap.

    `dates` must be sorted. Returns a list of (train_idx, val_idx, history_idx) positions."""
    if n_splits < 1 or not 0 < initial_train_fraction < 1 or label_horizon_days < 0:
        raise ValueError("Invalid time-based validation settings.")
    positions = np.linspace(initial_train_fraction * len(dates), len(dates), n_splits + 1).astype(int)
    if len(np.unique(positions)) != len(positions):
        raise ValueError("Too few rows for the requested time-based folds.")
    # Move boundaries to the start of each date, so purchases on the same date stay together
    boundaries = [int(dates.searchsorted(dates.iloc[p], side="left")) for p in positions[:-1]]
    boundaries.append(len(dates))
    folds = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if start >= end:
            raise ValueError("Too few distinct purchase dates for the requested folds.")
        validation_start = dates.iloc[start]
        cutoff = validation_start - pd.Timedelta(days=label_horizon_days)
        train_idx = np.flatnonzero(dates.lt(cutoff).to_numpy())
        if not len(train_idx):
            raise ValueError("The label gap leaves an empty training fold.")
        history_idx = np.arange(start) if gap_rows_as_history else train_idx
        folds.append((train_idx, np.arange(start, end), history_idx))
    return folds


def _splits(raw, cv_config):
    return time_folds(raw["purchase_date"], cv_config["n_splits"], cv_config["initial_train_fraction"],
                      cv_config["label_horizon_days"], cv_config.get("gap_rows_as_history", True))


def _rfe_fit_params(raw, cv_config, selection, train_ids=None):
    if (not selection or not selection.get("enabled") or selection.get("method") != "multi_vote"
            or "rfe" not in selection.get("voters", ["rfe"])):
        return {}
    dates = raw["purchase_date"] if train_ids is None else raw.set_index("ID")["purchase_date"].loc[train_ids]
    if not dates.is_monotonic_increasing:
        raise ValueError("RFE training rows must be in purchase date order.")
    splits = time_folds(dates, 3, 0.25, cv_config["label_horizon_days"])
    return {"select__cv": [(train, val) for train, val, _ in splits]}


def _rfe_inputs(raw, ids, splits, cv_config, customers, features, smoothing):
    """Build raw selector inputs independently of the enclosing fold's preprocessing."""
    horizon = cv_config["label_horizon_days"]
    indexed = raw.set_index("ID", drop=False)
    matrices = []
    for train, val in splits:
        validation = indexed.loc[ids[val]]
        start = validation["purchase_date"].min()
        earlier = raw.loc[raw["purchase_date"] < start - pd.Timedelta(days=horizon)]
        history = raw.loc[raw["purchase_date"] < start] if cv_config.get("gap_rows_as_history", True) else earlier
        # All earlier invoices supply history, even when only some have a known spend.
        x_train = predictors(earlier, True, earlier, customers, features, labelled=earlier,
                             label_horizon_days=horizon, past_repeat_smoothing=smoothing)
        x_val = predictors(validation.drop(columns=[TARGET, SPEND], errors="ignore").reset_index(drop=True),
                           False, history.drop(columns=[TARGET, SPEND], errors="ignore"), customers, features,
                           labelled=earlier, label_horizon_days=horizon, past_repeat_smoothing=smoothing)
        matrices.append((x_train.loc[ids[train]], x_val.loc[ids[val]]))
    return matrices


def regression_selector_fit_params(raw, train_ids, cv_config, selection, *, customers=None, preprocessing=None):
    """Build RFE splits in the order of the filtered spend matrix."""
    params = _rfe_fit_params(raw, cv_config, selection, train_ids)
    if not params:
        return {}
    dates = raw.set_index("ID")["purchase_date"].loc[train_ids]
    horizon = pd.Timedelta(days=cv_config["label_horizon_days"])
    splits = []
    for train, val in params["select__cv"]:
        # Even inside RFE, a recovered training target must be verifiable at that split.
        cutoff = dates.iloc[val].min() - horizon
        available = spend_targets(raw.loc[raw["purchase_date"] < cutoff])
        train = train[available.reindex(dates.index[train]).notna().to_numpy()]
        if not len(train):
            raise ValueError("No verified training spend remains for an RFE split.")
        splits.append((train, val))
    params = {"select__cv": splits}
    if preprocessing is not None:
        features = numeric_columns(preprocessing) + preprocessing["categorical_features"]
        params["select__rfe_inputs"] = _rfe_inputs(
            raw, pd.Index(train_ids), splits, cv_config, customers, features,
            preprocessing.get("past_repeat_smoothing", 5))
    return params


def selector_fit_params(raw, cv_config, customers, features, smoothing, selection, preprocessing):
    """Prepare internal validation using only this fit's training purchases."""
    if not selection or not selection.get("enabled"):
        return {}
    if selection.get("method") == "multi_vote":
        params = _rfe_fit_params(raw, cv_config, selection)
        if params:
            params["select__rfe_inputs"] = _rfe_inputs(
                raw, pd.Index(raw["ID"]), params["select__cv"], cv_config, customers, features, smoothing)
        return params
    if selection.get("method") != "probe":
        return {}

    fraction = (selection.get("probe") or {}).get("holdout_fraction", 0.25)
    split = {**cv_config, "n_splits": 1, "initial_train_fraction": 1 - fraction}
    # Rebuild history, encodings and imputation inside the split. Slicing an
    # already transformed matrix here would let the holdout influence the fit.
    holdout, = build_folds(raw, split, customers, features, smoothing)
    prep = build_preprocessor(preprocessing)
    holdout.X_train = prep.fit_transform(holdout.X_train, holdout.y_train)
    holdout.X_val = prep.transform(holdout.X_val)
    return {"select__holdout": holdout}


def inner_folds(raw, cv_config, n_inner_splits, customers, features, past_repeat_smoothing=5,
                selection=None, preprocessing=None):
    """For nested CV: for every outer fold, the time folds of that fold's training rows only
    (same settings, `n_inner_splits` folds), so tuning never sees the outer validation rows."""
    inner_config = {**cv_config, "n_splits": n_inner_splits}
    return [build_folds(raw.iloc[train_idx].reset_index(drop=True), inner_config, customers, features,
                        past_repeat_smoothing, selection, preprocessing)
            for train_idx, _, _ in _splits(raw, cv_config)]


def build_folds(raw, cv_config, customers, features, past_repeat_smoothing=5, selection=None, preprocessing=None):
    """Cleaned Fold objects for the time folds of `raw` (the output of prepare_raw).

    Training rows are cleaned with themselves as history (each row is checked only against
    earlier purchases) and may be dropped as in training; validation rows are cleaned like
    test rows, without their targets, against the fold's history.
    past_repeat_rate learns only from the fold's TRAINING rows and their labels (the gap rows'
    targets are dropped), both for the training rows and for the validation rows."""
    targets = [TARGET, SPEND]
    splits = _splits(raw, cv_config)
    folds = []
    for train_idx, val_idx, history_idx in splits:
        train_raw = raw.iloc[train_idx]
        val_raw = raw.iloc[val_idx]
        history = raw.iloc[history_idx].drop(columns=targets, errors="ignore")

        horizon = cv_config["label_horizon_days"]
        X_train = predictors(train_raw, is_train=True, history=train_raw, lookup=customers, features=features,
                             labelled=train_raw, label_horizon_days=horizon, past_repeat_smoothing=past_repeat_smoothing)
        X_val = predictors(val_raw.drop(columns=targets, errors="ignore"), is_train=False,
                           history=history, lookup=customers, features=features,
                           labelled=train_raw, label_horizon_days=horizon, past_repeat_smoothing=past_repeat_smoothing)
        y_train = train_raw.set_index("ID")[TARGET].loc[X_train.index].astype(int)
        y_val = val_raw.set_index("ID")[TARGET].loc[X_val.index].astype(int)
        params = selector_fit_params(train_raw, cv_config, customers, features, past_repeat_smoothing,
                                     selection, preprocessing)
        folds.append(Fold(X_train, y_train, X_val, y_val, params))
    return folds


def spend_targets(raw):
    """spend_next_90d by ID after cleaning: includes the targets recovered from later purchases
    (notebook 01, Section 5). NaN for customers who didn't return and for the returners whose spend
    can't be recovered (the purchases it depends on are not in the data)."""
    # The repair reads invoice amounts, counts, totals and dates directly. Feature
    # repairs do not change these fields, so no predictor cleaning is needed here.
    repaired, _ = recover_spending_targets(prepare_raw(raw))
    return repaired[SPEND].where(repaired[TARGET].eq(1)).set_axis(repaired["ID"])


def regression_folds(folds, validation_spend, *, raw, cv_config, selection=None, customers=None, preprocessing=None):
    """Recover training labels separately for each chronological training window.

    A later invoice or its non-return label can confirm a missing amount. Only the
    original training purchases may supply that evidence. For outer scoring use
    the full observed outcomes. For inner scoring use the outer fold's y_train.
    """
    dates = raw.set_index("ID")["purchase_date"]
    horizon = pd.Timedelta(days=cv_config["label_horizon_days"])
    if horizon < pd.Timedelta(days=90):
        raise ValueError("spend_next_90d requires a label gap of at least 90 days.")
    out = []
    for fold in folds:
        start = dates.loc[fold.X_val.index].min()
        if dates.loc[fold.X_train.index].max() + horizon >= start:
            raise ValueError("Spend training labels must mature before validation starts.")
        # Include all training invoices, even those without a usable spend target.
        training = raw.loc[raw["ID"].isin(fold.X_train.index)]
        train = spend_targets(training).reindex(fold.X_train.index).dropna()
        val = validation_spend.reindex(fold.X_val.index).dropna()
        if train.empty or val.empty:
            raise ValueError("A regression fold has no known spend in training or validation.")
        params = regression_selector_fit_params(training, train.index, cv_config, selection,
                                                customers=customers, preprocessing=preprocessing)
        out.append(Fold(fold.X_train.loc[train.index], train, fold.X_val.loc[val.index], val, params))
    return out


def describe_folds(folds, raw):
    """One line per fold: rows and date range of the training and validation parts."""
    dates = raw.set_index("ID")["purchase_date"]
    lines = []
    for number, fold in enumerate(folds, start=1):
        train_dates, val_dates = dates.loc[fold.X_train.index], dates.loc[fold.X_val.index]
        lines.append(f"  fold {number}: train {len(fold.X_train):>5,} rows ({train_dates.min().date()} to "
                     f"{train_dates.max().date()})   validation {len(fold.X_val):>5,} rows "
                     f"({val_dates.min().date()} to {val_dates.max().date()}, "
                     f"{fold.y_val.mean():.0%} repeat)")
    return "\n".join(lines)
