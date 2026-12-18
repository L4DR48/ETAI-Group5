"""Saving each run to disk: one report and one local scoreboard entry per run."""
import os
import pandas as pd

from src.evaluate_regression import higher_is_better
from src.model import model_label, model_params_text


def save_scores(path: str, row: dict, *, reference=None) -> pd.DataFrame:
    """Append to the local CSV and include reviewed runs in the displayed scoreboard."""
    if reference and (os.path.realpath(reference) == os.path.realpath(path)
                      or (os.path.isfile(reference) and os.path.isfile(path) and os.path.samefile(reference, path))):
        raise ValueError("Choose different paths for the local and reviewed scoreboards.")
    runs = pd.read_csv(path, dtype={"run": str}) if os.path.exists(path) else pd.DataFrame()
    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    runs.to_csv(path, index=False)
    if reference and os.path.isfile(reference):
        reviewed = pd.read_csv(reference, dtype={"run": str})
        return pd.concat([reviewed, runs], ignore_index=True).drop_duplicates("run", keep="first")
    return runs


def save_run(results_dir: str, run: str, config: dict, report_text: str) -> str:
    """Writes the run's settings and report to results_dir/run_<run>.txt and returns the path."""
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"run_{run}.txt")

    cv = config["cv"]
    threshold = config.get("threshold") or {}
    tuning = config.get("tuning") or {}
    tuning_line = (f"Optuna, {tuning['n_trials']} trials x {tuning['n_splits']} time-based folds, nested CV  "
                   f"random_state={tuning['random_state']}" if tuning.get("enabled") else "off")
    selection = config.get("feature_selection") or {}
    method = selection.get("method", "vote")
    if not selection.get("enabled"):
        selection_line = "off"
    elif method == "probe":
        probe = selection.get("probe") or {}
        probe_rule = "mean importance" if probe.get("min_wins") is None else f"{probe['min_wins']} of {probe.get('n_repeats', 10)} repeats"
        selection_line = (f"ProbeSelector: keep variables that beat {probe.get('column', 'random_noise')} on {probe_rule} "
                          f"({probe.get('n_repeats', 10)} forests, permutation importance on the latest "
                          f"{probe.get('holdout_fraction', 0.25):.0%} of each training set); not tuned")
    else:
        selector = "VoteSelector" if method == "vote" else "MultiSelectorVote"
        selection_line = f"{selector}, min_votes={selection.get('min_votes', 2)} (before tuning)"
    rule = threshold.get("choose_on", "all")
    rule_text = "all validation folds pooled" if rule == "all" else "the most recent validation fold only"
    threshold_line = (f"chosen on validation predictions ({rule_text}; choose_on={rule}), grid {threshold.get('grid')}"
                      if threshold.get("optimize") else f"fixed at {threshold.get('default', 0.5)}")
    header = (
        f"Run: {run}\n"
        f"Data: {config['data']['train_path']}  target={config['data']['target']}\n"
        f"Model: {model_label(config['model'])}  params={model_params_text(config['model'])}\n"
        f"Engineered features: {config['preprocessing'].get('engineered_features') or 'none'}\n"
        f"Preprocessing: scaler={config['preprocessing']['scaler']}  "
        f"numeric imputer={config['preprocessing'].get('imputation', {}).get('numeric_strategy', 'median')}  "
        f"anomaly={config['preprocessing'].get('anomaly', {}).get('method', 'none')}\n"
        f"CV: {cv['n_splits']} time-based folds  initial_train_fraction={cv['initial_train_fraction']}  "
        f"label gap={cv['label_horizon_days']} days  gap rows as history={cv.get('gap_rows_as_history', True)}\n"
        f"Metrics: {cv['metrics']}  selection metric: {cv['selection_metric']}\n"
        f"Threshold: {threshold_line}\n"
        f"Feature selection: {selection_line}\n"
        f"Tuning: {tuning_line}\n"
        + "=" * 60 + "\n\n"
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write(header + report_text)

    return path


def regression_metric_label(metric):
    direction = "higher" if higher_is_better(metric) else "lower"
    return f"{metric} ({direction} is better)"


def regression_verdict(metric, value, rule_name, rule, floor):
    """Compare the validation mean with each baseline using the selection metric's direction."""
    def compare(baseline):
        if value == baseline:
            return "ties"
        better = value > baseline if higher_is_better(metric) else value < baseline
        return "beats" if better else "does not beat"

    return (f"The model ({metric} {value:,.3f}) {compare(rule)} the rule {rule_name} "
            f"({rule:,.3f}) and {compare(floor)} the mean-spend baseline ({floor:,.3f}).")


def regression_scoreboard(runs, row, metrics):
    """Keep earlier protocols in the CSV and rank comparable runs by the selected metric."""
    metric = row["metric"]
    same = runs[(runs["data"] == row["data"]) & (runs["metric"] == metric)
                & (runs["spend_recovery"] == row["spend_recovery"])
                & (runs["gap_rows_as_history"] == row["gap_rows_as_history"])]
    same = same.copy()
    same["rule_weight"] = same["rule_weight"].fillna(0) if "rule_weight" in same else 0
    columns = ["run", "model", "tuned", "log_target", "spend_log_cap", "feature_selection", "rule_weight", "mean", "std",
               *[name for name in metrics if name != metric], "untuned", "floor", "rule"]
    ranked = same.sort_values("mean", ascending=not higher_is_better(metric), kind="stable")
    return ranked[columns].rename(columns={"mean": metric})


def save_regression_run(results_dir: str, run: str, config: dict, report_text: str, *, tuning_trials=0) -> str:
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"run_{run}.txt")

    regression = config["regression"]
    cv = config["cv"]
    tuning = regression.get("tuning") or {}
    if tuning_trials:
        tuning_line = (f"Optuna, {tuning_trials} trials per study, {tuning['n_splits']} inner folds, "
                       f"nested CV, random_state={tuning['random_state']}")
    else:
        tuning_line = "skipped (empty search space)" if tuning.get("enabled") else "off"
    selection = regression.get("feature_selection") or {}
    selection_line = (f"{selection.get('method', 'vote')}, configured min_votes={selection.get('min_votes', 2)}"
                      if selection.get("enabled") else "off")
    preprocessing = {**config["preprocessing"], **(regression.get("preprocessing") or {})}
    target = "log1p(spend_next_90d), predictions turned back with expm1" if regression.get("log_target") \
        else "spend_next_90d (EUR)"
    header = (
        f"Run: {run}  (regression)\n"
        f"Data: {config['data']['train_path']}  returners with a known spend  target={target}\n"
        f"Model: {model_label(regression['model'])}  params={model_params_text(regression['model'])}\n"
        f"Preprocessing: scaler={preprocessing['scaler']}  encoder={preprocessing.get('encoder')}  "
        f"numeric imputer={preprocessing.get('imputation', {}).get('numeric_strategy', 'median')}  "
        f"anomaly={preprocessing.get('anomaly', {}).get('method', 'none')}\n"
        f"log1p on: {preprocessing.get('log1p_columns') or 'no column'}\n"
        f"Capping: {'off' if not preprocessing.get('cap_quantiles') else str(preprocessing['cap_quantiles']) + ' on ' + str(preprocessing.get('cap_columns') or 'every numeric column')}\n"
        f"Engineered features: {preprocessing.get('engineered_features') or 'none'}\n"
        f"CV: {cv['n_splits']} time-based folds  initial_train_fraction={cv['initial_train_fraction']}  "
        f"label gap={cv['label_horizon_days']} days  gap rows as history={cv.get('gap_rows_as_history', True)}\n"
        f"Metrics: {regression['metrics']}  selection metric: {regression_metric_label(regression['selection_metric'])}\n"
        f"Feature selection: {selection_line}\n"
        f"Tuning: {tuning_line}\n"
        + "=" * 60 + "\n\n"
    )

    with open(path, "w", encoding="utf-8") as f:
        f.write(header + report_text)

    return path
