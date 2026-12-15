"""
Training for the regression task: how much will a customer who buys again spend in the next 90 days?

Run with:
    python main_regression.py                 (or: python main_regression.py other_config.yaml)
"""

import os
import shutil
import sys
import tempfile
from datetime import datetime

import joblib

from main import load_config, model_features
from src.cleaning import predictors
from src.data import load_data
from src.evaluate_regression import (cv_report, errors_by_spend, evaluate_folds, mean_scores, rule_scores, to_model_scale,
                                     validation_targets)
from src.model import (build_pipeline, describe_params, model_label, model_params_text, model_search_space,
                       selection_label, selection_search_space)
from src.results import save_regression_run, save_scores
from src.validation import (build_folds, describe_folds, inner_folds, prepare_raw, regression_folds,
                            regression_selector_fit_params, spend_targets)


def describe_regression_folds(folds):
    """One line per fold: the returners with a known spend used to train and to validate."""
    return "\n".join(f"  fold {number}: train {len(fold.y_train):>5,} returners (mean spend {fold.y_train.mean():,.0f} EUR)"
                     f"   validation {len(fold.y_val):>5,} returners (mean spend {fold.y_val.mean():,.0f} EUR)"
                     for number, fold in enumerate(folds, start=1))


def spend_log_cap(preprocessing):
    """True when a money column (spend, purchase value or total) goes through log1p or the upper cap, False when
    regression.preprocessing switched both off. Shown in the scoreboard so the runs can be told apart."""
    logged = [c for c in preprocessing.get("log1p_columns", []) if any(k in c for k in ("spend", "value", "Total"))]
    capped = preprocessing.get("cap_columns") or [] if preprocessing.get("cap_quantiles") else []
    return bool(logged or capped)


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    config = load_config(config_path)
    regression = config["regression"]
    # Shared preprocessing settings, with the regression's own overrides on top
    preprocessing = {**config["preprocessing"], **(regression.get("preprocessing") or {})}

    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_config = regression["model"]
    model_type = model_label(model_config)
    log_target = bool(regression.get("log_target", False))
    features = model_features({**config, "preprocessing": preprocessing})
    cv_config = {**config["cv"], **(regression.get("cv") or {})}
    config["cv"] = cv_config  # report the same history policy used to build the spend folds
    metrics, selection_metric = regression["metrics"], regression["selection_metric"]
    if selection_metric not in metrics:
        raise ValueError(f"regression.selection_metric ({selection_metric}) must be one of regression.metrics")
    selection_config = regression.get("feature_selection") or {}
    selection_enabled = selection_config.get("enabled", False)
    tuning_config = regression.get("tuning") or {}
    # A model without hyperparameters (linear_regression) has nothing to tune: tuning is skipped for it
    search_space = (model_search_space(model_config, tuning_config.get("search_spaces") or {})
                    if tuning_config.get("enabled", False) else {})
    if selection_enabled and tuning_config.get("enabled", False):
        search_space.update(selection_search_space(selection_config))
    tuning_enabled = bool(search_space)

    customers = load_data(config["data"]["customers_path"])
    raw = prepare_raw(load_data(config["data"]["train_path"]))
    smoothing = preprocessing.get("past_repeat_smoothing", 5)
    # The full set of outcomes is for retrospective scoring and the final fit only.
    spend = spend_targets(raw)
    class_folds = build_folds(raw, cv_config, customers, features, smoothing)
    folds = regression_folds(class_folds, spend, raw=raw, cv_config=cv_config, selection=selection_config)

    print(f"Model: {model_type}   |   selection metric: {selection_metric} (lower is better)   |   target: "
          f"{'log1p(spend), back to EUR' if log_target else 'spend in EUR'}   |   feature selection: "
          f"{selection_config.get('method', 'vote') if selection_enabled else 'off'}")
    print(f"Data:  {len(raw)} training rows, {int(spend.notna().sum())} returners with a known spend, "
          f"{cv_config['n_splits']} time-based folds ({cv_config['label_horizon_days']}-day label gap)")
    print(describe_regression_folds(folds))
    report = ("Spend recovery uses only each fold's training purchases. Inner scoring uses the outer "
              "training labels.\n\nTime-based folds (classification rows):\n" + describe_folds(class_folds, raw)
              + "\n\nTime-based folds of the spend model (returners with a known spend):\n"
              + describe_regression_folds(folds) + "\n\n")

    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_")
    pipeline = build_pipeline(preprocessing, model_config, selection_config, memory=cache_dir, task="regression")

    # No-model floor: the mean spend for everyone, same folds
    floor_scores = mean_scores(folds, metrics, selection_metric)
    floor = floor_scores["validation"].mean()

    # Second floor: the rule "next 90 days = spend_365d / 4" (regression.rule), same folds
    rule_config = regression.get("rule") or {"column": "spend_365d", "divisor": 4}
    rule_name = f"{rule_config['column']} / {rule_config['divisor']}"
    rule_table = rule_scores(folds, metrics, selection_metric, rule_config["column"], rule_config["divisor"])
    rule = rule_table["validation"].mean()
    print(f"\nNo-model floors: mean spend {selection_metric} {floor:,.1f}   |   rule {rule_name} {selection_metric} {rule:,.1f}")

    fold_scores, oof = evaluate_folds(pipeline, folds, metrics, selection_metric, log_target)
    untuned = fold_scores["validation"].mean()
    print("\nDefault hyperparameters (config.yaml)")
    print(f"  {selection_metric}: {untuned:,.1f} ± {fold_scores['validation'].std(ddof=1):,.1f} EUR   "
          f"train-validation gap: {fold_scores['gap'].mean():+,.1f}   no-model floor: {floor:,.1f}")
    report += (f"Hyperparameters from config.yaml: {model_params_text(model_config)}\n\n"
               + cv_report(fold_scores, metrics, selection_metric, "Cross-validation")
               + f"\n\nNo-model floor (the mean spend for everyone, same folds): {selection_metric} = {floor:,.3f}"
               + "\n\n" + cv_report(rule_table, metrics, selection_metric,
                                    f"Second floor: the rule {rule_name} (no model)"))
    final_scores = fold_scores

    if tuning_enabled:
        n_trials, tuning_seed = tuning_config["n_trials"], tuning_config["random_state"]

        import optuna        # only needed when tuning
        from src.tuning_regression import nested_cross_validate, tune_pipeline, tuning_report
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        # Honest estimate on the same outer folds: each outer fold tunes on folds made of its own training rows only
        print(f"\nTuning ({n_trials} trials, nested CV) ... this takes a while", flush=True)
        inner_sets = inner_folds(raw, cv_config, tuning_config["n_splits"], customers, features, smoothing)
        nested_inner = [
            regression_folds(inner, outer.y_train, raw=raw, cv_config=cv_config, selection=selection_config)
            for outer, inner in zip(folds, inner_sets, strict=True)
        ]
        final_scores, oof = nested_cross_validate(pipeline, folds, nested_inner, metrics, selection_metric,
                                                  search_space, n_trials, tuning_seed, log_target)
        print(f"  {selection_metric}: {final_scores['validation'].mean():,.1f} ± "
              f"{final_scores['validation'].std(ddof=1):,.1f} EUR   (honest estimate of the tuned model)")
        report += "\n\n" + cv_report(final_scores, metrics, selection_metric,
                                     "Nested cross-validation (the tuning procedure, estimated honestly)")

        # What is kept: the same procedure once, on the folds of all the training rows
        pipeline, study = tune_pipeline(pipeline, folds, selection_metric, search_space, n_trials, tuning_seed,
                                        log_target)
        chosen = describe_params(study.best_params, model_config)
        print("  Chosen hyperparameters:")
        for line in chosen:
            print(f"    {line}")
        report += ("\n\n" + tuning_report(study, final_scores, selection_metric)
                   + "\n\nChosen hyperparameters (final model):\n" + "\n".join(f"  {line}" for line in chosen))

    print(f"\nAll metrics ({'tuned model, nested CV' if tuning_enabled else 'default hyperparameters'}, "
          f"mean ± std over the folds; EUR except r2)")
    for name in metrics:
        print(f"  {name:<12s} {final_scores[name].mean():>10,.3f} ± {final_scores[name].std(ddof=1):,.3f}")
    mean_score = final_scores["validation"].mean()
    verdict = (f"The model ({selection_metric} {mean_score:,.1f}) {'beats' if mean_score < rule else 'does NOT beat'} the rule "
               f"{rule_name} ({selection_metric} {rule:,.1f}) and {'beats' if mean_score < floor else 'does NOT beat'} the "
               f"mean-spend floor ({floor:,.1f}).")
    print(f"\n{verdict}")
    report += "\n\n" + verdict
    truth = validation_targets(folds, oof.index)
    report += ("\n\nValidation errors by real spend, all folds (bias = prediction - real; negative = under-predicts):\n"
               + errors_by_spend(truth, oof).to_string(float_format=lambda v: f"{v:,.1f}"))

    # Final model: every training row cleaned as in training, restricted to the returners with a known spend
    X_all = predictors(raw, is_train=True, history=raw, lookup=customers, features=features,
                       label_horizon_days=cv_config["label_horizon_days"], past_repeat_smoothing=smoothing)
    y_all = spend.reindex(X_all.index)
    known = y_all.notna().to_numpy()
    X_all, y_all = X_all[known], y_all[known]
    fit_params = regression_selector_fit_params(raw, X_all.index, cv_config, selection_config)
    pipeline.fit(X_all, to_model_scale(y_all, log_target), **fit_params)
    refit = f"Final model: {model_type} refit on all {len(X_all)} returners with a known spend."
    if selection_enabled:
        all_features = pipeline.named_steps["prep"].get_feature_names_out()
        kept = pipeline.named_steps["select"].get_feature_names_out(all_features)
        refit += f"\nFeatures kept: {len(kept)} of {len(all_features)}: {', '.join(kept)}"
    report += "\n\n" + refit + "\n"

    settings = regression.get("explain") or {}
    seed = settings.get("random_state", (config.get("explain") or {}).get("random_state", 42))
    # Keep a sample of the fitted model's raw inputs so the app can explain new purchases.
    background = X_all.sample(n=min(len(X_all), settings.get("background_rows", 200)), random_state=seed)
    output = config.get("output", {})
    results_dir = output.get("regression_results_dir", "results/regression")
    if settings.get("enabled", False):
        from src.explain import choose_rows, explain_global, explain_rows

        explain_dir = os.path.join(results_dir, f"explain_{run}")
        print(f"Explaining spend predictions in {explain_dir} ...", flush=True)
        examples = choose_rows(pipeline, X_all, settings.get("ids"), seed)
        report += explain_global(pipeline, X_all, folds, config, explain_dir)
        report += explain_rows(pipeline, X_all, examples, config, explain_dir)

    row = {"run": run, "data": config["data"]["train_path"], "model": model_type, "tuned": tuning_enabled,
           "spend_recovery": "training_window", "gap_rows_as_history": cv_config.get("gap_rows_as_history", True),
           "log_target": log_target, "scaler": preprocessing["scaler"],
           "imputer": preprocessing.get("imputation", {}).get("numeric_strategy", "median"),
           "feature_selection": selection_label(pipeline.named_steps["select"]) if selection_enabled else "off",
           "params": model_params_text(model_config), "tuned_params": str(study.best_params) if tuning_enabled else "",
           "metric": selection_metric, "mean": final_scores["validation"].mean(),
           "std": final_scores["validation"].std(ddof=1),
           "mae": final_scores["mae"].mean() if "mae" in final_scores else None,
           "r2": final_scores["r2"].mean() if "r2" in final_scores else None,
           "spend_log_cap": spend_log_cap(preprocessing),
           "engineered": ",".join(preprocessing.get("engineered_features") or []),
           "untuned": untuned, "floor": floor, "rule": rule,
           **{f"fold_{i}": value for i, value in enumerate(final_scores["validation"], start=1)}}
    runs = save_scores(output.get("regression_scoreboard", "results/runs_regression.csv"), row)
    # Earlier runs used different label recovery or history and are kept in the CSV for reference.
    same = runs[(runs["data"] == row["data"]) & (runs["metric"] == selection_metric)
                & (runs["spend_recovery"] == row["spend_recovery"])
                & (runs["gap_rows_as_history"] == row["gap_rows_as_history"])]
    board = (same.sort_values("mean")
             [["run", "model", "tuned", "log_target", "spend_log_cap", "feature_selection", "mean", "std", "mae", "r2",
              "untuned", "floor", "rule"]]
             .rename(columns={"mean": selection_metric})
             .to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    print(f"\nScoreboard (same data, metric, spend recovery and history)\n{board}")
    report += f"\nScoreboard:\n{board}\n"

    shutil.rmtree(cache_dir, ignore_errors=True)
    path = save_regression_run(results_dir, run, config, report)

    # What the client interface loads (client.regression_model_path): the fitted pipeline and what it needs
    model_path = (config.get("client") or {}).get("regression_model_path", "models/regression.joblib")
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    pipeline.set_params(memory=None)                # the cache folder was deleted; the saved model doesn't need it
    joblib.dump({"pipeline": pipeline, "features": features, "log_target": log_target, "run": run,
                 "background": background,
                 "metrics": {"RMSE": float(final_scores["rmse"].mean()) if "rmse" in final_scores else None,
                             "MAE": float(final_scores["mae"].mean()) if "mae" in final_scores else None,
                             "R2": float(final_scores["r2"].mean()) if "r2" in final_scores else None}},
                model_path)

    print(f"\n{refit}\nFull report (per-fold tables, tuning, errors by spend): {path}"
          f"\nModel saved for the client interface: {model_path}")


if __name__ == "__main__":
    main()
