"""
Training for the classification task (will the customer buy again within 90 days?).

Run with:
    python main.py                 (or: python main.py other_config.yaml)

raw train.csv -> time-based folds, each cleaned like test.csv (src/validation.py)
-> no-model floor and the configured pipeline, scored on those folds
-> optional tuning (Optuna, nested CV for the honest estimate)
-> decision threshold chosen on the validation predictions
-> final pipeline refit on all training rows, saved with its threshold for predict.py
-> report in results/ and a row in the scoreboard.

Then `python predict.py` writes the Kaggle submission without retraining.
"""
import os
import shutil
from copy import deepcopy
import tempfile
from datetime import datetime

from src.artifacts import check_outputs, run_metadata, save_model, training_args
import pandas as pd
import yaml

from scripts.make_oof import save_oof
from src.cleaning import TARGET, predictors
from src.data import load_data
from src.evaluate_classification import (
    cv_report, errors_by_history, evaluate_folds, oof_classification_report, threshold_rule, validation_labels,
)
from src.model import (ProbeSelector, build_pipeline, build_selector, describe_params, model_label,
                       model_params_text, model_search_space, selection_label, selection_search_space,
                       with_probe)
from src.preprocessing import numeric_columns
from src.results import save_run, save_scores
from src.validation import build_folds, describe_folds, inner_folds, prepare_raw, selector_fit_params


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def model_features(config):
    """The model's input columns, checked against the columns that must never be inputs."""
    preprocessing = config["preprocessing"]
    features = numeric_columns(preprocessing) + preprocessing["categorical_features"]   # original + engineered
    forbidden = set(features) & set(config["data"]["never_features"] + [config["data"]["target"]])
    if forbidden:
        raise ValueError(f"These columns must never be model inputs: {sorted(forbidden)}")
    return features


def main(argv=None):
    args = training_args(argv)
    config_path = args.config
    config = load_config(config_path)
    check_outputs(config)
    original = deepcopy(config)
    # The probe selector compares every variable with random_noise, so that column must reach it
    # (the selector drops it again). With any other setting random_noise stays out of the model.
    config["preprocessing"] = with_probe(config["preprocessing"], config.get("feature_selection"))
    if config["data"]["target"] != TARGET:
        raise ValueError(f"main.py trains the classifier for {TARGET}; config.yaml says {config['data']['target']}")

    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = model_label(config["model"])      # the type, or "voting(rf+hgb)" for a soft-voting ensemble
    features = model_features(config)
    cv_config, threshold_config = config["cv"], config.get("threshold", {})
    rule = threshold_rule(threshold_config)      # "all" / "last" (threshold.choose_on) or "fixed"
    metrics, selection_metric = list(dict.fromkeys([*cv_config["metrics"], "f1"])), cv_config["selection_metric"]
    selection_config = config.get("feature_selection") or {}
    selection_enabled = selection_config.get("enabled", False)
    tuning_config = config.get("tuning") or {}
    tuning_enabled = tuning_config.get("enabled", False)

    customers = load_data(config["data"]["customers_path"])
    raw = prepare_raw(load_data(config["data"]["train_path"]))
    smoothing = config["preprocessing"].get("past_repeat_smoothing", 5)
    selection_args = (selection_config, config["preprocessing"])
    folds = build_folds(raw, cv_config, customers, features, smoothing, *selection_args)

    print(f"Model: {model_type}   |   selection metric: {selection_metric}   |   threshold: "
          f"{'chosen on validation (' + rule + ')' if threshold_config.get('optimize') else threshold_config.get('default', 0.5)}"
          f"   |   feature selection: "
          f"{selection_label(build_selector(selection_config)) if selection_enabled else 'off'}")
    print(f"Data:  {len(raw)} training rows, {cv_config['n_splits']} time-based folds "
          f"({cv_config['label_horizon_days']}-day label gap)")
    print(describe_folds(folds, raw))
    report = "Time-based folds:\n" + describe_folds(folds, raw) + "\n\n"

    # Only the hyperparameter search reuses fitted transformers across trials.
    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_") if tuning_enabled else None
    pipeline = build_pipeline(config["preprocessing"], config["model"], selection_config, memory=cache_dir)

    # A fixed forest still learns a decision threshold. Score each outer period at a
    # threshold learned only from earlier purchases. Optuna already does this below.
    threshold_folds = None
    if not tuning_enabled and threshold_config.get("optimize"):
        threshold_folds = inner_folds(raw, cv_config, tuning_config.get("n_splits", cv_config["n_splits"]),
                                      customers, features, smoothing, *selection_args)

    # No-model floor: the class proportion as the probability for everyone, same folds, same threshold rule
    floor_pipeline = build_pipeline(config["preprocessing"], {"type": "dummy", "params": {"strategy": "prior"}})
    floor_scores, _, floor_threshold = evaluate_folds(floor_pipeline, folds, [selection_metric],
                                                      selection_metric, threshold_config, inner=threshold_folds)
    floor = floor_scores["validation"].mean()

    fold_scores, oof_proba, threshold = evaluate_folds(pipeline, folds, metrics, selection_metric, threshold_config,
                                                      inner=threshold_folds)
    untuned = fold_scores["validation"].mean()
    if threshold_folds is not None:
        threshold_note = ("Each validation threshold was selected on inner time folds of its training window. "
                          f"The final threshold uses training predictions across folds (rule={rule}).")
    elif threshold_config.get("optimize"):
        threshold_note = "The untuned scores reuse the folds that selected the threshold and can be optimistic."
    else:
        threshold_note = "The decision threshold is fixed in the configuration."
    print("\nConfigured hyperparameters (config.yaml)")
    print(threshold_note)
    print(f"  {selection_metric}: {untuned:.5f} ± {fold_scores['validation'].std(ddof=1):.5f}   "
          f"final threshold: {threshold:.2f}   train-validation gap: {fold_scores['gap'].mean():+.3f}   "
          f"no-model floor: {floor:.3f}")
    report += (f"Hyperparameters from config.yaml: {model_params_text(config['model'])}\n\n"
               + cv_report(fold_scores, metrics, selection_metric, "Cross-validation")
               + f"\n\n{threshold_note}\nMean validation {selection_metric}: {untuned:.5f}. "
                 f"Configured model threshold: {threshold:.2f}."
               + f"\nNo-model floor (class proportion for everyone, same folds): {selection_metric} = {floor:.3f} "
                 f"at threshold {floor_threshold:.2f}")
    final_scores = fold_scores

    if tuning_enabled:
        # voting: built from each member type's search space, plus the weights (src/model.py)
        search_space = model_search_space(config["model"], tuning_config.get("search_spaces") or {})
        if selection_enabled:
            search_space.update(selection_search_space(selection_config))   # min_votes range depends on the method
        n_trials, tuning_seed = tuning_config["n_trials"], tuning_config["random_state"]

        import optuna        # only needed when tuning
        from src.tuning_classification import nested_cross_validate, tune_pipeline, tuning_report
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        # Honest estimate on the same outer folds: each outer fold tunes (hyperparameters and
        # threshold) on folds made of its own training rows only
        print(f"\nTuning ({n_trials} trials, nested CV) ... this takes a while", flush=True)
        nested_inner = inner_folds(raw, cv_config, tuning_config["n_splits"], customers, features, smoothing,
                                  *selection_args)
        final_scores, oof_proba = nested_cross_validate(
            pipeline, folds, nested_inner, metrics, selection_metric, threshold_config,
            search_space, n_trials, tuning_seed,
        )
        print(f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
              f"{final_scores['validation'].std(ddof=1):.3f}   (honest estimate of the tuned model)")
        report += "\n\n" + cv_report(final_scores, metrics, selection_metric,
                                     "Nested cross-validation (the tuning procedure, estimated honestly)")

        # What is kept: the same procedure once, on the folds of all the training rows
        pipeline, threshold, study = tune_pipeline(pipeline, folds, selection_metric, threshold_config,
                                                   search_space, n_trials, tuning_seed)
        # voting: one line per member, then the weights
        chosen = describe_params(study.best_params, config["model"]) + [f"{'threshold':<20s} {threshold:.2f}"]
        print("  Chosen hyperparameters:")
        for line in chosen:
            print(f"    {line}")
        report += ("\n\n" + tuning_report(study, final_scores, selection_metric)
                   + "\n\nChosen hyperparameters (final model):\n" + "\n".join(f"  {line}" for line in chosen))

    print(f"\nAll metrics ({'tuned model, nested CV' if tuning_enabled else 'default hyperparameters'}, "
          f"mean ± std over the folds)")
    for name in metrics:
        print(f"  {name:<18s} {final_scores[name].mean():.3f} ± {final_scores[name].std(ddof=1):.3f}")
    # Each validation row decided at the threshold its fold used (with tuning, each outer fold chose its own)
    row_threshold = pd.concat([pd.Series(t, index=fold.X_val.index)
                               for fold, t in zip(folds, final_scores["threshold"])]).loc[oof_proba.index]
    truth = validation_labels(folds, oof_proba.index)
    report += "\n\n" + oof_classification_report(truth, oof_proba, row_threshold)
    errors = errors_by_history(truth, oof_proba, row_threshold, raw.set_index("ID")["prior_purchase_count"])
    report += "\n\nValidation errors by purchase history:\n" + errors.to_string(float_format=lambda v: f"{v:.1%}")

    # Final model: all training rows, cleaned as in training, with the chosen threshold
    X_all = predictors(raw, is_train=True, history=raw, lookup=customers, features=features,
                       label_horizon_days=cv_config["label_horizon_days"], past_repeat_smoothing=smoothing)
    y_all = raw.set_index("ID")[TARGET].loc[X_all.index].astype(int)
    fit_params = selector_fit_params(raw, cv_config, customers, features, smoothing, *selection_args)
    pipeline.fit(X_all, y_all, **fit_params)
    refit = (f"Final model: {model_type} refit on all {len(X_all)} training rows; "
             f"decision threshold {threshold:.2f}.")
    if selection_enabled:
        all_features = pipeline.named_steps["prep"].get_feature_names_out()
        kept = pipeline.named_steps["select"].get_feature_names_out(all_features)
        refit += f"\nFeatures kept: {len(kept)} of {len(all_features)}: {', '.join(kept)}"
        selector = pipeline.named_steps["select"]
        if isinstance(selector, ProbeSelector):
            summary = selector.summary_
            refit += (f"\nProbe selection: {int(summary['kept'].sum())} of {len(summary) - 1} variables beat "
                      f"{selector.probe}; dropped: {', '.join(summary.index[~summary['kept']].drop(selector.probe))}")
            report += ("\n\nProbe selection on all training rows (permutation importance = drop in ROC AUC "
                       f"on the latest {selector.holdout_fraction:.0%} of the rows, {selector.n_repeats} forests; "
                       f"wins = repeats where the variable beat {selector.probe}):\n"
                       + summary.to_string(float_format=lambda v: f"{v:.4f}"))
    report += "\n" + refit + "\n"

    row = {"run": run, "data": config["data"]["train_path"], "model": model_type, "tuned": tuning_enabled,
           "scaler": config["preprocessing"]["scaler"],
           "imputer": config["preprocessing"].get("imputation", {}).get("numeric_strategy", "median"),
           "feature_selection": (selection_label(pipeline.named_steps["select"]) if selection_enabled else "off"),
           "params": model_params_text(config["model"]), "tuned_params": str(study.best_params) if tuning_enabled else "",
           "threshold": threshold, "threshold_rule": rule, "metric": selection_metric,
           "mean": final_scores["validation"].mean(),
           "std": final_scores["validation"].std(ddof=1), "untuned": untuned, "floor": floor,
           **{f"fold_{i}": value for i, value in enumerate(final_scores["validation"], start=1)}}
    runs = save_scores(config.get("output", {}).get("scoreboard", "results/runs.csv"), row)
    same = runs[(runs["data"] == row["data"]) & (runs["metric"] == selection_metric)]
    board = (same.sort_values("mean", ascending=False)
             [["run", "model", "tuned", "imputer", "feature_selection", "threshold", "threshold_rule", "mean", "std",
               "untuned", "floor"]]
             .rename(columns={"mean": selection_metric})
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nScoreboard (runs on the same data and metric; best first)\n{board}")
    report += f"\nScoreboard:\n{board}\n"

    if cache_dir:
        shutil.rmtree(cache_dir, ignore_errors=True)
        pipeline.set_params(memory=None)

    # Explanations of the final model (class 14, src/explain.py): plots in results/explain_<run>/
    explain_config = config.get("explain") or {}
    if explain_config.get("enabled", False):
        from src.explain import choose_rows, explain_global, explain_rows
        print("\nExplaining the final model (permutation importance, SHAP, LIME) ...", flush=True)
        explain_dir = os.path.join(config.get("output", {}).get("results_dir", "results"), f"explain_{run}")
        # Explained: test.csv purchases, which the final model never trained on (cleaned like
        # predict.py does). Background ("an average purchase"): the training rows.
        from src.client import model_inputs
        X_test = model_inputs(load_data(config["data"]["test_path"]), load_data(config["data"]["train_path"]),
                              customers, features, cv_config["label_horizon_days"], smoothing)
        explanations = explain_global(pipeline, X_all, folds, config, explain_dir, X_explain=X_test)
        rows = choose_rows(pipeline, X_test, explain_config.get("ids"), explain_config.get("random_state"))
        explanations += explain_rows(pipeline, X_all, rows, config, explain_dir)
        print(explanations)
        report += "\n" + explanations

    path = save_run(config.get("output", {}).get("results_dir", "results"), run, config, report)

    # What predict.py loads: the fitted pipeline, its threshold and its input columns
    model_path = config.get("output", {}).get("model_path", "models/model.joblib")
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    # background: 200 cleaned training rows, what "an average purchase" is for the app's SHAP and LIME
    background = X_all.sample(min(200, len(X_all)), random_state=0)
    meta = run_metadata("classification", original, raw, folds, final_scores, row, features,
                        study.best_params if tuning_enabled else {})
    bundle = {"pipeline": pipeline, "threshold": threshold, "features": features, "run": run,
              "background": background, "metadata": meta}

    # Reuse the probabilities evaluated above, including the outer folds for tuned models.
    oof_path = (config.get("client") or {}).get("oof_path")
    oof = None
    if oof_path or args.save_best:
        oof = save_oof(oof_path, run, raw, folds, oof_proba)
    save_model(args, config, model_path, bundle, oof)

    print(f"\n{refit}\nFull report (per-fold tables, tuning, confusion matrix): {path}"
          f"\nLocal model: {model_path}\nLocal predictions: python predict.py --local"
          "\nOfficial predictions: python predict.py")


if __name__ == "__main__":
    main()
