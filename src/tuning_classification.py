"""
Hyperparameter tuning with Optuna and nested cross-validation, on the time-based folds.

Each trial scores the whole pipeline with its own decision threshold. The best trial's score is
the maximum of many noisy scores (optimistic); nested_cross_validate gives the honest estimate.
"""
import optuna
import pandas as pd
from sklearn.base import clone

from src.evaluate_classification import evaluate_folds, fold_table
from src.model import pipeline_params, suggest


def tune_pipeline(pipeline, folds, selection_metric: str, threshold_config: dict, search_space: dict,
                  n_trials: int, random_state: int):
    """Seeded Optuna study maximising the mean validation `selection_metric` over `folds`.
    Returns (unfitted best pipeline, its threshold, study)."""
    def objective(trial):
        candidate = clone(pipeline).set_params(**pipeline_params(suggest(trial, search_space), search_space))
        fold_scores, _, threshold = evaluate_folds(candidate, folds, [selection_metric], selection_metric,
                                                   threshold_config)
        trial.set_user_attr("std", float(fold_scores["validation"].std(ddof=1)))
        trial.set_user_attr("threshold", threshold)
        return fold_scores["validation"].mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials)
    best_pipeline = clone(pipeline).set_params(**pipeline_params(study.best_params, search_space))
    return best_pipeline, study.best_trial.user_attrs["threshold"], study


def nested_cross_validate(pipeline, outer_folds, inner_folds, metrics: list, selection_metric: str,
                          threshold_config: dict, search_space: dict, n_trials: int, random_state: int):
    """Honest estimate of tuning: each outer fold tunes on its inner folds (its own training rows),
    refits the best pipeline and scores the outer validation rows at the tuned threshold.
    Returns (fold_scores with inner_best and the chosen hyperparameters, oof_proba)."""
    tables, oof = [], []
    for number, (outer, inner) in enumerate(zip(outer_folds, inner_folds), start=1):
        best_pipeline, threshold, study = tune_pipeline(pipeline, inner, selection_metric, threshold_config,
                                                        search_space, n_trials, random_state)
        best_pipeline.fit(outer.X_train, outer.y_train, **outer.fit_params)
        probabilities = (pd.Series(best_pipeline.predict_proba(outer.X_train)[:, 1], index=outer.X_train.index),
                         pd.Series(best_pipeline.predict_proba(outer.X_val)[:, 1], index=outer.X_val.index))
        table = fold_table([outer], [probabilities], metrics, selection_metric, [threshold])
        table["fold"] = number
        table["inner_best"] = study.best_value
        for name, value in study.best_params.items():
            table[name] = value
        tables.append(table)
        oof.append(probabilities[1])
    return pd.concat(tables, ignore_index=True), pd.concat(oof)


def tuning_report(study, nested_scores: pd.DataFrame, selection_metric: str, top: int = 5) -> str:
    """
    Best hyperparameters and top trials of the final study, plus the optimism check (mean
    tuning score vs mean honest score over the outer folds), as text.
    """
    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))
    trials = trials.rename(columns=lambda c: c.replace("params_", "").replace("user_attrs_", ""))
    trials = trials.rename(columns={"number": "trial", "value": f"mean {selection_metric}"})
    inner, outer = nested_scores["inner_best"].mean(), nested_scores["validation"].mean()
    lines = [
        f"Tuning on the whole development set ({len(study.trials)} Optuna trials, metric: {selection_metric})",
        f"Best hyperparameters: {study.best_params}",
        f"Best threshold:       {study.best_trial.user_attrs['threshold']:.2f}",
        f"Best mean CV score:   {study.best_value:.3f}  (the maximum over all trials -- optimistic)",
        "",
        f"Top {top} trials:",
        trials.sort_values(f"mean {selection_metric}", ascending=False).head(top)
              .to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        "Optimism check (nested CV):",
        f"  tuning score inside the outer folds (inner_best) mean = {inner:.3f}",
        f"  honest score on the outer folds (validation)     mean = {outer:.3f}",
        f"  optimism = {inner - outer:+.3f}   -> report the honest one",
    ]
    return "\n".join(lines)
