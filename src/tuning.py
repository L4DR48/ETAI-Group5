"""
Hyperparameter tuning with Optuna, and nested cross-validation, on prepared time-based folds.

Every candidate is the whole pipeline, scored by `evaluate_folds` on the same folds, with its
own decision threshold chosen on its validation predictions (all folds pooled, or the most
recent fold only: threshold.choose_on). The best trial's score is the
maximum of many noisy scores, so it is optimistic; the honest estimate of "tune, then refit"
comes from `nested_cross_validate`.
"""
import optuna
import pandas as pd
from sklearn.base import clone

from src.evaluate import evaluate_folds, fold_table


def suggest(trial, search_space: dict) -> dict:
    """One value per entry of `search_space` (`type`: int / float / categorical, or first_weight:
    a float, the first member's weight in a voting model; pipeline_params turns it into the list)."""
    params = {}
    for name, spec in search_space.items():
        if spec["type"] == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif spec["type"] in ("float", "first_weight"):
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif spec["type"] == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Unknown search-space type for {name}: {spec['type']}. "
                             "Options: int, float, categorical")
    return params


def pipeline_params(params: dict, search_space: dict) -> dict:
    """Optuna's values as Pipeline parameters: a first_weight w becomes the weights [w, 1 - w]
    (VotingClassifier wants one weight per member; Optuna searches one number)."""
    return {name: [value, 1 - value] if search_space.get(name, {}).get("type") == "first_weight" else value
            for name, value in params.items()}


def tune_pipeline(pipeline, folds, selection_metric: str, threshold_config: dict, search_space: dict,
                  n_trials: int, random_state: int):
    """
    Runs an Optuna study (seeded TPE sampler). Each trial sets one value per entry of
    `search_space` (keys are Pipeline parameter names, e.g. `model__max_depth`) on a fresh copy
    of `pipeline` and returns its mean validation `selection_metric` over `folds`, at the
    threshold chosen for that trial.

    Returns (best_pipeline, best_threshold, study): an unfitted copy of `pipeline` with the best
    trial's hyperparameters, that trial's threshold, and the study with every trial.
    """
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
    """
    Honest estimate of the tuning procedure. For every outer fold: tune on its inner folds
    (`inner_folds[k]`, built from the outer fold's training rows only), refit the best pipeline
    on the outer training rows, and score it on the outer validation rows at the threshold
    chosen in the tuning (on the inner folds, with the threshold.choose_on rule: "last" = the
    most recent inner fold). The outer validation rows take no part in any choice.

    Returns (fold_scores, oof_proba), with two extra kinds of columns in fold_scores:
    `inner_best` (the tuning score inside that fold) and the hyperparameters chosen.
    """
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
