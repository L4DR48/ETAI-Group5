import optuna
import pandas as pd
from sklearn.base import clone

from src.evaluate_regression import evaluate_folds, fallback_settings, fold_table, higher_is_better, to_euros, to_model_scale
from src.model import pipeline_params, suggest


def tune_pipeline(pipeline, folds, selection_metric: str, search_space: dict, n_trials: int, random_state: int,
                  log_target: bool = False):
    """Runs an Optuna study to tune the pipeline on the given folds."""
    def objective(trial):
        candidate = clone(pipeline).set_params(**pipeline_params(suggest(trial, search_space), search_space))
        fold_scores, _ = evaluate_folds(candidate, folds, [selection_metric], selection_metric, log_target)
        trial.set_user_attr("std", float(fold_scores["validation"].std(ddof=1)))
        return fold_scores["validation"].mean()

    direction = "maximize" if higher_is_better(selection_metric) else "minimize"
    study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials)
    best_pipeline = clone(pipeline).set_params(**pipeline_params(study.best_params, search_space))
    return best_pipeline, study


def nested_cross_validate(pipeline, outer_folds, inner_folds, metrics: list, selection_metric: str,
                          search_space: dict, n_trials: int, random_state: int, log_target: bool = False,
                          rule=None):
    """Performs nested cross-validation for the given pipeline and folds."""
    tables, oof = [], []
    for number, (outer, inner) in enumerate(zip(outer_folds, inner_folds), start=1):
        best_pipeline, study = tune_pipeline(pipeline, inner, selection_metric, search_space, n_trials,
                                             random_state, log_target)
        params = outer.fit_params if "select" in best_pipeline.named_steps else {}
        best_pipeline.fit(outer.X_train, to_model_scale(outer.y_train, log_target), **params)
        fallback = fallback_settings(rule, outer.y_train)
        predictions = tuple(pd.Series(to_euros(best_pipeline.predict(X), log_target, X, fallback), index=X.index)
                            for X in (outer.X_train, outer.X_val))
        table = fold_table([outer], [predictions], metrics, selection_metric)
        table["fold"] = number
        table["inner_best"] = study.best_value
        for name, value in study.best_params.items():
            table[name] = value
        tables.append(table)
        oof.append(predictions[1])
    return pd.concat(tables, ignore_index=True), pd.concat(oof)


def tuning_report(study, nested_scores: pd.DataFrame, selection_metric: str, top: int = 5) -> str:
    """Report the inner estimator objective separately from the outer spend forecast."""
    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))
    trials = trials.rename(columns=lambda c: c.replace("params_", "").replace("user_attrs_", ""))
    trials = trials.rename(columns={"number": "trial", "value": f"mean {selection_metric}"})
    inner, outer = nested_scores["inner_best"].mean(), nested_scores["validation"].mean()
    lower_is_better = not higher_is_better(selection_metric)
    lines = [
        f"Tuning on the whole development set ({len(study.trials)} Optuna trials, metric: {selection_metric}, "
        f"{'lower' if lower_is_better else 'higher'} is better)",
        f"Best hyperparameters: {study.best_params}",
        f"Best mean CV score:   {study.best_value:,.3f}  (used for selection)",
        "",
        f"Top {min(top, len(trials))} trials:",
        trials.sort_values(f"mean {selection_metric}", ascending=lower_is_better).head(top)
              .to_string(index=False, float_format=lambda v: f"{v:,.3f}"),
        "",
        f"Mean inner {selection_metric} for estimator selection = {inner:,.3f}",
        f"Mean outer {selection_metric} for the delivered forecast = {outer:,.3f}",
        "Only the outer scores include any configured fallback and fixed rule weight.",
    ]
    return "\n".join(lines)
