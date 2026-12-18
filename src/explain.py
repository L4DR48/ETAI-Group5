"""Explaining the model (class 14): permutation importance, SHAP and LIME.

Two kinds of use:

1. main.py and main_regression.py after the final refit:
     explain_global  -> permutation importance on the time-based folds, SHAP bar and beeswarm,
                        both rankings side by side (rankings.png), and the rankings as text
     explain_rows    -> for each chosen purchase: SHAP waterfall, LIME plot, both side by side
   Every plot is saved in results/explain_<run>/.

2. The client app (src/client.py -> app.py), one purchase at a time:
     shap_contributions(pipeline, X, background=None) -> pd.Series
         one contribution per column the preprocessor outputs (its get_feature_names_out names,
         e.g. "numeric__spend_365d", "categorical__payment_type_12"), for the single row X.
         attrs: base_value (the average prediction over the background), prediction, units.
     lime_rules(pipeline, X, background) -> (DataFrame[rule, weight], fidelity R²)

`background` is a sample of cleaned training rows (model inputs, what predictors() returns):
Both trainers save training examples in bundle["background"]. SHAP measures every
contribution against it ("compared with an average purchase") and LIME samples around it.

Differences from the class notebook, for this project:
  - permutation importance runs on our time-based Fold objects (each fold already cleaned with
    only its own history), not on cv.split, and is scored with a threshold-free metric
    (explain.scoring, default roc_auc), because F1 depends on the decision threshold;
  - our encoder is onehot_target, so SHAP sees one column per one-hot level: for the global
    plots and the reports the levels are summed back into their variable (original_feature);
  - explain.groups shuffles correlated columns together (e.g. all the purchase_count_* windows),
    since shuffling one of them alone understates it: the model falls back on its neighbours;
  - LIME keeps "missing" as its own category (missing payment_type etc. is informative here).
"""
import os

import matplotlib

matplotlib.use("Agg")                                   # save plots without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import get_scorer

MISSING = "(missing)"                                   # LIME's code for a missing category


# --- Helpers ----------------------------------------------------------------------------------

def model_input(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """The rows as the model receives them: every step before the model applied, with the
    pipeline's own column names (e.g. "numeric__spend_365d"), which the model was fitted on."""
    Z = pipeline[:-1].transform(X)
    if not isinstance(Z, pd.DataFrame):
        Z = pd.DataFrame(Z, columns=pipeline[:-1].get_feature_names_out(), index=X.index)
    return Z


def preprocessor_names(pipeline) -> list:
    """The columns the preprocessor ("prep" step) outputs, before any feature selection."""
    prep = pipeline.named_steps.get("prep", pipeline[:-1])
    return list(prep.get_feature_names_out())


def original_feature(name: str, features) -> str:
    """The model input a preprocessor column comes from: "numeric__spend_365d" -> spend_365d,
    "categorical__payment_type_12" -> payment_type (one-hot levels belong to their column).
    Same rule as src/client.py."""
    short = name.split("__", 1)[-1]
    for feature in sorted(features, key=len, reverse=True):     # longest first
        if short == feature or short.startswith(feature + "_"):
            return feature
    return short


def categorical_columns(pipeline, X: pd.DataFrame) -> list:
    """The categorical inputs, read from the fitted preprocessor (its "categorical*" branches);
    if they can't be found there, the columns of X that are not numeric."""
    try:
        columns = pipeline.named_steps["prep"].named_steps["columns"]
        found = [col for name, _, cols in columns.transformers_ if name.startswith("categorical")
                 for col in (cols if isinstance(cols, (list, tuple, np.ndarray, pd.Index)) else [])]
        found = [col for col in found if col in X.columns]
        if found:
            return found
    except (KeyError, AttributeError):
        pass
    return [col for col in X.columns if not pd.api.types.is_numeric_dtype(X[col])]


def _positive_output(pipeline):
    """The function SHAP's and LIME's model-agnostic explainers call: probability of the
    positive class for a classifier, the prediction for a regressor."""
    if is_classifier(pipeline):
        return lambda X: pipeline.predict_proba(X)[:, 1]
    return pipeline.predict


def _sample(X: pd.DataFrame, n: int, random_state=None) -> pd.DataFrame:
    return X.sample(min(n, len(X)), random_state=random_state) if n and len(X) > n else X


# --- SHAP --------------------------------------------------------------------------------------

def shap_explanation(pipeline, X: pd.DataFrame, background: pd.DataFrame = None, n_background: int = 100,
                     random_state=None):
    """
    SHAP values of the model's output for the rows of X (model inputs), one value per column
    the model receives. For a classifier the output is the probability of the positive class:
    per row, base value (the average probability over the background rows) + contributions =
    the model's probability. For a regressor it is the prediction (log1p(spend) if the model
    was fitted on the log).

    Tree models use TreeExplainer (exact and fast). Other models (e.g. the oblique random
    forest, a BaggingClassifier) use SHAP's model-agnostic explainer on the model step (slower).
    Without a background, TreeExplainer uses the trees' own training-row counts as the
    "average"; for a random forest that is still the probability, for boosting it is log-odds
    (units says which).

    Returns (explanation, units).
    """
    import shap

    model = pipeline[-1]
    classifier = is_classifier(model)
    Z = model_input(pipeline, X)
    B = None if background is None else model_input(pipeline, _sample(background, n_background, random_state))
    units = "probability" if classifier else "prediction"
    if B is not None and isinstance(model, (LinearRegression, Ridge)):
        # Exact effects for linear spend models, using only training returners as reference.
        masker = shap.maskers.Independent(B.to_numpy(dtype=float), max_samples=len(B))
        explanation = shap.LinearExplainer(model, masker)(Z)
        explanation.feature_names = list(Z.columns)
        return explanation, units
    try:
        if B is not None:
            explainer = shap.TreeExplainer(model, data=B, model_output="probability" if classifier else "raw")
        else:
            explainer = shap.TreeExplainer(model)
            if classifier and type(model).__name__ not in ("RandomForestClassifier", "ExtraTreesClassifier",
                                                           "DecisionTreeClassifier"):
                units = "log-odds"
        explanation = explainer(Z, check_additivity=False)
    except Exception:                                   # a model TreeExplainer doesn't support
        if B is None:
            trainer = "main.py" if classifier else "main_regression.py"
            raise ValueError(f"This model needs a background sample. Rerun {trainer} to save one.")
        columns = list(Z.columns)
        if classifier:
            def predict(z):
                return model.predict_proba(pd.DataFrame(z, columns=columns))[:, 1]
        else:
            def predict(z):
                return model.predict(pd.DataFrame(z, columns=columns))
        explainer = shap.Explainer(predict, shap.maskers.Independent(B.to_numpy(dtype=float), max_samples=len(B)),
                                   feature_names=columns, seed=random_state)
        explanation = explainer(Z.to_numpy(dtype=float))
    if explanation.values.ndim == 3:                    # one set of values per class: the positive class
        explanation = explanation[:, :, 1]
    explanation.feature_names = list(Z.columns)
    return explanation, units


def shap_contributions(pipeline, X: pd.DataFrame, background: pd.DataFrame = None) -> pd.Series:
    """
    For the app: the SHAP contributions of the single row X (model inputs), one per column the
    preprocessor outputs (get_feature_names_out names; the app sums the one-hot levels per
    variable). Columns removed by feature selection get 0: the model never saw them.

    attrs: base_value (average prediction over the background), prediction (the model's output
    for this row: base_value + the sum of the contributions), units ("probability",
    "log-odds" or "prediction").
    """
    explanation, units = shap_explanation(pipeline, X.iloc[[0]], background, random_state=0)
    contributions = pd.Series(explanation.values[0], index=explanation.feature_names, dtype=float)
    contributions = contributions.reindex(preprocessor_names(pipeline), fill_value=0.0)
    base = float(np.ravel(explanation.base_values)[0])
    contributions.attrs.update({"base_value": base, "prediction": base + float(contributions.sum()),
                                "units": units})
    return contributions


def grouped_explanation(explanation, X: pd.DataFrame, features):
    """The explanation with the one-hot levels summed into their variable, and the variable's
    own value as the data (categories have no number: shown grey in the beeswarm)."""
    import shap

    groups = pd.Series([original_feature(name, features) for name in explanation.feature_names])
    order = list(dict.fromkeys(groups))
    values = np.column_stack([explanation.values[:, (groups == g).to_numpy()].sum(axis=1) for g in order])
    data = np.column_stack([pd.to_numeric(X[g], errors="coerce").to_numpy(dtype=float) if g in X.columns
                            else np.full(len(X), np.nan) for g in order])
    return shap.Explanation(values=values, base_values=explanation.base_values, data=data, feature_names=order)


# --- LIME --------------------------------------------------------------------------------------

def _lime_setup(pipeline, background: pd.DataFrame, columns: list, random_state=None, purchase=None):
    """LIME needs numbers: categories become codes (a missing category is its own code) and
    numeric gaps are filled with the median, since LIME can't sample gaps. Returns the
    explainer, encode(X) -> array, and predict(array) -> model output, which turns the codes
    back into categories and calls the whole pipeline."""
    from lime.lime_tabular import LimeTabularExplainer

    categorical = categorical_columns(pipeline, background)
    # LIME needs finite values. For a spend explanation, preserve missing numeric
    # inputs as a separate category so the pipeline can apply its own imputation.
    missing_numeric = [] if purchase is None else [
        col for col in columns if col not in categorical and pd.isna(purchase[col])]
    categorical = categorical + missing_numeric
    categories = {col: sorted(background[col].dropna().astype(str).unique()) + [MISSING] for col in categorical}
    if purchase is not None:
        # Keep unseen levels when explaining the purchase. Only training levels are sampled.
        for col in categorical:
            if pd.notna(purchase[col]) and str(purchase[col]) not in categories[col]:
                categories[col].append(str(purchase[col]))
    medians = background[columns].drop(columns=categorical).apply(pd.to_numeric, errors="coerce").median().fillna(0)

    def encode(X):
        out = X[columns].copy()
        for col in categorical:
            codes = {level: i for i, level in enumerate(categories[col])}
            out[col] = out[col].astype("string").fillna(MISSING).map(lambda v: codes.get(v, codes[MISSING]))
        numeric = [col for col in columns if col not in categorical]
        out[numeric] = out[numeric].apply(pd.to_numeric, errors="coerce").fillna(medians)
        return out.to_numpy(dtype=float)

    output = _positive_output(pipeline)
    dtypes = background[columns].dtypes

    def predict(rows):
        X = pd.DataFrame(rows, columns=columns)
        for col in categorical:
            levels = [categories[col][int(round(code))] for code in X[col]]
            X[col] = pd.array([pd.NA if level == MISSING else level for level in levels], dtype="string")
            if col in missing_numeric:
                X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
        for col in columns:
            if col not in categorical and pd.api.types.is_integer_dtype(dtypes[col]):
                X[col] = X[col].round().astype(dtypes[col])
        out = output(X)
        return np.column_stack([1 - out, out]) if is_classifier(pipeline) else out

    classifier = is_classifier(pipeline)
    explainer = LimeTabularExplainer(
        encode(background), feature_names=columns, class_names=["no", "yes"] if classifier else None,
        mode="classification" if classifier else "regression",
        categorical_features=[columns.index(col) for col in categorical],
        categorical_names={columns.index(col): categories[col] for col in categorical},
        random_state=random_state)
    return explainer, encode, predict


def lime_explanations(pipeline, background: pd.DataFrame, X_rows: pd.DataFrame, num_features: int = 5,
                      num_samples: int = 5000, random_state=None) -> list:
    """One LIME explanation per row of X_rows (model inputs), in the original columns: LIME
    samples purchases around the row (spread taken from `background`), asks the whole pipeline
    for their output and fits a small weighted linear model with `num_features` features."""
    columns = list(X_rows.columns)
    if not is_classifier(pipeline):
        explanations = []
        for i in range(len(X_rows)):
            purchase = X_rows.iloc[[i]]
            explainer, encode, predict = _lime_setup(pipeline, background, columns, random_state, purchase.iloc[0])
            explanations.append(explainer.explain_instance(encode(purchase)[0], predict, num_features=num_features,
                                                           num_samples=num_samples))
        return explanations
    explainer, encode, predict = _lime_setup(pipeline, background, columns, random_state)
    return [explainer.explain_instance(row, predict, num_features=num_features, num_samples=num_samples)
            for row in encode(X_rows)]


def lime_rules(pipeline, X: pd.DataFrame, background: pd.DataFrame, num_features: int = 5,
               num_samples: int = 2000, random_state: int = 0):
    """
    For the app: LIME for the single row X (model inputs). Returns (rules, fidelity R²):
    rules is a DataFrame with columns "rule" (e.g. "purchase_count_90d > 2.00") and "weight"
    (in the model's output units: + raises it, - lowers it); R² is how well LIME's linear model
    fits the pipeline around this purchase (below about 0.3: don't trust the rules).
    rules.attrs["local_prediction"]: what LIME's linear model predicts for this purchase.
    """
    lime = lime_explanations(pipeline, background, X.iloc[[0]], num_features, num_samples, random_state)[0]
    rules = pd.DataFrame(lime.as_list(), columns=["rule", "weight"])
    rules.attrs["local_prediction"] = float(np.ravel(lime.local_pred)[0])
    return rules, float(lime.score)


# --- Permutation importance ----------------------------------------------------------------------

def _shuffle_drop(fitted, X, y, columns, scorer, baseline, n_repeats, rng):
    """Mean drop in the score over n_repeats shuffles of `columns` (together, same permutation)."""
    drops = []
    for _ in range(n_repeats):
        shuffled = X.copy()
        order = rng.permutation(len(X))
        for col in columns:
            shuffled[col] = X[col].to_numpy()[order]
        drops.append(baseline - scorer(fitted, shuffled, y))
    return float(np.mean(drops))


def permutation_importances(pipeline, folds, scoring: str = "roc_auc", columns: list = None, groups: dict = None,
                            n_repeats: int = 5, random_state=None) -> pd.DataFrame:
    """
    How much `scoring` drops when one input column (or a group of columns, shuffled together)
    is shuffled, on the validation rows of each time-based fold, by a copy of the pipeline
    fitted on that fold's training rows (on rows it trained on, it would measure what the
    model memorised). Mean and std over the folds. Groups are reported as "group: <name>".
    """
    scorer = get_scorer(scoring)
    rng = np.random.default_rng(random_state)
    columns = list(columns if columns is not None else folds[0].X_val.columns)
    items = {col: [col] for col in columns}
    items.update({f"group: {name}": [col for col in cols if col in columns] for name, cols in (groups or {}).items()})
    drops = []
    for fold in folds:
        fitted = clone(pipeline).fit(fold.X_train, fold.y_train, **fold.fit_params)
        baseline = scorer(fitted, fold.X_val, fold.y_val)
        drops.append([_shuffle_drop(fitted, fold.X_val, fold.y_val, cols, scorer, baseline, n_repeats, rng)
                      for cols in items.values()])
    drops = np.array(drops)
    std = drops.std(axis=0, ddof=1) if len(folds) > 1 else np.zeros(drops.shape[1])
    return (pd.DataFrame({"importance": drops.mean(axis=0), "std": std}, index=list(items))
            .sort_values("importance", ascending=False))


# --- Plots ------------------------------------------------------------------------------------

def _importance_label(metric):
    if metric == "neg_root_mean_squared_error":
        return "increase in RMSE (EUR)"
    if metric == "neg_mean_absolute_error":
        return "increase in MAE (EUR)"
    return f"drop in {metric}"


def plot_rankings(table: pd.DataFrame, metric: str, units: str, path: str, top: int = 20) -> None:
    """Both global rankings side by side, same feature order: permutation importance (mean ±
    std over the folds) and mean |SHAP| (one-hot levels summed into their variable)."""
    table = table.head(top).iloc[::-1]
    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(12, 0.35 * len(table) + 1.8))
    left.barh(table.index, table["importance"].fillna(0), xerr=table["std"].fillna(0), color="#2a78d6")
    left.axvline(0, color="grey", linewidth=0.8)
    left.set_xlabel(f"{_importance_label(metric)} when the column is shuffled")
    left.set_title("Permutation importance: helps the model be right")
    right.barh(table.index, table["mean_abs_shap"].fillna(0), color="#eb6834")
    right.set_xlabel(f"mean |SHAP| ({units}; empty = not given to the model)")
    right.set_title("SHAP: moves the predictions")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_row(row_id, prediction: float, base_value: float, contributions: pd.Series, values: pd.Series,
             lime, units: str, path: str, max_features: int = 8) -> None:
    """One purchase's SHAP contributions (red up, blue down) and LIME weights (green up, red down)
    side by side, with the purchase's own values next to the SHAP names."""
    top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:max_features][::-1]
    top.index = [f"{name} = {_fmt(values.get(name))}" for name in top.index]
    rules = pd.Series(dict(lime.as_list()))[::-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 0.45 * max(len(top), len(rules)) + 1.8))
    bars = left.barh(top.index, top.values, color=np.where(top.values > 0, "#d6336c", "#2a78d6"))
    amount = units == "spend in EUR"
    number = "%+.2f" if amount else "%+.3f"
    left.bar_label(bars, fmt=number, padding=3, fontsize=9)
    left.axvline(0, color="grey", linewidth=0.8)
    left.set_xlabel(f"contribution ({units})")
    left.set_title(f"SHAP  ·  Reference {base_value:,.2f}  →  Estimate {prediction:,.2f}", fontsize=11)
    bars = right.barh(rules.index, rules.values, color=np.where(rules.values > 0, "#2f9e44", "#e03131"))
    right.bar_label(bars, fmt=number, padding=3, fontsize=9)
    right.axvline(0, color="grey", linewidth=0.8)
    right.set_xlabel(f"Local coefficient ({units})")
    warning = "  ·  Weak fit" if lime.score < 0.3 else ""
    right.set_title(f"LIME  ·  {np.ravel(lime.local_pred)[0]:,.2f}  ·  R² {lime.score:.2f}{warning}",
                    fontsize=11, color="#a53626" if warning else "#222222")
    for ax in (left, right):
        # Leave space for signed amounts on both ends, including negative-only effects.
        ax.margins(x=0.40 if amount else 0.30)
        ax.locator_params(axis="x", nbins=5)
    fig.suptitle(f"Purchase {row_id}  ·  {units} {prediction:,.2f}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _fmt(value):
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return "missing"
    if isinstance(value, (float, np.floating)):
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return str(value)


# --- Reports for the two training scripts -------------------------------------------------------


def _report_settings(pipeline, config):
    settings = config.get("explain") or {}
    if is_classifier(pipeline):
        return settings, False
    regression = config.get("regression") or {}
    settings = {**settings, "scoring": "neg_root_mean_squared_error", **(regression.get("explain") or {})}
    return settings, bool(regression.get("log_target"))


def spend_units(log_target):
    return "log1p(spend in EUR)" if log_target else "spend in EUR"


def explain_global(pipeline, X: pd.DataFrame, folds, config: dict, out_dir: str,
                   X_explain: pd.DataFrame = None) -> str:
    """
    Global explanations of the final pipeline (fitted on X, the cleaned training rows), saved
    to out_dir: permutation_importance.png (on the time-based folds), shap_bar.png and
    shap_beeswarm.png (one-hot levels summed into their variable), rankings.png (both side by
    side). Returns both rankings as text, for the terminal and the run report.

    X_explain: the rows SHAP explains (main.py: the test.csv purchases, which the final model
    never trained on; a model is often more confident on its own training rows). X stays the
    background, "an average purchase". Default: rows of X.
    """
    import shap

    settings, log_target = _report_settings(pipeline, config)
    seed = settings.get("random_state")
    scoring = settings.get("scoring", "roc_auc")
    os.makedirs(out_dir, exist_ok=True)
    features = list(X.columns)

    estimator = pipeline
    if not is_classifier(pipeline):
        # Refit on each fold in the same units as training and score nonnegative euros.
        from functools import partial
        from sklearn.compose import TransformedTargetRegressor
        from src.evaluate_regression import to_euros, to_model_scale
        estimator = TransformedTargetRegressor(regressor=pipeline, func=partial(to_model_scale, log_target=log_target),
                                               inverse_func=partial(to_euros, log_target=log_target))
    importances = permutation_importances(estimator, folds, scoring, features, settings.get("groups"),
                                          settings.get("n_repeats", 5), seed)
    explained = X if X_explain is None else X_explain
    sample = _sample(explained, settings.get("n_rows", 1000), seed)
    source = "training rows" if X_explain is None else "unseen rows (test.csv)"
    explanation, units = shap_explanation(pipeline, sample, X, settings.get("n_background", 100), seed)
    if not is_classifier(pipeline):
        units = spend_units(log_target)
    grouped = grouped_explanation(explanation, sample, features)
    mean_abs_shap = pd.Series(np.abs(grouped.values).mean(axis=0), index=grouped.feature_names)

    singles = importances.loc[[i for i in importances.index if not i.startswith("group: ")]]
    ax = singles["importance"].head(20)[::-1].plot.barh(xerr=singles["std"].head(20)[::-1], color="#2a78d6",
                                                        figsize=(8, 6))
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_xlabel(f"{_importance_label(scoring)} when the column is shuffled")
    ax.set_title("Permutation importance (validation rows of each time-based fold)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "permutation_importance.png"), dpi=150)
    plt.close("all")
    for name, plot in [("shap_bar", shap.plots.bar), ("shap_beeswarm", shap.plots.beeswarm)]:
        plot(grouped, max_display=15, show=False)
        if not is_classifier(pipeline):
            plt.gcf().axes[0].set_xlabel(f"{'Mean absolute SHAP value' if name == 'shap_bar' else 'SHAP value'} ({units})")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{name}.png"), dpi=150)
        plt.close("all")

    table = importances.join(mean_abs_shap.rename("mean_abs_shap"), how="outer")
    table = table.sort_values("importance", ascending=False)
    plot_rankings(table.loc[[i for i in table.index if not i.startswith("group: ")]], scoring, units,
                  os.path.join(out_dir, "rankings.png"))
    top_pi = list(singles.index[:3])
    top_shap = list(mean_abs_shap.sort_values(ascending=False).index[:3])
    return ("\nGlobal explanations of the final model\n"
            f"Permutation importance: {_importance_label(scoring)} on the validation rows of each time-based fold "
            f"({len(folds)} folds x {settings.get('n_repeats', 5)} shuffles; groups shuffled together).\n"
            f"mean |SHAP|: average change in the {units}, on {len(sample)} {source} "
            "(one-hot levels summed into their variable; empty = not given to the model).\n"
            + table.to_string(float_format=lambda v: f"{v:.4f}", na_rep="")
            + f"\nTop 3 by permutation importance: {', '.join(top_pi)}"
            + f"\nTop 3 by mean |SHAP|:            {', '.join(top_shap)}"
            + f"\nPlots: {out_dir} (rankings.png: both rankings side by side)\n")


def choose_rows(pipeline, X: pd.DataFrame, ids=None, random_state=None) -> pd.DataFrame:
    """Select the requested IDs, or examples near the 90th and 10th percentiles of
    predicted return probability or spend, depending on the fitted model."""
    ids = [i for i in (ids or []) if i in X.index]
    if ids:
        return X.loc[ids]
    output = pd.Series(_positive_output(pipeline)(X), index=X.index).sort_index()
    # Rounded, so that ties (the forest's probabilities differ in the 16th decimal between calls)
    # always go to the smallest ID: main.py and scripts/lime_stability.py pick the same purchases
    picks = [(output - output.quantile(q)).abs().round(9).idxmin() for q in (0.9, 0.1)]
    return X.loc[list(dict.fromkeys(picks))]


def explain_rows(pipeline, X: pd.DataFrame, rows: pd.DataFrame, config: dict, out_dir: str) -> str:
    """
    Explains each purchase of `rows` (model inputs, indexed by ID; main.py: test.csv purchases)
    with a SHAP waterfall (shap_waterfall_<ID>.png), a LIME plot (lime_<ID>.png) and both side
    by side (row_<ID>.png), saved to out_dir. X (the training rows) is the background: what "an
    average purchase" looks like, and where LIME takes its spread from. Returns both as text.
    """
    import shap

    if rows.empty:
        return ""
    settings, log_target = _report_settings(pipeline, config)
    seed = settings.get("random_state")
    os.makedirs(out_dir, exist_ok=True)
    features = list(X.columns)

    explanation, units = shap_explanation(pipeline, rows, X, settings.get("n_background", 100), seed)
    if not is_classifier(pipeline):
        units = spend_units(log_target)
    grouped = grouped_explanation(explanation, rows, features)
    limes = lime_explanations(pipeline, X, rows, settings.get("lime_num_features", 5),
                              settings.get("lime_num_samples", 5000), seed)
    predictions = _positive_output(pipeline)(rows)

    report = f"\nLocal explanations ({units}; one-hot levels summed into their variable)\n"
    for i, (row_id, lime) in enumerate(zip(rows.index, limes)):
        one = grouped[i]
        one.data = np.array([rows.iloc[i][name] if name in rows.columns else np.nan for name in one.feature_names],
                            dtype=object)                 # the purchase's own values, not the scaled ones
        shap.plots.waterfall(one, max_display=10, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"shap_waterfall_{row_id}.png"), dpi=150, bbox_inches="tight")
        plt.close("all")
        lime.as_pyplot_figure()
        if not is_classifier(pipeline):
            plt.xlabel(f"LIME coefficient ({units})")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"lime_{row_id}.png"), dpi=150)
        plt.close("all")

        contributions = pd.Series(one.values, index=one.feature_names)
        base = float(np.ravel(one.base_values)[0])
        plot_row(row_id, predictions[i], base, contributions, pd.Series(one.data, index=one.feature_names),
                 lime, units, os.path.join(out_dir, f"row_{row_id}.png"))
        top = contributions.reindex(contributions.abs().sort_values(ascending=False).index)[:5]
        report += (f"\nPurchase {row_id}: {units} {predictions[i]:.3f}\n"
                   f"  SHAP (base {base:.3f} + contributions = {units}):\n"
                   + "".join(f"    {name:<32s} = {_fmt(one.data[list(one.feature_names).index(name)]):<12s} "
                             f"{value:+.3f}\n" for name, value in top.items())
                   + f"  LIME (local linear model {np.ravel(lime.local_pred)[0]:.3f}, fidelity R2 {lime.score:.2f}):\n"
                   + "".join(f"    {rule:<45s} {weight:+.3f}\n" for rule, weight in lime.as_list()))
    return report + f"\nPlots: {out_dir} (row_<ID>.png: SHAP and LIME side by side)\n"
