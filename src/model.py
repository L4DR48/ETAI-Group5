"""The model Pipeline: preprocessor -> optional feature selector -> model."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
    GradientBoostingRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier,
    RandomForestRegressor, VotingClassifier,
)
from sklearn.feature_selection import (
    RFE, SelectFdr, SelectFromModel, SelectorMixin, f_classif, f_regression, mutual_info_classif,
    mutual_info_regression,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import get_scorer, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.random_projection import GaussianRandomProjection
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import build_preprocessor


class VoteSelector(SelectorMixin, BaseEstimator):
    """Class 08, Section 4: keep the features chosen by at least `min_votes` of three models.
    A random forest and gradient boosting vote for above-average importance, an L1 model for a
    non-zero coefficient. task="regression" uses the regressor of each, with Lasso."""

    def __init__(self, min_votes: int = 2, random_state=None, task: str = "classification",
                 lasso_alpha: float = 0.01):
        self.min_votes = min_votes
        self.random_state = random_state
        self.task = task
        self.lasso_alpha = lasso_alpha

    def fit(self, X, y):
        if self.task == "classification":
            forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1).fit(X, y)
            booster = GradientBoostingClassifier(random_state=self.random_state).fit(X, y)
            lasso = LogisticRegression(l1_ratio=1.0, C=0.01, solver="liblinear",
                                       random_state=self.random_state).fit(X, y)
        else:
            forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1).fit(X, y)
            booster = GradientBoostingRegressor(random_state=self.random_state).fit(X, y)
            lasso = Lasso(alpha=self.lasso_alpha, max_iter=20000).fit(X, y)   # spend in EUR needs more steps
        self.votes_ = ((forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
                       + (booster.feature_importances_ > booster.feature_importances_.mean())
                       + (np.abs(np.ravel(lasso.coef_)) > 1e-8))
        self.support_ = self.votes_ >= self.min_votes
        self.n_features_in_ = X.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def _get_support_mask(self):
        return self.support_


MULTI_VOTE_VOTERS = ("f_test", "mutual_info", "random_forest", "rfe")


class MultiSelectorVote(SelectorMixin, BaseEstimator):
    """Keep the columns chosen by at least `min_votes` of these selectors ("majority" = more than half):
      f_test        SelectFdr with the F-test (false discovery rate 0.05)
      mutual_info   mutual information with the target above the mean
      random_forest forest importance above the mean
      rfe           RFE with a linear model; the number kept is chosen on earlier time splits
    If no column gets enough votes, the columns with the most votes are kept."""

    def __init__(self, voters=MULTI_VOTE_VOTERS, min_votes="majority", task="classification", random_state=None,
                 preprocessing=None):
        self.preprocessing = preprocessing
        self.voters = voters
        self.min_votes = min_votes
        self.task = task
        self.random_state = random_state

    def required_votes(self):
        return len(self.voters) // 2 + 1 if self.min_votes == "majority" else int(self.min_votes)

    def fit(self, X, y, *, cv=None, rfe_inputs=None):
        if len(self.voters) < 3:
            raise ValueError(f"MultiSelectorVote needs at least 3 voters, got {len(self.voters)}: {list(self.voters)}")
        if "rfe" in self.voters and (not cv or rfe_inputs is None or self.preprocessing is None):
            raise ValueError("The rfe voter needs the time splits from selector_fit_params.")
        names = np.asarray(X.columns, dtype=object)
        values, target = np.asarray(X, dtype=float), np.asarray(y)
        ballots = {voter: self._rfe_vote(values, target, cv, rfe_inputs) if voter == "rfe"
                   else self._vote(voter, values, target) for voter in self.voters}
        self.ballots_ = pd.DataFrame(ballots, index=names)    # one True/False column per voter
        self.votes_ = self.ballots_.sum(axis=1).astype(int)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = names
        return self

    def _vote(self, voter, X, y):
        classification = self.task == "classification"
        if voter == "f_test":
            return SelectFdr(f_classif if classification else f_regression, alpha=0.05).fit(X, y).get_support()
        if voter == "mutual_info":
            score = (mutual_info_classif if classification else mutual_info_regression)(X, y, random_state=self.random_state)
            return score > score.mean()
        if voter == "random_forest":
            forest = (RandomForestClassifier if classification else RandomForestRegressor)(
                n_estimators=200, random_state=self.random_state, n_jobs=-1)
            return SelectFromModel(forest, threshold="mean").fit(X, y).get_support()
        raise ValueError(f"Unknown voter: {voter}. Options: {list(MULTI_VOTE_VOTERS)}")

    def _rfe_split(self, x_train, x_val, y_train):
        """Preprocessing fitted on this split's training rows only."""
        prep = build_preprocessor(self.preprocessing, task=self.task)
        return prep.fit_transform(x_train, y_train), prep.transform(x_val)

    def _rfe_vote(self, X, y, cv, inputs):
        """Score keeping 0%, 10%, ..., 100% of the columns on the earlier splits, then refit RFE
        on all rows with the best share. Shares, not counts: one-hot widths change between splits."""
        classification = self.task == "classification"
        model = LogisticRegression(solver="newton-cholesky") if classification else LinearRegression()
        scorer = get_scorer("roc_auc" if classification else "neg_root_mean_squared_error")
        fractions = np.linspace(0, 1, 11)
        scores = []
        for (train, val), (raw_train, raw_val) in zip(cv, inputs, strict=True):
            a, b = self._rfe_split(raw_train, raw_val, y[train])
            counts = np.maximum(1, np.rint(fractions * a.shape[1]).astype(int))
            fold_scores = {count: scorer(RFE(model, n_features_to_select=int(count), step=0.1).fit(a, y[train]), b, y[val])
                           for count in np.unique(counts)}
            scores.append([fold_scores[count] for count in counts])
        self.rfe_scores_ = pd.Series(np.mean(scores, axis=0), index=fractions)
        self.rfe_fraction_ = float(self.rfe_scores_.idxmax())
        keep = max(1, round(self.rfe_fraction_ * X.shape[1]))
        return RFE(model, n_features_to_select=keep, step=0.1).fit(X, y).get_support()

    def _get_support_mask(self):
        votes = self.votes_.to_numpy()
        mask = votes >= self.required_votes()
        return mask if mask.any() else votes == votes.max()


PROBE_FOREST = {"n_estimators": 200, "min_samples_leaf": 14, "max_features": "sqrt", "class_weight": "balanced"}


class ProbeSelector(SelectorMixin, BaseEstimator):
    """Keep only the variables more important than a column of pure noise (the probe, random_noise),
    the idea of Boruta (Kursa & Rudnicki, 2010, Journal of Statistical Software 36(11)).

    On a date-aligned holdout (selector_fit_params), n_repeats random forests are fitted and each
    variable's permutation importance (drop in ROC AUC) is measured. A variable is kept if its mean
    importance beats the probe's, or if it wins in at least `min_wins` repeats. The one-hot columns of
    a categorical variable are shuffled together and kept or dropped as one variable. Held-out
    permutation importance, not impurity importance: impurity favours continuous columns, noise included.
    With correlated variables, "below the probe" means "nothing the others don't already carry"."""

    def __init__(self, probe="random_noise", n_repeats=10, min_wins=None, holdout_fraction=0.25,
                 group_categoricals=True, categorical_features=(), forest_params=None, random_state=None,
                 task="classification"):
        self.probe = probe
        self.n_repeats = n_repeats
        self.min_wins = min_wins
        self.holdout_fraction = holdout_fraction
        self.group_categoricals = group_categoricals
        self.categorical_features = categorical_features
        self.forest_params = forest_params
        self.random_state = random_state
        self.task = task

    def _variable(self, column):
        """"numeric__gap_ratio" -> "gap_ratio"; "categorical__salesperson_1" -> "salesperson"."""
        name = column.split("__", 1)[-1]
        if self.group_categoricals:
            for original in sorted(self.categorical_features, key=len, reverse=True):   # longest name first
                if name == original or name.startswith(original + "_"):
                    return original
        return name

    def fit(self, X, y, *, holdout=None):
        if holdout is None:
            raise ValueError("ProbeSelector needs a separate time holdout. Use selector_fit_params.")
        columns = np.asarray(X.columns, dtype=object)
        self.groups_ = pd.Series([self._variable(c) for c in columns], index=columns)
        if self.probe not in set(self.groups_):
            raise ValueError(f"The probe column '{self.probe}' is not among the inputs.")
        fit_X, fit_y = np.asarray(holdout.X_train, dtype=float), np.asarray(holdout.y_train)
        hold_X, hold_y = np.asarray(holdout.X_val, dtype=float), np.asarray(holdout.y_val)
        # The holdout's columns can differ from X's (levels seen only at the end of training)
        groups = np.asarray([self._variable(c) for c in holdout.X_train.columns])
        variables = list(dict.fromkeys(groups))

        rng = np.random.default_rng(self.random_state)
        importances = np.zeros((len(variables), self.n_repeats))
        for r in range(self.n_repeats):
            seed = int(rng.integers(2**31 - 1))
            forest = RandomForestClassifier(**(self.forest_params or PROBE_FOREST), random_state=seed,
                                            n_jobs=-1).fit(fit_X, fit_y)
            base = roc_auc_score(hold_y, forest.predict_proba(hold_X)[:, 1])
            for i, variable in enumerate(variables):
                cols = np.flatnonzero(groups == variable)
                shuffled = hold_X.copy()
                shuffled[:, cols] = hold_X[rng.permutation(len(hold_X))][:, cols]   # whole variable, same order
                importances[i, r] = base - roc_auc_score(hold_y, forest.predict_proba(shuffled)[:, 1])

        self.importances_ = pd.DataFrame(importances, index=variables,
                                         columns=[f"repeat_{r + 1}" for r in range(self.n_repeats)])
        probe = self.importances_.loc[self.probe]
        wins = self.importances_.gt(probe, axis=1).sum(axis=1)        # paired: same forest per repeat
        mean = self.importances_.mean(axis=1)
        kept = mean > mean[self.probe] if self.min_wins is None else wins >= self.min_wins
        kept[self.probe] = False
        if not kept.any():
            kept[mean.drop(self.probe).idxmax()] = True
        self.summary_ = (pd.DataFrame({"mean": mean, "std": self.importances_.std(axis=1, ddof=1),
                                       "wins": wins, "kept": kept})
                         .sort_values("mean", ascending=False))
        self.support_ = self.groups_.map(kept).eq(True).to_numpy(dtype=bool)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = columns
        return self

    def _get_support_mask(self):
        return self.support_


def _adaboost(max_depth=1, **params):
    """AdaBoost over trees of depth `max_depth` (stumps by default)."""
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=max_depth), **params)


def _oblique_random_forest(n_estimators=200, n_components=10, random_state=None, n_jobs=None):
    """Bagged trees, each grown on its own random projection of the features, so the splits are
    oblique (on combinations of features) instead of on one feature at a time."""
    tree = Pipeline([("project", GaussianRandomProjection(n_components=n_components, random_state=random_state)),
                     ("tree", DecisionTreeClassifier(random_state=random_state))])
    return BaggingClassifier(estimator=tree, n_estimators=n_estimators, random_state=random_state, n_jobs=n_jobs)


def _xgboost(**params):
    from xgboost import XGBClassifier
    return XGBClassifier(**params)


def _xgboost_regressor(**params):
    from xgboost import XGBRegressor
    return XGBRegressor(**params)


class SimpleMLP(ClassifierMixin, BaseEstimator):
    """MLPClassifier with hidden_layer_sizes = (hidden_units,) * n_layers: two numbers Optuna can search."""

    def __init__(self, hidden_units=64, n_layers=1, alpha=1e-4, learning_rate_init=1e-3, max_iter=500,
                 early_stopping=True, random_state=None):
        self.hidden_units = hidden_units
        self.n_layers = n_layers
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.early_stopping = early_stopping
        self.random_state = random_state

    def fit(self, X, y):
        self.model_ = MLPClassifier(hidden_layer_sizes=(self.hidden_units,) * self.n_layers, alpha=self.alpha,
                                    learning_rate_init=self.learning_rate_init, max_iter=self.max_iter,
                                    early_stopping=self.early_stopping, random_state=self.random_state).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)


class CatBoostModel(ClassifierMixin, BaseEstimator):
    """CatBoostClassifier that treats every non-numeric column as categorical (with encoder "native"
    the categories arrive as text and CatBoost encodes them itself)."""

    def __init__(self, iterations=500, learning_rate=None, depth=6, l2_leaf_reg=3.0, auto_class_weights=None,
                 random_state=None, thread_count=-1):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.auto_class_weights = auto_class_weights
        self.random_state = random_state
        self.thread_count = thread_count

    def fit(self, X, y):
        from catboost import CatBoostClassifier
        X = pd.DataFrame(X)
        self.cat_features_ = [col for col in X.columns if not pd.api.types.is_numeric_dtype(X[col])]
        self.model_ = CatBoostClassifier(
            iterations=self.iterations, learning_rate=self.learning_rate, depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg, auto_class_weights=self.auto_class_weights,
            random_seed=self.random_state, thread_count=self.thread_count,
            verbose=0, allow_writing_files=False)
        self.model_.fit(X, np.asarray(y), cat_features=self.cat_features_)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(pd.DataFrame(X))

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


REGRESSORS = {
    "linear_regression": LinearRegression,
    "ridge": Ridge,
    "random_forest": RandomForestRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
    "xgboost": _xgboost_regressor,
}

MODELS = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "naive_bayes": GaussianNB,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "oblique_random_forest": _oblique_random_forest,
    "adaboost": _adaboost,
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "xgboost": _xgboost,
    "extra_trees": ExtraTreesClassifier,
    "mlp": SimpleMLP,
    "catboost": CatBoostModel,
}


def build_model(model_config, task="classification"):
    """The unfitted model of a config section (type + params). type "voting": a soft-voting
    ensemble of model_config["members"], averaging their probabilities (weighted by "weights")."""
    model_type = model_config["type"]
    params = model_config.get("params") or {}
    if task == "regression":
        if model_type not in REGRESSORS:
            raise ValueError(f"Unknown regression model type: {model_type}. Options: {list(REGRESSORS)}")
        return REGRESSORS[model_type](**params)
    if model_type == "voting":
        return VotingClassifier([(member["name"], build_model(member)) for member in model_config["members"]],
                                voting="soft", weights=model_config.get("weights"))
    if model_type not in MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Options: {list(MODELS) + ['voting']}")
    return MODELS[model_type](**params)


def model_label(model_config):
    """The type, or "voting(rf+hgb)" for an ensemble."""
    if model_config["type"] == "voting":
        return "voting(" + "+".join(member["name"] for member in model_config["members"]) + ")"
    return model_config["type"]


def model_params_text(model_config):
    if model_config["type"] == "voting":
        members = "; ".join(f"{m['name']}={m['type']} {m.get('params') or {}}" for m in model_config["members"])
        return f"{members}; weights={model_config.get('weights')}"
    return str(model_config.get("params"))


def model_search_space(model_config, search_spaces):
    """tuning.search_spaces[type]. For "voting": each member's space with model__X renamed
    model__<name>__X and, with 2 members, the first member's weight between 0.5 and 1."""
    members = model_config["members"] if model_config["type"] == "voting" else [model_config]
    missing = [m["type"] for m in members if m["type"] not in search_spaces]
    if missing:
        raise ValueError(f"tuning is enabled but config.yaml has no tuning.search_spaces for {missing}.")
    if model_config["type"] != "voting":
        return dict(search_spaces[model_config["type"]])
    space = {name.replace("model__", f"model__{member['name']}__", 1): spec
             for member in members for name, spec in search_spaces[member["type"]].items()}
    if len(members) == 2:
        space["model__weights"] = {"type": "first_weight", "low": 0.5, "high": 1.0}
    return space


def suggest(trial, search_space: dict) -> dict:
    """One Optuna value per entry of `search_space` (int, float, categorical or first_weight)."""
    params = {}
    for name, spec in search_space.items():
        if spec["type"] == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif spec["type"] in ("float", "first_weight"):
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif spec["type"] == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"Unknown search-space type for {name}: {spec['type']}")
    return params


def pipeline_params(params: dict, search_space: dict) -> dict:
    """Optuna's values as Pipeline parameters: a first_weight w becomes the weights [w, 1 - w]."""
    return {name: [value, 1 - value] if search_space.get(name, {}).get("type") == "first_weight" else value
            for name, value in params.items()}


def describe_params(params, model_config):
    """The chosen hyperparameters as text lines (for an ensemble: one line per member, then the weights)."""
    def show(value):
        return f"{value:.4g}" if isinstance(value, float) else str(value)

    if model_config["type"] != "voting":
        return [f"{name.replace('model__', ''):<20s} {show(value)}" for name, value in params.items()]
    lines, used = [], {"model__weights"}
    for member in model_config["members"]:
        prefix = f"model__{member['name']}__"
        chosen = {name[len(prefix):]: value for name, value in params.items() if name.startswith(prefix)}
        used |= {prefix + name for name in chosen}
        lines.append(f"{member['name']} ({member['type']}): "
                     + (", ".join(f"{name}={show(v)}" for name, v in chosen.items()) or "not tuned"))
    weights = ([params["model__weights"], 1 - params["model__weights"]] if "model__weights" in params
               else model_config.get("weights") or [1] * len(model_config["members"]))
    lines.append("weights: " + ", ".join(f"{m['name']} {show(float(w))}" for m, w in zip(model_config["members"], weights)))
    lines += [f"{name:<20s} {show(value)}" for name, value in params.items() if name not in used]
    return lines


def build_pipeline(preprocessing_config, model_config, selection_config=None, memory=None, task="classification"):
    """Unfitted Pipeline "prep" -> "select" (only when feature selection is enabled) -> "model".
    The step names are what the search spaces address (model__max_depth, select__min_votes)."""
    steps = [("prep", build_preprocessor(preprocessing_config, task=task))]
    selection_config = selection_config or {}
    if selection_config.get("enabled", False):
        if preprocessing_config.get("encoder") == "native":
            raise ValueError("Feature selection needs numeric columns: use another encoder or turn selection off")
        if task == "regression" and selection_config.get("method", "vote") == "probe":
            raise ValueError("feature_selection.method 'probe' is for classification only (it measures ROC AUC)")
        steps.append(("select", build_selector(selection_config, task=task, preprocessing=preprocessing_config,
                                                categorical_features=preprocessing_config["categorical_features"])))
    steps.append(("model", build_model(model_config, task)))
    return Pipeline(steps, memory=memory)


def build_selector(selection_config, task="classification", categorical_features=(), preprocessing=None):
    """The selector of feature_selection.method: "vote", "multi_vote" or "probe"."""
    method = selection_config.get("method", "vote")
    seed = selection_config.get("random_state")
    if method == "vote":
        return VoteSelector(min_votes=selection_config.get("min_votes", 2), random_state=seed, task=task,
                            lasso_alpha=selection_config.get("lasso_alpha", 0.01))
    if method == "multi_vote":
        return MultiSelectorVote(voters=tuple(selection_config.get("voters", MULTI_VOTE_VOTERS)),
                                 min_votes=selection_config.get("min_votes", "majority"), task=task,
                                 random_state=seed, preprocessing=preprocessing)
    if method == "probe":
        probe = selection_config.get("probe") or {}
        return ProbeSelector(probe=probe.get("column", "random_noise"), n_repeats=probe.get("n_repeats", 10),
                             min_wins=probe.get("min_wins"), holdout_fraction=probe.get("holdout_fraction", 0.25),
                             group_categoricals=probe.get("group_categoricals", True),
                             categorical_features=tuple(categorical_features),
                             forest_params=probe.get("forest_params"), task=task, random_state=seed)
    raise ValueError(f"Unknown feature_selection.method: {method}. Options: vote, multi_vote, probe")


def with_probe(preprocessing_config, selection_config):
    """With the probe selector on, add the probe column to numeric_features (the selector drops it
    again). Otherwise unchanged, so random_noise never reaches a model."""
    selection_config = selection_config or {}
    if not selection_config.get("enabled", False) or selection_config.get("method", "vote") != "probe":
        return preprocessing_config
    probe = (selection_config.get("probe") or {}).get("column", "random_noise")
    if probe in preprocessing_config["numeric_features"]:
        return preprocessing_config
    return {**preprocessing_config, "numeric_features": preprocessing_config["numeric_features"] + [probe]}


def selection_label(selector):
    """Short description of a selector for prints and the scoreboard."""
    if isinstance(selector, ProbeSelector):
        rule = "mean" if selector.min_wins is None else f"{selector.min_wins}/{selector.n_repeats} wins"
        return f"probe ({rule})"
    return f"min_votes {selector.min_votes}"


def selection_search_space(selection_config):
    """What tuning searches for the selector: the config's search_space for "vote", min_votes
    between 2 and the number of voters for "multi_vote", nothing for "probe" (a fixed rule)."""
    method = selection_config.get("method", "vote")
    if method == "probe":
        return {}
    if method == "multi_vote":
        return {"select__min_votes": {"type": "int", "low": 2, "high": len(selection_config.get("voters", MULTI_VOTE_VOTERS))}}
    return dict(selection_config.get("search_space") or {})
