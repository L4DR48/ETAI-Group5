"""The model Pipeline: preprocessor -> optional VoteSelector (class 08, Section 4) -> classifier."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, GradientBoostingClassifier, GradientBoostingRegressor,
    HistGradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor, VotingClassifier,
)
from sklearn.feature_selection import (
    RFECV, SelectFdr, SelectFromModel, SelectorMixin, f_classif, f_regression, mutual_info_classif,
    mutual_info_regression,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.random_projection import GaussianRandomProjection
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import build_preprocessor


class VoteSelector(SelectorMixin, BaseEstimator):
    """
    Keeps the features chosen by at least `min_votes` of three models, fitted on the training
    rows only: a random forest and gradient boosting vote for features with above-average
    importance, an L1-penalised linear model for features it doesn't shrink to zero.

    task="classification" is the class 08 version, unchanged. task="regression" uses the
    regressor version of each voter, with Lasso(alpha=lasso_alpha) as the L1 model.
    """

    def __init__(self, min_votes: int = 2, random_state=None, task: str = "classification",
                 lasso_alpha: float = 0.01):
        self.min_votes = min_votes
        self.random_state = random_state
        self.task = task
        self.lasso_alpha = lasso_alpha

    def fit(self, X, y):
        if self.task == "classification":      # class 08, Section 4
            forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1).fit(X, y)
            booster = GradientBoostingClassifier(random_state=self.random_state).fit(X, y)
            lasso = LogisticRegression(l1_ratio=1.0, C=0.01, solver="liblinear").fit(X, y)
        elif self.task == "regression":        # same three kinds of voter, for a numeric target
            forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1).fit(X, y)
            booster = GradientBoostingRegressor(random_state=self.random_state).fit(X, y)
            lasso = Lasso(alpha=self.lasso_alpha).fit(X, y)
        else:
            raise ValueError(f"Unknown task: {self.task}. Options: classification, regression")
        # np.ravel: LogisticRegression gives coef_ as 1 row, Lasso as a flat array
        self.votes_ = ((forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
                       + (booster.feature_importances_ > booster.feature_importances_.mean())
                       + (np.abs(np.ravel(lasso.coef_)) > 1e-8))
        self.support_ = self.votes_ >= self.min_votes
        self.n_features_in_ = X.shape[1]
        if hasattr(X, "columns"):              # so transform can check it gets the same columns
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def _get_support_mask(self):
        return self.support_


MULTI_VOTE_VOTERS = ("f_test", "mutual_info", "random_forest", "rfe")


class MultiSelectorVote(SelectorMixin, BaseEstimator):
    """
    Keeps the columns chosen by at least `min_votes` of several selectors, fitted on the training
    rows only. No selector uses a fixed number of columns:
      f_test        SelectFdr with the F-test (alpha 0.05, false discovery rate)
      mutual_info   columns whose mutual information with the target is above the mean
      random_forest SelectFromModel(random forest, threshold="mean"): above-average importance
      rfe           RFECV with a linear model, scored on TimeSeriesSplit(3) (rows must be sorted by date)
    min_votes "majority" = len(voters) // 2 + 1. votes_ holds the votes per column (a pandas Series).
    If no column reaches min_votes, the column(s) with the most votes are kept.
    """

    def __init__(self, voters=MULTI_VOTE_VOTERS, min_votes="majority", task="classification", random_state=None):
        self.voters = voters
        self.min_votes = min_votes
        self.task = task
        self.random_state = random_state

    def required_votes(self):
        """min_votes as a number: "majority" (len // 2 + 1) or an int between 1 and the number of voters."""
        n_voters = len(self.voters)
        if self.min_votes == "majority":
            return n_voters // 2 + 1
        if isinstance(self.min_votes, (int, np.integer)) and not isinstance(self.min_votes, bool) \
                and 1 <= self.min_votes <= n_voters:
            return int(self.min_votes)
        raise ValueError(f"min_votes must be 'majority' or an int between 1 and {n_voters}, not {self.min_votes!r}")

    def fit(self, X, y):
        voters = list(self.voters)
        if len(voters) < 3:
            raise ValueError(f"MultiSelectorVote needs at least 3 voters, got {len(voters)}: {voters}")
        unknown = [voter for voter in voters if voter not in MULTI_VOTE_VOTERS]
        if unknown:
            raise ValueError(f"Unknown voters: {unknown}. Options: {list(MULTI_VOTE_VOTERS)}")
        if self.task not in ("classification", "regression"):
            raise ValueError(f"Unknown task: {self.task}. Options: classification, regression")
        self.required_votes()                                   # checks min_votes before the slow part

        names = np.asarray(X.columns, dtype=object) if hasattr(X, "columns") else \
            np.asarray([f"x{i}" for i in range(X.shape[1])], dtype=object)
        values = np.asarray(X, dtype=float)
        ballots = {voter: self._vote(voter, values, np.asarray(y)) for voter in voters}
        self.ballots_ = pd.DataFrame(ballots, index=names)    # one True/False column per voter
        self.votes_ = self.ballots_.sum(axis=1).astype(int)
        self.n_features_in_ = X.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = names
        return self

    def _vote(self, voter, X, y):
        """The columns one selector votes for (a True/False array)."""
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
        # rfe: drop 10% of the columns per step; the number kept is chosen by time-ordered CV
        model = LogisticRegression(max_iter=2000) if classification else LinearRegression()
        scoring = "roc_auc" if classification else "neg_root_mean_squared_error"
        return RFECV(model, step=0.1, cv=TimeSeriesSplit(n_splits=3), scoring=scoring).fit(X, y).get_support()

    def _get_support_mask(self):
        votes = self.votes_.to_numpy()
        mask = votes >= self.required_votes()
        return mask if mask.any() else votes == votes.max()     # never leave the model with 0 columns


def _adaboost(max_depth=1, **params):
    """AdaBoost over decision trees of depth `max_depth` (stumps by default)."""
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=max_depth), **params)


def _oblique_random_forest(n_estimators=200, n_components=10, random_state=None, n_jobs=None):
    """Bagged trees, each grown on its own random linear combinations of the features (a random
    projection to `n_components` directions), so splits are oblique instead of axis-parallel."""
    tree = Pipeline([("project", GaussianRandomProjection(n_components=n_components, random_state=random_state)),
                     ("tree", DecisionTreeClassifier(random_state=random_state))])
    return BaggingClassifier(estimator=tree, n_estimators=n_estimators, random_state=random_state, n_jobs=n_jobs)


def _xgboost(**params):
    from xgboost import XGBClassifier      # imported here, so the other models run without xgboost installed
    return XGBClassifier(**params)


class SimpleMLP(ClassifierMixin, BaseEstimator):
    """
    MLPClassifier with the hidden layers given as two numbers: hidden_units (neurons per layer)
    and n_layers. MLPClassifier wants hidden_layer_sizes as a tuple, e.g. (64, 64), which Optuna
    can't search from config.yaml; two ints can be (model__hidden_units, model__n_layers).
    The network is built in fit as hidden_layer_sizes = (hidden_units,) * n_layers.
    """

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
}


def build_model(model_config):
    """Unfitted classifier from the "model" section of config.yaml (type + params).
    type "voting": soft-voting ensemble (class on ensembles) of model_config["members"], each
    {name, type, params} built by this same function; it averages the members' predicted
    probabilities (weighted by model_config["weights"], equal if missing), and the decision
    threshold is then applied to that average, as for any model."""
    model_type = model_config["type"]
    if model_type == "voting":
        members = model_config.get("members") or []
        if len(members) < 2:
            raise ValueError("model.type 'voting' needs at least 2 entries in model.members")
        if any(member["type"] == "voting" for member in members):
            raise ValueError("A voting member can't be another voting model")
        return VotingClassifier([(member["name"], build_model(member)) for member in members],
                                voting="soft", weights=model_config.get("weights"))
    if model_type not in MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Options: {list(MODELS) + ['voting']}")
    return MODELS[model_type](**(model_config.get("params") or {}))


def model_label(model_config):
    """Short name for prints and the scoreboard: the type, or "voting(rf+hgb)" for an ensemble."""
    if model_config["type"] == "voting":
        return "voting(" + "+".join(member["name"] for member in model_config["members"]) + ")"
    return model_config["type"]


def model_params_text(model_config):
    """The configured hyperparameters as text; for an ensemble, each member's and the weights."""
    if model_config["type"] == "voting":
        members = "; ".join(f"{m['name']}={m['type']} {m.get('params') or {}}" for m in model_config["members"])
        return f"{members}; weights={model_config.get('weights')}"
    return str(model_config.get("params"))


def model_search_space(model_config, search_spaces):
    """What tuning searches for the model. A single model: tuning.search_spaces[type].
    "voting": built from each member type's search space, model__X renamed model__<name>__X
    (e.g. model__rf__max_depth), plus, with 2 members, model__weights = the first member's
    weight between 0.5 and 1.0 (the second gets 1 - that, so it never gets the larger share, and
    1.0 = the first member alone; see pipeline_params in src/tuning.py)."""
    members = model_config["members"] if model_config["type"] == "voting" else [model_config]
    missing = [m["type"] for m in members if m["type"] not in search_spaces]
    if missing:
        raise ValueError(f"tuning is enabled but config.yaml has no tuning.search_spaces for {missing}. "
                         "Add one, or set tuning.enabled: false.")
    if model_config["type"] != "voting":
        return dict(search_spaces[model_config["type"]])
    space = {}
    for member in members:
        for name, spec in search_spaces[member["type"]].items():
            space[name.replace("model__", f"model__{member['name']}__", 1)] = spec
    if len(members) == 2:
        # 0.5-1.0: the first member always gets at least half; 1.0 = the first member alone (second gets 0)
        space["model__weights"] = {"type": "first_weight", "low": 0.5, "high": 1.0}
    return space


def describe_params(params, model_config):
    """Chosen hyperparameters as text lines. For an ensemble: one line per member, then the weights."""
    def show(value):
        return f"{value:.4g}" if isinstance(value, float) else str(value)

    if model_config["type"] != "voting":
        return [f"{name.replace('model__', ''):<20s} {show(value)}" for name, value in params.items()]
    lines, used = [], set()
    for member in model_config["members"]:
        prefix = f"model__{member['name']}__"
        chosen = {name: value for name, value in params.items() if name.startswith(prefix)}
        used |= set(chosen)
        lines.append(f"{member['name']} ({member['type']}): "
                     + (", ".join(f"{name[len(prefix):]}={show(v)}" for name, v in chosen.items()) or "not tuned"))
    if "model__weights" in params:          # the tuned weight of the first member; the second gets the rest
        first = params["model__weights"]
        weights = [first, 1 - first]
    else:
        weights = model_config.get("weights") or [1] * len(model_config["members"])
    lines.append("weights: " + ", ".join(f"{m['name']} {show(float(w))}" for m, w in zip(model_config["members"], weights)))
    used.add("model__weights")
    lines += [f"{name:<20s} {show(value)}" for name, value in params.items() if name not in used]   # e.g. select__min_votes
    return lines


def build_pipeline(preprocessing_config, model_config, selection_config=None, memory=None):
    """Unfitted Pipeline: "prep" (build_preprocessor) -> "select" (VoteSelector, only when
    selection_config has enabled: true) -> "model". Steps are named so the tuning search spaces
    can address them (model__max_depth, select__min_votes)."""
    steps = [("prep", build_preprocessor(preprocessing_config))]
    selection_config = selection_config or {}
    if selection_config.get("enabled", False):
        steps.append(("select", build_selector(selection_config)))
    steps.append(("model", build_model(model_config)))
    return Pipeline(steps, memory=memory)


def build_selector(selection_config, task="classification"):
    """The feature-selection step named by feature_selection.method: "vote" (VoteSelector, the
    default) or "multi_vote" (MultiSelectorVote with feature_selection.voters)."""
    method = selection_config.get("method", "vote")
    if method == "vote":
        return VoteSelector(min_votes=selection_config.get("min_votes", 2),
                            random_state=selection_config.get("random_state"))
    if method == "multi_vote":
        return MultiSelectorVote(voters=tuple(selection_config.get("voters", MULTI_VOTE_VOTERS)),
                                 min_votes=selection_config.get("min_votes", "majority"), task=task,
                                 random_state=selection_config.get("random_state"))
    raise ValueError(f"Unknown feature_selection.method: {method}. Options: vote, multi_vote")


def selection_search_space(selection_config):
    """What tuning searches for the selection step: the config's search_space for "vote";
    for "multi_vote", select__min_votes between 2 and the number of voters."""
    if selection_config.get("method", "vote") == "multi_vote":
        n_voters = len(selection_config.get("voters", MULTI_VOTE_VOTERS))
        return {"select__min_votes": {"type": "int", "low": 2, "high": n_voters}}
    return dict(selection_config.get("search_space") or {})
