"""The model Pipeline: preprocessor -> optional VoteSelector (class 08, Section 4) -> classifier."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier, GradientBoostingRegressor,
    HistGradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.feature_selection import (
    RFECV, SelectFdr, SelectFromModel, SelectorMixin, f_classif, f_regression, mutual_info_classif,
    mutual_info_regression,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.naive_bayes import GaussianNB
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
}


def build_model(model_config):
    """Unfitted classifier from the "model" section of config.yaml (type + params)."""
    model_type = model_config["type"]
    if model_type not in MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Options: {list(MODELS)}")
    return MODELS[model_type](**(model_config.get("params") or {}))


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
