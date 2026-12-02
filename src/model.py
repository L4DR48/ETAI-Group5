"""The model Pipeline: preprocessor -> optional VoteSelector (class 08, Section 4) -> classifier."""
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier, GradientBoostingRegressor,
    HistGradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import Lasso, LogisticRegression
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
        steps.append(("select", VoteSelector(min_votes=selection_config.get("min_votes", 2),
                                             random_state=selection_config.get("random_state"))))
    steps.append(("model", build_model(model_config)))
    return Pipeline(steps, memory=memory)
