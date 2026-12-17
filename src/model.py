"""The model Pipeline: preprocessor -> optional selector (VoteSelector, class 08 Section 4; MultiSelectorVote;
ProbeSelector) -> classifier."""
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
            lasso = LogisticRegression(l1_ratio=1.0, C=0.01, solver="liblinear",
                                       random_state=self.random_state).fit(X, y)
        elif self.task == "regression":        # same three kinds of voter, for a numeric target
            forest = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1).fit(X, y)
            booster = GradientBoostingRegressor(random_state=self.random_state).fit(X, y)
            # max_iter: spend is in EUR (a large scale), so the default 1000 steps stop before it converges
            lasso = Lasso(alpha=self.lasso_alpha, max_iter=20000).fit(X, y)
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
      rfe           RFE with a linear model, refitting preprocessing in each time split
    min_votes "majority" = len(voters) // 2 + 1. votes_ holds the votes per column (a pandas Series).
    If no column reaches min_votes, the column(s) with the most votes are kept.
    """

    def __init__(self, voters=MULTI_VOTE_VOTERS, min_votes="majority", task="classification", random_state=None,
                 preprocessing=None):
        self.preprocessing = preprocessing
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

    def fit(self, X, y, *, cv=None, rfe_inputs=None):
        voters = list(self.voters)
        if len(voters) < 3:
            raise ValueError(f"MultiSelectorVote needs at least 3 voters, got {len(voters)}: {voters}")
        unknown = [voter for voter in voters if voter not in MULTI_VOTE_VOTERS]
        if unknown:
            raise ValueError(f"Unknown voters: {unknown}. Options: {list(MULTI_VOTE_VOTERS)}")
        if self.task not in ("classification", "regression"):
            raise ValueError(f"Unknown task: {self.task}. Options: classification, regression")
        self.required_votes()                                   # checks min_votes before the slow part
        if "rfe" in voters and (not cv or rfe_inputs is None or self.preprocessing is None):
            raise ValueError("RFE requires date splits and unencoded inputs. Use build_pipeline with "
                             "selector_fit_params or regression_selector_fit_params and the preprocessing settings.")

        names = np.asarray(X.columns, dtype=object) if hasattr(X, "columns") else \
            np.asarray([f"x{i}" for i in range(X.shape[1])], dtype=object)
        values = np.asarray(X, dtype=float)
        ballots = {}
        for voter in voters:
            if voter == "rfe":
                ballots[voter] = self._rfe_vote(values, np.asarray(y), cv, rfe_inputs)
            else:
                ballots[voter] = self._vote(voter, values, np.asarray(y))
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
        raise ValueError(f"Unknown voter: {voter}")

    def _rfe_split(self, x_train, x_val, y_train):
        """Only this split's training rows determine imputation, scaling and encoding."""
        prep = build_preprocessor(self.preprocessing, task=self.task)
        return prep.fit_transform(x_train, y_train), prep.transform(x_val)

    def _rfe_vote(self, X, y, cv, inputs):
        """Choose the retained fraction on earlier windows, then refit RFE for this vote."""
        classification = self.task == "classification"
        model = LogisticRegression(solver="newton-cholesky") if classification else LinearRegression()
        scorer = get_scorer("roc_auc" if classification else "neg_root_mean_squared_error")
        # One-hot widths can vary with the dates. Compare proportions rather than
        # sharing a category vocabulary across splits. The first candidate keeps one column.
        fractions = np.linspace(0, 1, 11)
        scores = []
        for (train, val), (raw_train, raw_val) in zip(cv, inputs, strict=True):
            a, b = self._rfe_split(raw_train, raw_val, y[train])
            fold_scores = {}
            counts = np.maximum(1, np.rint(fractions * a.shape[1]).astype(int))
            for count in np.unique(counts):
                subset = RFE(model, n_features_to_select=int(count), step=0.1)
                subset.fit(a, y[train])
                fold_scores[count] = scorer(subset, b, y[val])
            scores.append([fold_scores[count] for count in counts])
        self.rfe_scores_ = pd.Series(np.mean(scores, axis=0), index=fractions)
        self.rfe_fraction_ = float(self.rfe_scores_.idxmax())
        keep = max(1, round(self.rfe_fraction_ * X.shape[1]))
        return RFE(model, n_features_to_select=keep, step=0.1).fit(X, y).get_support()

    def _get_support_mask(self):
        votes = self.votes_.to_numpy()
        mask = votes >= self.required_votes()
        return mask if mask.any() else votes == votes.max()     # never leave the model with 0 columns


PROBE_FOREST = {"n_estimators": 200, "min_samples_leaf": 14, "max_features": "sqrt", "class_weight": "balanced"}


class ProbeSelector(SelectorMixin, BaseEstimator):
    """
    Keeps only the variables that are more important than a column of pure noise, the "probe"
    (the idea of Boruta: Kursa & Rudnicki, 2010, Journal of Statistical Software 36(11)). Here the
    probe is random_noise, a column the data already has. The probe itself is always dropped.

    fit uses the training rows of the fold only (as every selector here):
      1. selector_fit_params builds a separate date-aligned holdout, leaving the label gap
         and fitting its own preprocessing on the earlier rows.
      2. n_repeats times: a random forest (`forest_params`, a new seed each time) is fitted and each
         variable's permutation importance is measured on the holdout: how much ROC AUC drops when
         its columns are shuffled. ROC AUC, not F1, because it doesn't depend on a threshold.
      3. A variable is kept if it beats the probe: on the mean over the repeats (min_wins=None), or in
         at least `min_wins` of the n_repeats (each repeat compares the variable and the probe on the
         same forest). If no variable beats it, the one with the highest mean importance is kept.

    Why permutation importance on held-out rows and not the forest's impurity importance: impurity
    importance is measured on the training rows and favours continuous columns with many possible
    splits, such as random_noise itself, so noise would look important.

    One-hot columns are grouped by their original variable (group_categoricals): all the columns of
    a variable are shuffled together (with the same row order, so each row stays a valid one-hot row)
    and the variable is kept or dropped as a whole. Column by column, a rare level carries little on
    its own and a variable would be dropped piecemeal; the question is whether the variable (e.g.
    salesperson) is useful, not one of its levels.

    Caveat: with correlated variables, permutation importance understates each one (the forest
    still has the partner), so "below the probe" means "no information the other variables don't
    already carry", not "useless".

    After fit: importances_ (variable x repeat), summary_ (mean, std, wins against the probe, kept),
    groups_ (the variable of each input column).
    """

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
        """The original variable of a preprocessed column: "numeric__gap_ratio" -> "gap_ratio",
        "categorical__salesperson_VLOOKUP Master 1" -> "salesperson" (when grouping)."""
        name = column.split("__", 1)[-1]                    # drop the ColumnTransformer prefix
        if self.group_categoricals:
            # longest match first, in case one categorical name starts with another
            for original in sorted(self.categorical_features, key=len, reverse=True):
                if name == original or name.startswith(original + "_"):
                    return original
        return name

    def fit(self, X, y, *, holdout=None):
        if self.task != "classification":
            raise ValueError("ProbeSelector scores ROC AUC, so it is for the classification task only")
        if not hasattr(X, "columns"):
            raise ValueError("ProbeSelector needs the column names (the preprocessor outputs pandas)")
        if self.min_wins is not None and not 1 <= self.min_wins <= self.n_repeats:
            raise ValueError(f"min_wins must be null or between 1 and n_repeats ({self.n_repeats})")
        columns = np.asarray(X.columns, dtype=object)
        self.groups_ = pd.Series([self._variable(c) for c in columns], index=columns)
        if self.probe not in set(self.groups_):
            raise ValueError(f"The probe column '{self.probe}' is not among the inputs: add it to "
                             "preprocessing.numeric_features (main.py does it when method is 'probe')")

        if holdout is None:
            raise ValueError("ProbeSelector needs a separate time holdout. Use selector_fit_params.")
        if holdout.y_train.nunique() != 2 or holdout.y_val.nunique() != 2:
            raise ValueError("The probe needs both classes in each part of the holdout.")
        fit_X, fit_y = np.asarray(holdout.X_train, dtype=float), np.asarray(holdout.y_train)
        hold_X, hold_y = np.asarray(holdout.X_val, dtype=float), np.asarray(holdout.y_val)
        # Levels visible at the end of training may not exist in the earlier fit.
        groups = np.asarray([self._variable(c) for c in holdout.X_train.columns])
        variables = list(dict.fromkeys(groups))
        positions = {v: np.flatnonzero(groups == v) for v in variables}

        rng = np.random.default_rng(self.random_state)
        importances = np.zeros((len(variables), self.n_repeats))
        for r in range(self.n_repeats):
            seed = int(rng.integers(2**31 - 1))
            forest = RandomForestClassifier(**(self.forest_params or PROBE_FOREST), random_state=seed,
                                            n_jobs=-1).fit(fit_X, fit_y)
            base = roc_auc_score(hold_y, forest.predict_proba(hold_X)[:, 1])
            for i, variable in enumerate(variables):
                shuffled = hold_X.copy()
                cols = positions[variable]
                shuffled[:, cols] = hold_X[rng.permutation(len(hold_X))][:, cols]   # whole variable, same order
                importances[i, r] = base - roc_auc_score(hold_y, forest.predict_proba(shuffled)[:, 1])

        self.importances_ = pd.DataFrame(importances, index=variables,
                                         columns=[f"repeat_{r + 1}" for r in range(self.n_repeats)])
        probe = self.importances_.loc[self.probe]
        wins = (self.importances_.gt(probe, axis=1)).sum(axis=1)          # paired: same forest per repeat
        mean = self.importances_.mean(axis=1)
        kept = mean > mean[self.probe] if self.min_wins is None else wins >= self.min_wins
        kept[self.probe] = False
        if not kept.any():                                                 # never leave the model with 0 columns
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


class CatBoostModel(ClassifierMixin, BaseEstimator):
    """
    CatBoostClassifier that finds its categorical columns itself: the columns of X that are not numeric.
    With preprocessing.encoder "native" the categories arrive as text, and CatBoost encodes them inside
    its own fit with ordered target statistics: each row's level is encoded with the targets of the rows
    before it in a random order, so a row's own label never enters its encoding (the same concern as the
    cross-fitting of our TargetEncoder). Rare and unseen levels need no "infrequent" group. With any
    other encoder every column is numeric and this is a plain gradient-boosting model.
    The parameters are CatBoost's own; auto_class_weights="Balanced" plays the role of class_weight.
    """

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
        from catboost import CatBoostClassifier     # imported here, so the other models run without catboost
        X = pd.DataFrame(X)
        self.cat_features_ = [col for col in X.columns if not pd.api.types.is_numeric_dtype(X[col])]
        self.model_ = CatBoostClassifier(
            iterations=self.iterations, learning_rate=self.learning_rate, depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg, auto_class_weights=self.auto_class_weights,
            random_seed=self.random_state, thread_count=self.thread_count,
            verbose=0, allow_writing_files=False)    # no training log, no catboost_info/ folder
        self.model_.fit(X, np.asarray(y), cat_features=self.cat_features_)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(pd.DataFrame(X))

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def _xgboost_regressor(**params):
    from xgboost import XGBRegressor        # imported here so the other models run without xgboost installed
    return XGBRegressor(**params)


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
    """Unfitted classifier from the "model" section of config.yaml (type + params). With
    task="regression": the regressor of that type (REGRESSORS) from the "regression.model" section.
    type "voting": soft-voting ensemble (class on ensembles) of model_config["members"], each
    {name, type, params} built by this same function; it averages the members' predicted
    probabilities (weighted by model_config["weights"], equal if missing), and the decision
    threshold is then applied to that average, as for any model."""
    model_type = model_config["type"]
    if task == "regression":
        if model_type not in REGRESSORS:
            raise ValueError(f"Unknown regression model type: {model_type}. Options: {list(REGRESSORS)}")
        return REGRESSORS[model_type](**(model_config.get("params") or {}))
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
    1.0 = the first member alone; see pipeline_params below)."""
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


def build_pipeline(preprocessing_config, model_config, selection_config=None, memory=None, task="classification"):
    """Unfitted Pipeline: "prep" (build_preprocessor) -> "select" (the selector of
    feature_selection.method, only when selection_config has enabled: true) -> "model". Steps are named so the tuning search spaces
    can address them (model__max_depth, select__min_votes).
    task: "classification" (the default) or "regression"; the target encoder and the selector use it."""
    steps = [("prep", build_preprocessor(preprocessing_config, task=task))]
    selection_config = selection_config or {}
    if selection_config.get("enabled", False):
        if preprocessing_config.get("encoder") == "native":
            raise ValueError("Feature selection needs numeric columns: use another encoder or turn selection off")
        if task == "regression" and selection_config.get("method", "vote") == "probe":
            raise ValueError("feature_selection.method 'probe' is for classification only (ProbeSelector "
                             "measures ROC AUC): use 'vote' or 'multi_vote' for the regression, or turn selection off")
        steps.append(("select", build_selector(selection_config, task=task, preprocessing=preprocessing_config,
                                                categorical_features=preprocessing_config["categorical_features"])))
    steps.append(("model", build_model(model_config, task)))
    return Pipeline(steps, memory=memory)


def build_selector(selection_config, task="classification", categorical_features=(), preprocessing=None):
    """The feature-selection step named by feature_selection.method: "vote" (VoteSelector, the
    default), "multi_vote" (MultiSelectorVote with feature_selection.voters) or "probe"
    (ProbeSelector with feature_selection.probe; `categorical_features` lets it group one-hot columns)."""
    method = selection_config.get("method", "vote")
    if method == "vote":
        # task and lasso_alpha: the regression version of the voters (lasso_alpha is only used there)
        return VoteSelector(min_votes=selection_config.get("min_votes", 2),
                            random_state=selection_config.get("random_state"), task=task,
                            lasso_alpha=selection_config.get("lasso_alpha", 0.01))
    if method == "multi_vote":
        return MultiSelectorVote(voters=tuple(selection_config.get("voters", MULTI_VOTE_VOTERS)),
                                 min_votes=selection_config.get("min_votes", "majority"), task=task,
                                 random_state=selection_config.get("random_state"), preprocessing=preprocessing)
    if method == "probe":
        probe = selection_config.get("probe") or {}
        return ProbeSelector(probe=probe.get("column", "random_noise"), n_repeats=probe.get("n_repeats", 10),
                             min_wins=probe.get("min_wins"), holdout_fraction=probe.get("holdout_fraction", 0.25),
                             group_categoricals=probe.get("group_categoricals", True),
                             categorical_features=tuple(categorical_features),
                             forest_params=probe.get("forest_params"), task=task,
                             random_state=selection_config.get("random_state"))
    raise ValueError(f"Unknown feature_selection.method: {method}. Options: vote, multi_vote, probe")


def with_probe(preprocessing_config, selection_config):
    """The preprocessing settings with the probe column added to numeric_features when the probe
    selector is on (it needs the column to compare against; the selector always drops it after).
    Otherwise unchanged, so random_noise never reaches a model by accident."""
    selection_config = selection_config or {}
    if not selection_config.get("enabled", False) or selection_config.get("method", "vote") != "probe":
        return preprocessing_config
    probe = (selection_config.get("probe") or {}).get("column", "random_noise")
    if probe in preprocessing_config["numeric_features"]:
        return preprocessing_config
    return {**preprocessing_config, "numeric_features": preprocessing_config["numeric_features"] + [probe]}


def selection_label(selector):
    """Short description of a fitted or unfitted selector, for prints and the scoreboard."""
    if isinstance(selector, ProbeSelector):
        rule = "mean" if selector.min_wins is None else f"{selector.min_wins}/{selector.n_repeats} wins"
        return f"probe ({rule})"
    return f"min_votes {selector.min_votes}"


def selection_search_space(selection_config):
    """What tuning searches for the selection step: the config's search_space for "vote";
    for "multi_vote", select__min_votes between 2 and the number of voters; nothing for "probe"."""
    if selection_config.get("method", "vote") == "probe":
        return {}                     # fixed rule (beat the noise), not tuned against F1
    if selection_config.get("method", "vote") == "multi_vote":
        n_voters = len(selection_config.get("voters", MULTI_VOTE_VOTERS))
        return {"select__min_votes": {"type": "int", "low": 2, "high": n_voters}}
    return dict(selection_config.get("search_space") or {})
