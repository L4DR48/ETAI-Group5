"""The preprocessor inside the model Pipeline (structure from class 10):

1. drop the near-duplicate columns; fill the structural gaps (no purchase history yet) with a fixed value;
2. numeric columns: optional capping -> optional log1p -> scaler -> imputer;
3. categorical columns: missing becomes its own level -> the encoder chosen in config.yaml;
4. optional anomaly score (class 12).
Everything learned is fitted on the training rows only; only target encoding uses the labels.
"""
from functools import partial

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer   # noqa: F401  (makes IterativeImputer importable, as in class 10)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.model_selection import KFold
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler, TargetEncoder,
)

# Number of past purchases a customer needs before each column can exist
NEEDS_PAST_PURCHASES = {
    "days_since_previous_purchase": 1,
    "prior_min_purchase_value": 1,
    "prior_mean_purchase_value": 1,
    "prior_max_purchase_value": 1,
    "prior_std_purchase_value": 2,
    "prior_mean_gap_days": 2,
    "prior_std_gap_days": 3,
    "gap_ratio": 2,
}
DAY_COLUMNS = ["days_since_previous_purchase", "prior_mean_gap_days"]

_SCALERS = {"none": "passthrough", "standard": StandardScaler, "robust": RobustScaler}

# Numeric imputers from class 10 ("iterative" = MICE, "random_forest" = the missForest idea)
_NUMERIC_IMPUTERS = {
    "median": lambda cfg, seed: SimpleImputer(strategy="median"),
    "mean": lambda cfg, seed: SimpleImputer(strategy="mean"),
    "knn": lambda cfg, seed: KNNImputer(n_neighbors=cfg.get("n_neighbors", 5)),
    "iterative": lambda cfg, seed: IterativeImputer(max_iter=cfg.get("max_iter", 10), random_state=seed),
    "random_forest": lambda cfg, seed: IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=cfg.get("n_estimators", 50), min_samples_leaf=5,
                                        random_state=seed, n_jobs=-1),
        max_iter=cfg.get("max_iter", 10), random_state=seed),
}


def numeric_columns(config):
    """numeric_features (original columns) + engineered_features."""
    return config["numeric_features"] + (config.get("engineered_features") or [])


def load_config(path="config.yaml"):
    """Read the project settings."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def fill_no_history(X, no_history_days, no_history_ratio):
    """Fill only the gaps caused by too few past purchases: values become 0, day columns
    no_history_days ("never bought" ~ "bought very long ago") and gap_ratio no_history_ratio.
    Learns nothing; every other NaN is left for the imputer."""
    X = X.copy()
    for col, needed in NEEDS_PAST_PURCHASES.items():
        no_history = X[col].isna() & (X["prior_purchase_count"] < needed)
        if col in DAY_COLUMNS:
            X.loc[no_history, col] = no_history_days
        elif col == "gap_ratio":
            X.loc[no_history, col] = no_history_ratio
        else:
            X.loc[no_history, col] = 0
    return X


class QuantileCapper(BaseEstimator, TransformerMixin):
    """Caps each column at quantiles learned on the training rows; either side can be None."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns)
        self.low_ = None if self.lower is None else X.quantile(self.lower)     # pandas quantile skips NaN
        self.high_ = None if self.upper is None else X.quantile(self.upper)
        return self

    def transform(self, X):
        return X.clip(lower=self.low_, upper=self.high_, axis=1)   # NaN stays NaN

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


class NumericPipeline(Pipeline):
    """The numeric Pipeline, plus one rule: an imputed spend_365d stays between the row's largest
    shorter-window spend and its total past spend (converted to model units first)."""

    def fit_transform(self, X, y=None, **params):
        return self._bound_spend(X, super().fit_transform(X, y, **params))

    def transform(self, X, **params):
        return self._bound_spend(X, super().transform(X, **params))

    def _bound_spend(self, X, transformed):
        field = "spend_365d"
        if "impute" not in self.named_steps or field not in transformed or not X[field].isna().any():
            return transformed

        rows = X.loc[X[field].isna()]
        shorter = [c for c in ("spend_30d", "spend_90d", "spend_180d") if c in rows]
        lower = rows[shorter].max(axis=1).fillna(0).clip(lower=0)
        upper = rows.get("prior_total_spend")
        before_imputation = Pipeline(self.steps[:-1])

        def in_model_units(amount):
            return before_imputation.transform(rows.assign(spend_365d=amount))[field]

        low = in_model_units(lower)
        high = None if upper is None else in_model_units(upper.where(upper >= lower))
        transformed.loc[rows.index, field] = transformed.loc[rows.index, field].clip(low, high)
        return transformed


class AnomalyScore(TransformerMixin, BaseEstimator):
    """Class 12: appends `anomaly_score`, how unusual each row is compared with the training rows
    (higher = more unusual), from an Isolation Forest or the Local Outlier Factor."""

    def __init__(self, method: str = "isolation_forest", n_neighbors: int = 20, random_state=None):
        self.method = method
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X, y=None):
        if self.method == "isolation_forest":
            self.detector_ = IsolationForest(random_state=self.random_state)
        elif self.method == "lof":
            self.detector_ = LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True)
        else:
            raise ValueError(f"Unknown anomaly method: {self.method}. Options: isolation_forest, lof")
        self.detector_.fit(np.asarray(X))
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def fit_transform(self, X, y=None):
        """LOF scores its training rows without counting each row as its own neighbour."""
        self.fit(X)
        if self.method == "lof":
            return X.assign(anomaly_score=-self.detector_.negative_outlier_factor_)
        return self.transform(X)

    def transform(self, X):
        return X.assign(anomaly_score=-self.detector_.score_samples(np.asarray(X)))

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = self.feature_names_in_
        return np.append(np.asarray(input_features, dtype=object), "anomaly_score")


def to_object(X):
    """Categories as plain Python objects with np.nan, which SimpleImputer handles reliably."""
    return X.astype(object).where(X.notna(), np.nan)


class LevelCounts(TransformerMixin, BaseEstimator):
    """Count encoding: each level becomes the number of training rows with that level, and a level
    not seen in training becomes 0. Missing values never reach it: the categorical branch first
    turns them into the level "missing". Gives the same values as category_encoders' CountEncoder
    with handle_unknown=0, without the extra dependency."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.counts_ = {col: X[col].value_counts(dropna=False) for col in X.columns}
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_) if not isinstance(X, pd.DataFrame) else X
        return pd.DataFrame({col: X[col].map(self.counts_[col]).fillna(0).to_numpy(dtype=float)
                             for col in self.feature_names_in_}, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def count_encoder():
    """Each level -> its number of training rows (unknown levels -> 0)."""
    return LevelCounts()


def categoricals_by_levels(X, columns, min_levels, many):
    """The columns with more than `min_levels` levels (many=True) or the others, counted at fit time."""
    return [col for col in columns if (X[col].nunique() > min_levels) == many]


def drop_columns(X, columns):
    """Drops the near-duplicates of another column (|Spearman| > 0.95 in train)."""
    return X.drop(columns=columns)


def names_after_drop(transformer, input_features):
    """Column names after drop_columns (a named function, so the fitted pipeline can be saved)."""
    return [name for name in input_features if name not in transformer.kw_args["columns"]]


def build_preprocessor(config, task="classification"):
    """Unfitted preprocessor of a "preprocessing" config section. `task` only matters for the target
    encoder, which must know whether y is the 0/1 repeat label or the spend."""
    imputation = config.get("imputation", {})
    dropped = config.get("drop_correlated") or []
    without_dropped = lambda columns: [col for col in columns if col not in dropped]   # noqa: E731
    numeric_strategy = imputation.get("numeric_strategy", "median")
    if numeric_strategy not in _NUMERIC_IMPUTERS:
        raise ValueError(f"Unknown numeric_strategy: {numeric_strategy}. Options: {list(_NUMERIC_IMPUTERS)}")

    # Numeric branch (class 10: scale first, then impute)
    numeric_steps = []
    if config.get("cap_quantiles"):
        lower, upper = config["cap_quantiles"]
        if config.get("cap_columns"):
            numeric_steps.append(("cap", ColumnTransformer([("cap", QuantileCapper(lower, upper),
                                                             without_dropped(config["cap_columns"]))],
                                                           remainder="passthrough", verbose_feature_names_out=False)))
        else:
            numeric_steps.append(("cap", QuantileCapper(lower, upper)))       # no list: cap every numeric column
    if config.get("log1p_columns"):
        log1p = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
        numeric_steps.append(("log1p", ColumnTransformer([("log", log1p, without_dropped(config["log1p_columns"]))],
                                                         remainder="passthrough", verbose_feature_names_out=False)))
    scaler = _SCALERS[config.get("scaler", "robust")]
    numeric_steps.append(("scale", scaler() if callable(scaler) else scaler))
    imputer = _NUMERIC_IMPUTERS[numeric_strategy](imputation, imputation.get("random_state"))
    numeric_steps.append(("impute", imputer.set_params(add_indicator=config.get("add_indicator", False))))

    # Categorical encoders:
    #   onehot   rare and unseen levels go to "infrequent"
    #   target   each level -> mean target of its training rows, cross-fitted so a row never sees its own label
    #   ordinal  one integer per level (unseen -1), for trees
    #   count    each level -> its number of training rows
    #   native   no encoding: text for a model that encodes itself (CatBoost)
    #   onehot_target  target encoding for columns with many levels, one-hot for the others
    def categorical_branch(encoder):
        return Pipeline([
            ("to_object", FunctionTransformer(to_object, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encode", encoder),
        ])

    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=config.get("min_frequency", 20),
                           sparse_output=False)
    target = TargetEncoder(target_type="binary" if task == "classification" else "continuous",
                           cv=KFold(n_splits=5, shuffle=True, random_state=config.get("encoder_random_state")))
    categorical = config["categorical_features"]
    encoder = config.get("encoder", "onehot")
    single = {"onehot": lambda: onehot, "target": lambda: target, "count": count_encoder,
              "native": lambda: "passthrough",
              "ordinal": lambda: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)}
    if encoder in single:
        categorical_transformers = [("categorical", categorical_branch(single[encoder]()), categorical)]
    elif encoder == "onehot_target":
        min_levels = config.get("target_encoder_min_levels", 20)
        few = partial(categoricals_by_levels, columns=categorical, min_levels=min_levels, many=False)
        many = partial(categoricals_by_levels, columns=categorical, min_levels=min_levels, many=True)
        categorical_transformers = [("categorical", categorical_branch(onehot), few),
                                    ("categorical_target", categorical_branch(target), many)]
    else:
        raise ValueError(f"Unknown encoder: {encoder}. Options: {list(single) + ['onehot_target']}")

    columns = ColumnTransformer([
        ("numeric", NumericPipeline(numeric_steps), without_dropped(numeric_columns(config))),
        *categorical_transformers,
    ])
    no_history = FunctionTransformer(fill_no_history, feature_names_out="one-to-one",
                                     kw_args={"no_history_days": config["no_history_days"],
                                              "no_history_ratio": config["no_history_ratio"]})
    drop = FunctionTransformer(drop_columns, kw_args={"columns": dropped},
                               feature_names_out=names_after_drop)
    steps = [("drop_correlated", drop), ("no_history", no_history), ("columns", columns)]

    anomaly = config.get("anomaly") or {}
    if anomaly.get("method", "none") != "none":
        if encoder == "native":
            raise ValueError("The anomaly score needs numeric columns: use another encoder or anomaly.method: none")
        steps.append(("anomaly", AnomalyScore(method=anomaly["method"], n_neighbors=anomaly.get("n_neighbors", 20),
                                              random_state=anomaly.get("random_state"))))
    return Pipeline(steps).set_output(transform="pandas")   # keep column names at every step
