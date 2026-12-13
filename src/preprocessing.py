"""The preprocessor that goes inside the model Pipeline.

1. fill_no_history: structural gaps (the customer has no history yet) get a fixed value.
2. Numeric columns: optional capping -> optional log1p -> scaler -> imputer, with annual spend bounds.
3. Categorical columns: missing becomes its own category -> an encoder chosen in config.yaml (one-hot,
   target, one-hot + target for the many-level columns, ordinal, or count).
4. Optional anomaly score (class 12): one extra column, how unusual each row is compared with the training rows.

Structure from class 10 (10_missing_values.ipynb): _NUMERIC_IMPUTERS chosen with numeric_strategy,
and numeric columns scaled first, then imputed. Everything learned (quantiles, scaler, imputer,
encoder) is fitted on training rows only. Only target encoding uses the training labels.
"""
from functools import partial

import numpy as np
from sklearn.model_selection import KFold
import yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer   # noqa: F401  (makes IterativeImputer importable, as in class 10)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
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

# Numeric imputers, copied from class 10. "iterative" is MICE with one completed dataset;
# "random_forest" is the missForest idea. They learn only from the feature columns, never the target.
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
    """All numeric model inputs: the original columns (numeric_features) plus the new ones from feature
    engineering (engineered_features), which config.yaml lists apart."""
    return config["numeric_features"] + (config.get("engineered_features") or [])


def load_config(path="config.yaml"):
    """Read the project settings."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def fill_no_history(X, no_history_days, no_history_ratio):
    """Structural gaps: fill a value only where it is missing because the customer has too few
    past purchases. Value columns become 0 (no past purchase, so no past value or variation);
    day columns become no_history_days ("never bought" is closest to "bought very long ago");
    gap_ratio becomes no_history_ratio (these customers repeat like the "very late" ones).
    Row-wise, learns nothing. Any other NaN is left for the imputer."""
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
    """Caps each column at a lower and upper quantile learned on the training rows (NaN ignored).
    Either side can be None, e.g. lower=None caps only the high values."""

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
    """Keep annual spend estimates within the row's known spending limits."""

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
        # Limits in euros must pass through the *annual* cap, log and scaler.
        # Other spend columns have their own fitted scales and cannot be compared directly.
        before_imputation = Pipeline(self.steps[:-1])

        def in_model_units(amount):
            return before_imputation.transform(rows.assign(spend_365d=amount))[field]

        low = in_model_units(lower)
        high = None if upper is None else in_model_units(upper.where(upper >= lower))
        transformed.loc[rows.index, field] = transformed.loc[rows.index, field].clip(low, high)
        return transformed


class AnomalyScore(TransformerMixin, BaseEstimator):
    """
    Appends one column, `anomaly_score`, to the preprocessed features: how unusual each row is
    compared with the training rows (higher = more unusual). `method` is "isolation_forest"
    (the score is the theory's s(x), about 0.5 for ordinary rows and close to 1 for anomalies)
    or "lof" (the Local Outlier Factor, about 1 for ordinary rows; `n_neighbors` should be
    larger than the largest group of identical rows). The detector is fitted on the training
    rows only and then scores any rows, so it runs unchanged in CV and on data to predict.
    From class 12 (12_outliers.ipynb, Section 7); returns a DataFrame, for our pandas output.
    """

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
        # Fit and score on plain arrays (np.asarray), so the detector never sees column names and LOF
        # doesn't warn "X does not have valid feature names"; the names are kept here for the output
        self.detector_.fit(np.asarray(X))
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def fit_transform(self, X, y=None):
        """Fits on X and scores it. LOF scores its own training rows without counting each row as its own neighbour."""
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
    """Replaces each level by its number of training rows (0 for a level never seen in training).
    Used only when category_encoders is not installed; it does what its CountEncoder does."""

    def fit(self, X, y=None):
        self.counts_ = {col: X[col].value_counts() for col in X.columns}
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        return X.apply(lambda column: column.map(self.counts_[column.name]).fillna(0).astype(float))

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def count_encoder():
    """category_encoders' CountEncoder if installed (unknown and missing levels -> 0), else LevelCounts."""
    try:
        from category_encoders import CountEncoder
    except ImportError:
        return LevelCounts()
    return CountEncoder(handle_unknown=0, handle_missing=0)


def categoricals_by_levels(X, columns, min_levels, many):
    """The listed categorical columns with more than `min_levels` levels in X (many=True) or the others.
    ColumnTransformer calls it at fit time, so the levels are counted on the training rows only."""
    return [col for col in columns if (X[col].nunique() > min_levels) == many]


def drop_columns(X, columns):
    """Drops the listed columns (near-duplicates of another column, |Spearman| > 0.95 in train)."""
    return X.drop(columns=columns)


def names_after_drop(transformer, input_features):
    """Column names left after drop_columns (a named function, so the fitted pipeline can be saved)."""
    return [name for name in input_features if name not in transformer.kw_args["columns"]]


TASKS = ("classification", "regression")


def build_preprocessor(config, task="classification"):
    """Unfitted preprocessor described by the "preprocessing" section of config.yaml.
    task: "classification" (y = repeat_purchase_90d, 0/1) or "regression" (y = the spend). Only the
    target encoder depends on it: it learns from y, so it must know what kind of target y is."""
    if task not in TASKS:
        raise ValueError(f"Unknown task: {task}. Options: {list(TASKS)}")
    imputation = config.get("imputation", {})
    dropped = config.get("drop_correlated") or []
    without_dropped = lambda columns: [col for col in columns if col not in dropped]   # noqa: E731
    numeric_strategy = imputation.get("numeric_strategy", "median")
    if numeric_strategy not in _NUMERIC_IMPUTERS:
        raise ValueError(f"Unknown numeric_strategy: {numeric_strategy}. Options: {list(_NUMERIC_IMPUTERS)}")

    # Numeric branch: optional capping -> optional log1p -> scaler -> imputer (class 10: scale first, then impute)
    numeric_steps = []
    if config.get("cap_quantiles"):
        lower, upper = config["cap_quantiles"]
        if config.get("cap_columns"):
            # Only the cap_columns are capped; the others pass through unchanged (like log1p_columns below)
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

    # Categorical branches: missing is its own category in both, then
    #   one-hot: rare and unseen levels go to "infrequent";
    #   target:  each level becomes the mean target of its training rows: the repeat rate in the
    #            classification, the mean spend in the regression. TargetEncoder cross-fits inside
    #            fit (each training row is encoded without its own label), and it is fitted on each
    #            training fold only, like every step of the Pipeline. Unseen levels get the overall mean.
    #            It gets the same y as the rest of the pipeline: if the regression is trained on
    #            log(spend), the encoder sees the log too.
    #   ordinal: one integer per level (unseen levels -1); for tree models.
    #   count:   each level replaced by its number of training rows (unseen levels 0).
    #   native:  no encoding: the levels reach the model as text, for a model that encodes them itself
    #            inside its own fit (CatBoost). Only CatBoost accepts text columns.
    def categorical_branch(encoder):
        return Pipeline([
            ("to_object", FunctionTransformer(to_object, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encode", encoder),
        ])

    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=config.get("min_frequency", 20),
                           sparse_output=False)
    # "binary" for the 0/1 repeat target; "continuous" for the spend. With "binary" and the spend there is
    # no error, but each spend becomes its position among the distinct values (0, 1, 2, ...) and the
    # encoder averages those positions, not euros. The same shuffled KFold works for both kinds of target.
    target = TargetEncoder(target_type="binary" if task == "classification" else "continuous",
                           cv=KFold(n_splits=5, shuffle=True, random_state=config.get("encoder_random_state")))
    categorical = config["categorical_features"]
    encoder = config.get("encoder", "onehot")
    if encoder == "onehot":
        categorical_transformers = [("categorical", categorical_branch(onehot), categorical)]
    elif encoder == "target":
        categorical_transformers = [("categorical", categorical_branch(target), categorical)]
    elif encoder == "ordinal":
        ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        categorical_transformers = [("categorical", categorical_branch(ordinal), categorical)]
    elif encoder == "count":
        categorical_transformers = [("categorical", categorical_branch(count_encoder()), categorical)]
    elif encoder == "native":
        categorical_transformers = [("categorical", categorical_branch("passthrough"), categorical)]
    elif encoder == "onehot_target":
        min_levels = config.get("target_encoder_min_levels", 20)
        few = partial(categoricals_by_levels, columns=categorical, min_levels=min_levels, many=False)
        many = partial(categoricals_by_levels, columns=categorical, min_levels=min_levels, many=True)
        categorical_transformers = [("categorical", categorical_branch(onehot), few),
                                    ("categorical_target", categorical_branch(target), many)]
    else:
        raise ValueError(f"Unknown encoder: {encoder}. Options: onehot, target, onehot_target, ordinal, count, native")

    columns = ColumnTransformer([
        ("numeric", NumericPipeline(numeric_steps), without_dropped(numeric_columns(config))),
        *categorical_transformers,
    ])
    no_history = FunctionTransformer(fill_no_history, feature_names_out="one-to-one",
                                     kw_args={"no_history_days": config["no_history_days"],
                                              "no_history_ratio": config["no_history_ratio"]})
    # Correlation filter first: it never uses the target, so deciding it on train doesn't leak labels
    drop = FunctionTransformer(drop_columns, kw_args={"columns": dropped},
                               feature_names_out=names_after_drop)
    steps = [("drop_correlated", drop), ("no_history", no_history), ("columns", columns)]

    # Optional last step (class 12): append how unusual each row is, as one more feature
    anomaly = config.get("anomaly") or {}
    if anomaly.get("method", "none") != "none":
        if encoder == "native":
            raise ValueError("The anomaly score needs numeric columns: use another encoder or anomaly.method: none")
        steps.append(("anomaly", AnomalyScore(method=anomaly["method"], n_neighbors=anomaly.get("n_neighbors", 20),
                                              random_state=anomaly.get("random_state"))))
    preprocessor = Pipeline(steps)
    return preprocessor.set_output(transform="pandas")   # keep column names at every step
