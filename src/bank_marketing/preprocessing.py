"""Shared pre-call feature preparation for the Bank Marketing notebooks."""

import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

HISTORY_INDICATOR = "recency_known"
MACRO_FEATURES = ("emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed")
MACRO_CORRELATED = ("emp.var.rate", "euribor3m", "nr.employed")
DEFERRED_FEATURES = ("campaign", *MACRO_FEATURES)
EXCLUDED_FEATURES = ("duration", *DEFERRED_FEATURES)
BASE_FEATURES = (
    "age", "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "pdays", "previous", "poutcome",
)
ENGINEERED_FEATURES = ("age_squared", "credit_count", "contact_month")
EXPERIMENT_FEATURE_SETS = {
    "baseline": BASE_FEATURES,
    "engineered": BASE_FEATURES,
    "all_macro": (*BASE_FEATURES, *MACRO_FEATURES),
    "reduced_macro": (*BASE_FEATURES, "cons.price.idx", "cons.conf.idx", "euribor3m"),
    "macro_pca": (*BASE_FEATURES, *MACRO_FEATURES),
    "campaign_raw": (*BASE_FEATURES, "campaign"),
    "campaign_log": (*BASE_FEATURES, "campaign"),
}


def prepare_campaign_history(features, add_history_indicator=False):
    prepared = features.copy()
    pdays = prepared["pdays"]
    unknown_recency = pdays.eq(999)
    prepared["pdays"] = pdays.mask(unknown_recency)
    if add_history_indicator:
        prepared[HISTORY_INDICATOR] = (
            pdays.notna() & ~unknown_recency
        ).astype("int8")
    return prepared


def make_numerical_pipeline(scale_numeric):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler() if scale_numeric else "passthrough"),
    ])


def make_column_transformer(numerical_columns, scale_numeric, add_history_indicator,
                            categorical_columns=None, native=False, drop_first=False):
    if categorical_columns is None:
        categorical_columns = make_column_selector(dtype_include=["object", "string", "category"])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", "passthrough" if native else
         OneHotEncoder(handle_unknown="ignore", drop="first" if drop_first else None)),
    ])
    transformers = [
        ("numeric", make_numerical_pipeline(scale_numeric), numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ]
    if add_history_indicator:
        transformers.append(("history", "passthrough", [HISTORY_INDICATOR]))
    columns = ColumnTransformer(transformers, verbose_feature_names_out=not native)
    if native:
        columns.set_output(transform="pandas")
    return columns


def make_preprocessing_pipeline(numerical_columns, *, add_history_indicator=False,
                                scale_numeric=True, categorical_columns=None,
                                native=False, drop_first=False):
    return Pipeline([
        ("campaign_history", FunctionTransformer(
            prepare_campaign_history,
            kw_args={"add_history_indicator": add_history_indicator},
        )),
        ("columns", make_column_transformer(numerical_columns, scale_numeric, add_history_indicator,
                                            categorical_columns, native, drop_first)),
    ])


def prepare_experiment_features(features, *, feature_set, engineered_features):
    prepared = features.loc[:, list(EXPERIMENT_FEATURE_SETS[feature_set])].copy()
    if "age_squared" in engineered_features:
        prepared["age_squared"] = (prepared["age"] - 40) ** 2
    if "credit_count" in engineered_features:
        credit = prepared[["housing", "loan"]]
        known = credit.isin(["yes", "no"]).all(axis=1)
        prepared["credit_count"] = credit.eq("yes").sum(axis=1).where(known)
    if "contact_month" in engineered_features:
        prepared["contact_month"] = prepared["contact"] + " / " + prepared["month"]
    if feature_set == "campaign_log":
        prepared["campaign_log"] = np.log1p(prepared.pop("campaign"))
    return prepared


def make_experiment_preprocessor(
    features, feature_set="baseline", *, scale_numeric=True, engineered_features=None,
    exclude=(), add_history_indicator=False, native=False, drop_first=False,
):
    """Build an unfitted pipeline for a single feature-set experiment."""
    if feature_set not in EXPERIMENT_FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {feature_set}")
    if engineered_features is None:
        engineered_features = ENGINEERED_FEATURES if feature_set == "engineered" else ()
    if set(engineered_features) - set(ENGINEERED_FEATURES):
        raise ValueError("Unknown engineered feature")
    feature_options = {"feature_set": feature_set, "engineered_features": tuple(engineered_features)}
    schema = prepare_experiment_features(features.iloc[:0], **feature_options)
    schema = schema.drop(columns=list(exclude))
    numeric = schema.select_dtypes(include="number").columns
    categorical = schema.select_dtypes(exclude="number").columns.tolist()
    pca_columns = list(MACRO_CORRELATED) if feature_set == "macro_pca" else []
    ordinary_numeric = [column for column in numeric if column not in pca_columns]
    preprocessing = make_preprocessing_pipeline(
        ordinary_numeric, scale_numeric=scale_numeric, categorical_columns=categorical,
        native=native, drop_first=drop_first, add_history_indicator=add_history_indicator,
    )
    if pca_columns:
        macro_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, svd_solver="full")),
        ])
        preprocessing.named_steps["columns"].transformers.append(
            ("macro_pca", macro_pipeline, pca_columns)
        )
    return Pipeline([
        ("feature_set", FunctionTransformer(prepare_experiment_features, kw_args=feature_options)),
        *preprocessing.steps,
    ])
