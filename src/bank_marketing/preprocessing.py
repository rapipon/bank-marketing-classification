"""Shared pre-call feature preparation for the Bank Marketing notebooks."""

from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

HISTORY_INDICATOR = "had_previous_contact"
# Frozen on development folds before evaluating the held-out period.
FINAL_ALPHA = 0.01
FINAL_THRESHOLD = 0.08503766497324444
DEFERRED_FEATURES = (
    "campaign", "emp.var.rate", "cons.price.idx", "cons.conf.idx",
    "euribor3m", "nr.employed",
)
EXCLUDED_FEATURES = ("duration", *DEFERRED_FEATURES)


def prepare_campaign_history(features, add_history_indicator=False):
    prepared = features.copy()
    pdays = prepared["pdays"]
    no_previous_contact = pdays.eq(999)
    prepared["pdays"] = pdays.mask(no_previous_contact)
    if add_history_indicator:
        prepared[HISTORY_INDICATOR] = (
            pdays.notna() & ~no_previous_contact
        ).astype("int8")
    return prepared


def make_numerical_pipeline(scale_numeric):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler() if scale_numeric else "passthrough"),
    ])


def make_column_transformer(numerical_columns, scale_numeric, add_history_indicator):
    categorical_columns = make_column_selector(dtype_include=["object", "string", "category"])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    transformers = [
        ("numeric", make_numerical_pipeline(scale_numeric), numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ]
    if add_history_indicator:
        transformers.append(("history", "passthrough", [HISTORY_INDICATOR]))
    return ColumnTransformer(transformers)


def make_preprocessing_pipeline(numerical_columns, *, add_history_indicator=False, scale_numeric=True):
    return Pipeline([
        ("campaign_history", FunctionTransformer(
            prepare_campaign_history,
            kw_args={"add_history_indicator": add_history_indicator},
        )),
        ("columns", make_column_transformer(numerical_columns, scale_numeric, add_history_indicator)),
    ])
