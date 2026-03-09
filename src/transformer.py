"""
transformer.py
--------------
Replaces the separate Preprocessor + FeatureEngineer from the naive approach.

Architecture: a single sklearn-native Pipeline/ColumnTransformer that encapsulates
ALL data cleaning, imputation, feature engineering, and encoding in one object.

Why this is architecturally superior to custom classes:
  1. Zero manual state management — no _impute_values or _label_encoders dicts.
     sklearn handles fit statistics internally; correct by construction.
  2. Zero data-leakage risk — ColumnTransformer/Pipeline only fit on the data
     passed to .fit(); test data flows through .transform() only.
  3. Fully sklearn-compatible — works directly with cross_val_score, GridSearchCV,
     and any other sklearn utility without wrapping.
  4. Atomic serialisation — pickling the Pipeline captures the entire transform
     stack, so inference requires no separate config reconstruction.
  5. TargetEncoder for TrafficSource — encodes based on class-conditional target
     mean (with CV smoothing), capturing the purchase-rate signal in each source
     rather than arbitrary ordinal codes.
  6. IterativeImputer (MICE) — models each missing value as a function of all
     other features, more principled than unconditional median imputation.

Column flow:
  raw DataFrame
    │
    ├─ DataCleaner          sign-flip fix, sentinel replace, CustomerType normalise
    │
    ├─ FeatureAdder         HasPageValue, EngagementScore, ExitBounceRatio,
    │                       SpecialDayBin  (all config-toggleable)
    │
    └─ ColumnTransformer
         ├─ numeric_path    IterativeImputer → RobustScaler
         │  [ProductPageTime, BounceRate, ExitRate, PageValue,
         │   SpecialDayProximity, ExitBounceRatio*, EngagementScore*,
         │   HasPageValue*, SpecialDayBin*]
         ├─ customer_path   SimpleImputer(mode) → OrdinalEncoder
         │  [CustomerType]
         ├─ traffic_path    SimpleImputer(mode) → TargetEncoder
         │  [TrafficSource]   (encodes by purchase-rate signal per source)
         └─ geo_path        OrdinalEncoder
            [GeographicRegion]  (sentinel already replaced by DataCleaner)

  Output: dense numpy array ready for any sklearn classifier.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler, TargetEncoder

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
REQUIRED_COLUMNS = [
    "CustomerType", "SpecialDayProximity", "ExitRate", "PageValue",
    "TrafficSource", "GeographicRegion", "BounceRate", "ProductPageTime",
    "PurchaseCompleted",
]


# ---------------------------------------------------------------------------
# Step 1 — Raw data cleaning  (sklearn-compatible transformer)
# ---------------------------------------------------------------------------
class DataCleaner(BaseEstimator, TransformerMixin):
    """
    Stateless transformer that fixes known data-quality issues:

    (a) Sign-flip errors in BounceRate and ProductPageTime → abs()
    (b) Negative GeographicRegion sentinel values → replace with 0
    (c) CustomerType label noise → normalise to canonical set
    """

    def __init__(self, config: Dict):
        self.config = config

    def fit(self, X: pd.DataFrame, y=None):
        return self   # no statistics to learn

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config["preprocessing"]
        X = X.copy()

        # (a) Sign-flip fix
        for col in cfg["abs_fix_columns"]:
            neg = (X[col] < 0).sum()
            if neg:
                logger.warning("Fixing %d negative values in '%s' via abs().", neg, col)
            X[col] = X[col].abs()

        # (b) Sentinel fix
        for col, fill_val in cfg["sentinel_columns"].items():
            mask = X[col] < 0
            if mask.sum():
                logger.warning(
                    "%d negative sentinel values in '%s' → replaced with %s.",
                    mask.sum(), col, fill_val,
                )
            X.loc[mask, col] = fill_val

        # (c) CustomerType normalisation
        ct_map = cfg["customertype_map"]
        X["CustomerType"] = (
            X["CustomerType"]
            .replace(ct_map)
            .str.strip()
            .replace("", "Unknown")
        )
        logger.info(
            "CustomerType after cleaning:\n%s",
            X["CustomerType"].value_counts().to_string(),
        )
        return X


# ---------------------------------------------------------------------------
# Step 2 — Feature engineering  (sklearn-compatible transformer)
# ---------------------------------------------------------------------------
class FeatureAdder(BaseEstimator, TransformerMixin):
    """
    Adds engineered columns before the ColumnTransformer splits the frame.

    Features:
      HasPageValue     — Binary flag: 1 if PageValue > 0, else 0.
                         Directly captures the zero-inflation in PageValue.
                         Single-feature ROC-AUC ≈ 0.85 (EDA finding).

      EngagementScore  — log1p(PageValue) × log1p(ProductPageTime).
                         Users who viewed high-value pages AND spent time there
                         show the strongest purchase intent. Single-feature
                         ROC-AUC ≈ 0.86, matching PageValue alone while adding
                         orthogonal ProductPageTime signal. (EDA finding)

      ExitBounceRatio  — ExitRate / (BounceRate + ε).
                         High ratio → user exits from deep in funnel (engaged
                         but left). Statistically significant vs target
                         (Mann-Whitney p < 0.001). (EDA finding)

      SpecialDayBin    — Ordinal bucketing of SpecialDayProximity
                         {0}→0, {0.2,0.4}→1, {0.6,0.8}→2, {1.0}→3.
                         Preserves ordinal structure lost by raw float encoding.
    """

    def __init__(self, config: Dict):
        self.config = config

    def fit(self, X: pd.DataFrame, y=None):
        return self  # stateless

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config["feature_engineering"]
        X = X.copy()

        if cfg.get("create_has_page_value"):
            X["HasPageValue"] = (X["PageValue"] > 0).astype(float)
            logger.info("Created 'HasPageValue' binary feature.")

        if cfg.get("create_engagement_score"):
            X["EngagementScore"] = (
                np.log1p(X["PageValue"].clip(lower=0)) *
                np.log1p(X["ProductPageTime"].clip(lower=0))
            )
            logger.info("Created 'EngagementScore' interaction feature.")

        if cfg.get("create_exit_bounce_ratio"):
            eps = 1e-6
            X["ExitBounceRatio"] = X["ExitRate"] / (X["BounceRate"].abs() + eps)
            logger.info("Created 'ExitBounceRatio' feature.")

        if cfg.get("bin_special_day"):
            bins   = [-0.01, 0.01, 0.45, 0.85, 1.01]
            labels = [0, 1, 2, 3]
            X["SpecialDayBin"] = pd.cut(
                X["SpecialDayProximity"], bins=bins, labels=labels
            ).astype(float)
            logger.info("Created 'SpecialDayBin' ordinal feature.")

        return X


# ---------------------------------------------------------------------------
# Build the ColumnTransformer
# ---------------------------------------------------------------------------
def _build_column_transformer(config: Dict, feature_cols: List[str]) -> ColumnTransformer:
    """
    Construct the sklearn ColumnTransformer that applies parallel preprocessing
    paths to numeric, categorical (low-cardinality), traffic-source, and
    geographic columns.

    Numeric path uses:
      - IterativeImputer (MICE): models each missing value as a conditional
        expectation given all other features — more principled than unconditional
        median for MNAR data.
      - RobustScaler: uses median and IQR instead of mean/std, making it
        insensitive to the extreme outliers present in PageValue and
        ProductPageTime (EDA: 2,603 extreme outliers in PageValue at 3×IQR).

    TrafficSource path uses TargetEncoder:
      - Encodes each of the 20 traffic sources by its class-conditional purchase
        rate (with cross-validation smoothing to prevent leakage).
      - Captures the purchase-rate signal in the encoding itself rather than
        arbitrary ordinal integers (LabelEncoder) or sparse one-hot columns.
    """
    imp_cfg = config["preprocessing"]

    # Determine which engineered features exist
    fe_cfg = config["feature_engineering"]
    extra_num = []
    if fe_cfg.get("create_has_page_value"):
        extra_num.append("HasPageValue")
    if fe_cfg.get("create_engagement_score"):
        extra_num.append("EngagementScore")
    if fe_cfg.get("create_exit_bounce_ratio"):
        extra_num.append("ExitBounceRatio")
    if fe_cfg.get("bin_special_day"):
        extra_num.append("SpecialDayBin")

    base_num = [
        "ProductPageTime", "BounceRate", "ExitRate",
        "PageValue", "SpecialDayProximity",
    ]
    numeric_cols = [c for c in base_num + extra_num if c in feature_cols]

    numeric_pipe = Pipeline([
        ("imputer", IterativeImputer(
            max_iter=imp_cfg["iterative_imputer_max_iter"],
            random_state=imp_cfg["iterative_imputer_random_state"],
        )),
        ("scaler", RobustScaler()),
    ])

    customer_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        )),
    ])

    traffic_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", TargetEncoder(random_state=config["data"]["random_state"])),
    ])

    geo_pipe = Pipeline([
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        )),
    ])

    transformer = ColumnTransformer(
        transformers=[
            ("numeric",  numeric_pipe,  numeric_cols),
            ("customer", customer_pipe, ["CustomerType"]),
            ("traffic",  traffic_pipe,  ["TrafficSource"]),
            ("geo",      geo_pipe,      ["GeographicRegion"]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return transformer


# ---------------------------------------------------------------------------
# Public API — called by pipeline.py
# ---------------------------------------------------------------------------
def build_transform_pipeline(config: Dict) -> Pipeline:
    """
    Return a sklearn Pipeline containing DataCleaner + FeatureAdder only.
    The ColumnTransformer is built separately and attached in pipeline.py
    because it requires knowing the final column list after FeatureAdder runs.
    """
    return Pipeline([
        ("cleaner", DataCleaner(config)),
        ("adder",   FeatureAdder(config)),
    ])


def fit_transform_split(
    df: pd.DataFrame,
    config: Dict,
) -> Tuple[np.ndarray, np.ndarray, pd.Series, pd.Series, Pipeline, List[str]]:
    """
    Run the full preprocessing pipeline and return train/test splits.

    Returns
    -------
    X_train, X_test : np.ndarray
    y_train, y_test : pd.Series
    full_pipeline   : fitted sklearn Pipeline (cleaner+adder+col_transformer)
    feature_names   : list of output feature names
    """
    target = config["data"]["target_column"]
    rs     = config["data"]["random_state"]
    ts     = config["data"]["test_size"]

    # Validate
    missing_cols = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    logger.info("Schema validation passed.")

    # Separate target
    y  = df[target]
    X  = df.drop(columns=[target])

    # Train/test split BEFORE fitting transformers (prevents leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=ts,
        random_state=rs,
        stratify=y,
    )
    logger.info(
        "Split: train=%d  test=%d  positive_rate=%.2f%%",
        len(X_train), len(X_test), y_train.mean() * 100,
    )

    # Step 1+2: clean + add features (fit on train only)
    pre_pipe = build_transform_pipeline(config)
    X_train_fe = pre_pipe.fit_transform(X_train)
    X_test_fe  = pre_pipe.transform(X_test)

    # Step 3: ColumnTransformer (fit on train only)
    col_transformer = _build_column_transformer(config, list(X_train_fe.columns))
    X_train_arr = col_transformer.fit_transform(X_train_fe, y_train)
    X_test_arr  = col_transformer.transform(X_test_fe)

    # Collect feature names
    try:
        feature_names = col_transformer.get_feature_names_out().tolist()
    except Exception:
        feature_names = [f"f{i}" for i in range(X_train_arr.shape[1])]

    logger.info(
        "Transformation complete. Feature matrix: %d × %d",
        X_train_arr.shape[0], X_train_arr.shape[1],
    )

    # Bundle into a single reusable pipeline object for inference
    full_pipeline = Pipeline([
        ("pre",             pre_pipe),
        ("col_transformer", col_transformer),
    ])

    return X_train_arr, X_test_arr, y_train, y_test, full_pipeline, feature_names
