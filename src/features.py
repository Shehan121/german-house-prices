"""Feature engineering and preprocessing pipelines.

Two very different modelling problems live in this project, so there are two
feature builders:

``build_hedonic_preprocessor``  cross-sectional dwelling attributes -> rent
``make_macro_supervised``       a quarterly index -> a lagged, supervised table
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------
# Munich hedonic model
# --------------------------------------------------------------------------

NUMERIC_FEATURES = ["living_area_sqm", "building_age", "amenity_score"]

CATEGORICAL_FEATURES = [
    "location_quality",
    "bathroom_quality",
    "kitchen_quality",
    "heating",
    "construction_period",
    "district",
]

TARGET = "rent_eur"


def build_hedonic_preprocessor(min_district_frequency: int = 15) -> ColumnTransformer:
    """Scale the numeric columns and one-hot encode the categorical ones.

    ``district`` has 336 levels across only 3,082 dwellings, so most districts
    are seen a handful of times. ``min_frequency`` pools everything below the
    threshold into a single "infrequent" category, which keeps the design
    matrix small and stops the linear models fitting noise on singleton
    districts.
    """
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )

    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "encode",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_district_frequency,
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Select the modelling columns, keeping X and y aligned."""
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = df[TARGET].copy()
    return X, y


# --------------------------------------------------------------------------
# Macro model
# --------------------------------------------------------------------------

MACRO_TARGET = "target_yoy_next"


def make_macro_supervised(hpi_real: pd.DataFrame, n_lags: int = 4) -> pd.DataFrame:
    """Reshape the quarterly index into a supervised one-step-ahead problem.

    The target is the year-on-year change in the *next* quarter. Every feature
    is known at the point the prediction is made, so nothing from the future
    leaks into the design matrix.
    """
    df = hpi_real.sort_values("date").reset_index(drop=True).copy()

    for lag in range(1, n_lags + 1):
        df[f"yoy_lag{lag}"] = df["nominal_yoy_pct"].shift(lag - 1)
        df[f"qoq_lag{lag}"] = df["nominal_qoq_pct"].shift(lag - 1)

    df["inflation_lag1"] = df["inflation_yoy_pct"]
    df["real_yoy_lag1"] = df["real_yoy_pct"]

    # Momentum: how much the annual growth rate has itself changed.
    df["yoy_momentum"] = df["nominal_yoy_pct"] - df["nominal_yoy_pct"].shift(1)

    # Level relative to a slow trend - a crude affordability/valuation signal.
    df["gap_to_trend"] = (
        df["real_index"] / df["real_index"].rolling(20, min_periods=8).mean() - 1
    ) * 100

    df[MACRO_TARGET] = df["nominal_yoy_pct"].shift(-1)

    feature_cols = [c for c in df.columns if c.endswith(("lag1", "lag2", "lag3", "lag4"))]
    feature_cols += ["yoy_momentum", "gap_to_trend"]

    keep = ["date", "quarter"] + feature_cols + [MACRO_TARGET]
    out = df[keep].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return out


def macro_feature_names(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in {"date", "quarter", MACRO_TARGET}]
