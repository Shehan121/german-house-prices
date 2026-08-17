"""Diagnostics and interpretation for the fitted hedonic model.

Run with::

    python -m src.diagnostics

Produces the predicted-vs-actual and residual plots, the ranked coefficient
("implicit price") table, and a permutation-importance check that does not
assume the model is linear.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from src.config import PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR, TEST_SIZE
from src.features import split_features_target
from src.plots import (
    fig_feature_importance,
    fig_model_comparison,
    fig_predicted_vs_actual,
    fig_residuals,
)

PRETTY = {
    "living_area_sqm": "Living area (per sd, ~24 sqm)",
    "building_age": "Building age (per sd, ~22 yrs)",
    "amenity_score": "Amenity score (per sd)",
    "location_quality_Top": "Location: Top",
    "location_quality_Good": "Location: Good",
    "location_quality_Average": "Location: Average",
    "bathroom_quality_Premium": "Bathroom: Premium",
    "bathroom_quality_Standard": "Bathroom: Standard",
    "kitchen_quality_Premium": "Kitchen: Premium",
    "kitchen_quality_Standard": "Kitchen: Standard",
    "heating_Central heating": "Central heating: yes",
    "heating_No central heating": "Central heating: no",
    # Raw column names, as used by the permutation-importance chart.
    "location_quality": "Location quality",
    "bathroom_quality": "Bathroom quality",
    "kitchen_quality": "Kitchen quality",
    "heating": "Central heating",
    "construction_period": "Construction period",
    "district": "District",
}


def prettify(name: str) -> str:
    if name in PRETTY:
        return PRETTY[name]
    if name.startswith("construction_period_"):
        return f"Built {name.split('_')[-1]}"
    if name.startswith("district_"):
        return f"District {name.split('_', 1)[1]}"
    return name


def main() -> None:
    import joblib

    from src.config import MODELS_DIR

    df = pd.read_csv(PROCESSED_DIR / "munich_rent.csv")
    X, y = split_features_target(df)

    # Reproduce the exact split used in training so the test set is untouched.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    pipe = joblib.load(MODELS_DIR / "hedonic_best.joblib")
    summary = pd.read_json(REPORTS_DIR / "hedonic_summary.json", typ="series")
    model_name = str(summary["best_model"])

    y_pred = pipe.predict(X_test)

    print("Writing diagnostic figures")
    fig_model_comparison(pd.read_csv(REPORTS_DIR / "metrics_hedonic_test.csv", index_col=0))
    fig_predicted_vs_actual(y_test, y_pred, model_name)
    fig_residuals(y_test, y_pred, model_name)

    feature_names = pipe.named_steps["prep"].get_feature_names_out()

    # ---- Coefficients: the implicit price of each attribute -----------------
    estimator = pipe.named_steps["model"]
    coefs = pd.Series(np.ravel(estimator.coef_), index=feature_names)
    coefs.index = [prettify(i) for i in coefs.index]

    # Districts dominate by count but not by interest; report them separately.
    non_district = coefs[~coefs.index.str.startswith("District ")]

    fig_feature_importance(
        non_district,
        title=f"Implicit price of each attribute - {model_name}",
        fname="13_hedonic_coefficients.png",
        unit="Effect on monthly rent (EUR)",
    )

    coef_table = (
        coefs.rename("coefficient_eur")
        .to_frame()
        .assign(abs_effect=lambda d: d["coefficient_eur"].abs())
        .sort_values("abs_effect", ascending=False)
        .drop(columns="abs_effect")
        .round(2)
    )
    coef_table.to_csv(REPORTS_DIR / "hedonic_coefficients.csv")

    # ---- Permutation importance: model-agnostic, measured on the test set ---
    perm = permutation_importance(
        pipe, X_test, y_test, n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1,
        scoring="neg_root_mean_squared_error",
    )
    importance = pd.Series(perm.importances_mean, index=X_test.columns).sort_values()
    importance.index = [prettify(i) for i in importance.index]

    fig_feature_importance(
        importance,
        title="Permutation importance on the held-out test set",
        fname="14_permutation_importance.png",
        unit="Increase in RMSE when the feature is shuffled (EUR)",
    )
    importance.rename("rmse_increase_eur").round(2).sort_values(ascending=False).to_csv(
        REPORTS_DIR / "hedonic_permutation_importance.csv"
    )

    print("\nTop attribute effects (EUR per month, holding everything else fixed):")
    print(non_district.reindex(non_district.abs().sort_values(ascending=False).index).head(10).round(1).to_string())

    print("\nPermutation importance (RMSE increase in EUR when shuffled):")
    print(importance.sort_values(ascending=False).round(1).to_string())


if __name__ == "__main__":
    main()
