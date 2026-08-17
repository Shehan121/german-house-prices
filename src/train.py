"""Train and compare hedonic regression models on the Munich micro data.

Run with::

    python -m src.train

Fits six models on the same preprocessing pipeline, scores them with 5-fold
cross-validation on the training split and once on a held-out test split, then
saves the best pipeline to ``models/`` and the comparison table to ``reports/``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from src.config import CV_FOLDS, MODELS_DIR, PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR, TEST_SIZE
from src.evaluate import baseline_scores, regression_scores, scores_table
from src.features import build_hedonic_preprocessor, split_features_target


def build_models() -> dict[str, object]:
    """The candidate regressors, from a plain linear fit to gradient boosting."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge (alpha=1)": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Ridge (alpha=10)": Ridge(alpha=10.0, random_state=RANDOM_STATE),
        # Rents are right-skewed, so modelling log(rent) and transforming back
        # usually buys a little accuracy over a raw linear fit.
        "Ridge (log target)": TransformedTargetRegressor(
            regressor=Ridge(alpha=1.0, random_state=RANDOM_STATE),
            func=np.log,
            inverse_func=np.exp,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            max_features=0.4,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.06,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=RANDOM_STATE,
        ),
    }


def main() -> None:
    df = pd.read_csv(PROCESSED_DIR / "munich_rent.csv")
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Train {len(X_train):,} dwellings | Test {len(X_test):,} dwellings\n")

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    cv_results: dict[str, dict[str, float]] = {}
    test_results: dict[str, dict[str, float]] = {}
    fitted: dict[str, Pipeline] = {}

    base = baseline_scores(y_train, y_test)
    test_results["Baseline (mean rent)"] = base
    cv_results["Baseline (mean rent)"] = baseline_scores(y_train, y_train)

    for name, estimator in build_models().items():
        pipe = Pipeline(
            [
                ("prep", build_hedonic_preprocessor()),
                ("model", estimator),
            ]
        )

        # Out-of-fold predictions give an honest in-sample estimate.
        oof = cross_val_predict(pipe, X_train, y_train, cv=cv, n_jobs=-1)
        cv_results[name] = regression_scores(y_train, oof)

        pipe.fit(X_train, y_train)
        test_results[name] = regression_scores(y_test, pipe.predict(X_test))
        fitted[name] = pipe

        print(
            f"  {name:<20} CV RMSE {cv_results[name]['RMSE']:7.2f} EUR"
            f" | test RMSE {test_results[name]['RMSE']:7.2f} EUR"
            f" | test R2 {test_results[name]['R2']:.3f}"
        )

    cv_table = scores_table(cv_results)
    test_table = scores_table(test_results)

    cv_table.to_csv(REPORTS_DIR / "metrics_hedonic_cv.csv")
    test_table.to_csv(REPORTS_DIR / "metrics_hedonic_test.csv")

    best_name = test_table.index[0]
    best_pipe = fitted[best_name]

    import joblib

    joblib.dump(best_pipe, MODELS_DIR / "hedonic_best.joblib")

    summary = {
        "best_model": best_name,
        "test_scores": test_results[best_name],
        "baseline_test_scores": base,
        "rmse_improvement_vs_baseline_pct": round(
            (1 - test_results[best_name]["RMSE"] / base["RMSE"]) * 100, 2
        ),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    (REPORTS_DIR / "hedonic_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\nBest model: {best_name}")
    print(test_table.to_string())
    print(f"\nSaved -> {MODELS_DIR / 'hedonic_best.joblib'}")


if __name__ == "__main__":
    main()
