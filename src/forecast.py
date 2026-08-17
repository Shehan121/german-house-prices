"""One-step-ahead regression on the German house price index.

Run with::

    python -m src.forecast

Predicts next quarter's year-on-year change in the German house price index
from lagged price momentum, inflation and a valuation gap. Validation uses an
expanding-window ``TimeSeriesSplit``: a random split would let the model train
on quarters that come after the ones it is scored on, which on a series this
persistent inflates the score badly.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR
from src.evaluate import regression_scores, scores_table
from src.features import MACRO_TARGET, macro_feature_names, make_macro_supervised

N_SPLITS = 5
TEST_QUARTERS = 16  # the final four years are held out entirely


def build_models() -> dict[str, object]:
    return {
        "Ridge": Pipeline(
            [("scale", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=RANDOM_STATE))]
        ),
        "Ridge (strong)": Pipeline(
            [("scale", StandardScaler()), ("model", Ridge(alpha=10.0, random_state=RANDOM_STATE))]
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=500, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def persistence_baseline(df: pd.DataFrame) -> np.ndarray:
    """Predict that next quarter's annual growth equals this quarter's.

    House price growth is highly autocorrelated, so this naive rule is a
    genuinely strong benchmark and the honest thing to compare against.
    """
    return df["yoy_lag1"].to_numpy()


def main() -> None:
    real = pd.read_csv(PROCESSED_DIR / "hpi_real_germany.csv", parse_dates=["date"])
    data = make_macro_supervised(real)

    features = macro_feature_names(data)
    X = data[features]
    y = data[MACRO_TARGET]

    split = len(data) - TEST_QUARTERS
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    test_meta = data.iloc[split:][["date", "quarter"]].reset_index(drop=True)

    print(
        f"Train {data['quarter'].iloc[0]} to {data['quarter'].iloc[split - 1]} ({len(X_train)} quarters)"
    )
    print(
        f"Test  {data['quarter'].iloc[split]} to {data['quarter'].iloc[-1]} ({len(X_test)} quarters)\n"
    )

    tscv = TimeSeriesSplit(n_splits=N_SPLITS)

    cv_results: dict[str, dict[str, float]] = {}
    test_results: dict[str, dict[str, float]] = {}
    predictions = {"date": test_meta["date"], "quarter": test_meta["quarter"], "actual": y_test.to_numpy()}

    naive = persistence_baseline(data.iloc[split:])
    test_results["Persistence baseline"] = regression_scores(y_test, naive)
    predictions["Persistence baseline"] = naive

    for name, estimator in build_models().items():
        fold_scores = []
        for tr_idx, va_idx in tscv.split(X_train):
            estimator.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            fold_scores.append(
                regression_scores(y_train.iloc[va_idx], estimator.predict(X_train.iloc[va_idx]))
            )
        cv_results[name] = {k: float(np.mean([f[k] for f in fold_scores])) for k in fold_scores[0]}

        estimator.fit(X_train, y_train)
        pred = estimator.predict(X_test)
        test_results[name] = regression_scores(y_test, pred)
        predictions[name] = pred

        print(
            f"  {name:<16} CV RMSE {cv_results[name]['RMSE']:5.2f} pp"
            f" | test RMSE {test_results[name]['RMSE']:5.2f} pp"
            f" | test R2 {test_results[name]['R2']:6.3f}"
        )

    # The target is a growth rate that crosses zero, so a percentage error is
    # not interpretable here - drop it rather than print a misleading number.
    cv_table = scores_table(cv_results).drop(columns="MAPE_pct")
    test_table = scores_table(test_results).drop(columns="MAPE_pct")
    cv_table.to_csv(REPORTS_DIR / "metrics_macro_cv.csv")
    test_table.to_csv(REPORTS_DIR / "metrics_macro_test.csv")

    pred_df = pd.DataFrame(predictions)
    pred_df.to_csv(REPORTS_DIR / "macro_test_predictions.csv", index=False)

    best_name = test_table.index[0]
    best = build_models().get(best_name)
    if best is not None:
        best.fit(X, y)
        import joblib

        joblib.dump(best, MODELS_DIR / "macro_best.joblib")

    summary = {
        "best_model": best_name,
        "test_scores": test_results[best_name],
        "persistence_baseline": test_results["Persistence baseline"],
        "n_train_quarters": int(len(X_train)),
        "n_test_quarters": int(len(X_test)),
        "test_period": f"{test_meta['quarter'].iloc[0]} to {test_meta['quarter'].iloc[-1]}",
        "features": features,
    }
    (REPORTS_DIR / "macro_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\nBest model: {best_name}")
    print(test_table.to_string())


if __name__ == "__main__":
    main()
