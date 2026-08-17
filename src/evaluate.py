"""Scoring helpers shared by both modelling scripts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_scores(y_true, y_pred) -> dict[str, float]:
    """RMSE, MAE, R^2 and MAPE for a set of predictions."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    # MAPE is only meaningful away from zero; the rent target is strictly positive.
    nonzero = np.abs(y_true) > 1e-9
    mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100)

    return {"RMSE": rmse, "MAE": mae, "R2": r2, "MAPE_pct": mape}


def scores_table(results: dict[str, dict[str, float]], sort_by: str = "RMSE") -> pd.DataFrame:
    """Collect per-model score dictionaries into one comparison table."""
    table = pd.DataFrame(results).T
    ascending = sort_by != "R2"
    return table.sort_values(sort_by, ascending=ascending).round(4)


def baseline_scores(y_train, y_test) -> dict[str, float]:
    """Score the 'always predict the training mean' baseline.

    Every model below has to beat this to have earned its complexity.
    """
    prediction = np.full(len(y_test), np.mean(y_train))
    return regression_scores(y_test, prediction)
