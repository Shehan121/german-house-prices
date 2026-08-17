"""Sanity checks for the data pipeline.

These guard the mistakes that would silently corrupt results rather than raise
an error: a lexicographic slice on quarter strings, a leaky lag, or a target
that has drifted out of a plausible range.

Run with ``pytest -q``. They require ``make data`` to have been run first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import PROCESSED_DIR
from src.features import (
    MACRO_TARGET,
    build_hedonic_preprocessor,
    macro_feature_names,
    make_macro_supervised,
    split_features_target,
)

pytestmark = pytest.mark.skipif(
    not (PROCESSED_DIR / "munich_rent.csv").exists(),
    reason="run `make data` first",
)


@pytest.fixture(scope="module")
def munich() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "munich_rent.csv")


@pytest.fixture(scope="module")
def hpi() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "hpi_germany.csv", parse_dates=["date"])


@pytest.fixture(scope="module")
def real() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "hpi_real_germany.csv", parse_dates=["date"])


# --------------------------------------------------------------------------
# Munich micro data
# --------------------------------------------------------------------------


def test_munich_shape(munich):
    assert len(munich) == 3082, "the 1999 survey has a fixed 3,082 dwellings"
    assert munich.isna().sum().sum() == 0


def test_rent_values_are_plausible(munich):
    assert munich["rent_eur"].between(40, 2000).all()
    assert munich["living_area_sqm"].between(20, 160).all()
    assert munich["year_built"].between(1918, 1999).all()
    assert (munich["building_age"] >= 0).all()


def test_categorical_codings_were_decoded_the_right_way_round(munich):
    """Central heating and premium fittings must command a higher rent.

    The raw file uses bare integer codes, and the published documentation for
    this dataset is inconsistent about their direction. This pins the decoding
    to the empirical relationship.
    """
    by_heating = munich.groupby("heating")["rent_per_sqm"].mean()
    assert by_heating["Central heating"] > by_heating["No central heating"]

    by_kitchen = munich.groupby("kitchen_quality")["rent_per_sqm"].mean()
    assert by_kitchen["Premium"] > by_kitchen["Standard"]

    by_location = munich.groupby("location_quality")["rent_per_sqm"].mean()
    assert by_location["Top"] > by_location["Good"] > by_location["Average"]


def test_amenity_score_is_the_sum_of_its_parts(munich):
    expected = munich["bath"] + munich["kitchen"] + munich["central_heating"]
    assert (munich["amenity_score"] == expected).all()


def test_preprocessor_pools_rare_districts(munich):
    """Frequency pooling must actually reduce the 336 district levels."""
    X, _ = split_features_target(munich)
    prep = build_hedonic_preprocessor(min_district_frequency=15)
    prep.fit(X)

    names = prep.get_feature_names_out()
    district_cols = sum(n.startswith("district") for n in names)
    assert district_cols < X["district"].nunique()
    assert not np.isnan(prep.transform(X)).any()


# --------------------------------------------------------------------------
# Macro series
# --------------------------------------------------------------------------


def test_quarter_labels_must_not_be_sliced_as_text(hpi):
    """Guard the bug this pipeline actually hit.

    ``quarter`` is formatted "2022-Q2". Comparing it as a string sorts the
    hyphen before "Q", so a text slice from "2022Q2" silently starts at
    2023-Q1 instead. Ordering must always go through ``date``.
    """
    ordered_by_date = hpi.sort_values("date")["date"].is_monotonic_increasing
    assert ordered_by_date

    total = hpi.query("purchase == 'TOTAL'").sort_values("date")
    text_slice = total[total["quarter"] >= "2022Q2"]
    date_slice = total[total["date"] >= pd.Timestamp("2022-04-01")]
    assert len(text_slice) != len(date_slice), (
        "if these ever match, the guard has stopped testing anything"
    )


def test_hpi_covers_expected_dwelling_types(hpi):
    assert set(hpi["purchase"]) == {"TOTAL", "DW_NEW", "DW_EXST"}
    # One row per quarter per dwelling type, no duplicates.
    assert not hpi.duplicated(subset=["purchase", "date"]).any()


def test_index_is_rebased_on_2015(hpi):
    total_2015 = hpi.query("purchase == 'TOTAL' and year == 2015")["index_2015"]
    assert total_2015.mean() == pytest.approx(100, abs=0.5)


def test_real_index_is_deflated_correctly(real):
    recomputed = real["nominal_index"] / real["hicp_2015"] * 100
    assert np.allclose(recomputed, real["real_index"])


def test_real_prices_fell_further_than_nominal(real):
    """The project's headline claim, asserted as a test."""
    nominal_peak = real["nominal_index"].max()
    real_peak = real["real_index"].max()
    nominal_drawdown = real["nominal_index"].iloc[-1] / nominal_peak - 1
    real_drawdown = real["real_index"].iloc[-1] / real_peak - 1
    assert real_drawdown < nominal_drawdown


# --------------------------------------------------------------------------
# Supervised reshaping
# --------------------------------------------------------------------------


def test_macro_target_is_the_next_quarter(real):
    """The target must be the *following* quarter's growth, not the current one."""
    macro = make_macro_supervised(real)
    lookup = real.set_index("date")["nominal_yoy_pct"]

    for _, row in macro.head(12).iterrows():
        next_quarter = row["date"] + pd.offsets.QuarterEnd(1)
        assert row[MACRO_TARGET] == pytest.approx(lookup.loc[next_quarter])


def test_macro_features_contain_no_future_information(real):
    """Every feature must be knowable at prediction time.

    ``yoy_lag1`` is the growth rate observed in the current quarter, so it must
    equal the series value at that date - never a later one.
    """
    macro = make_macro_supervised(real)
    lookup = real.set_index("date")["nominal_yoy_pct"]

    for _, row in macro.head(12).iterrows():
        assert row["yoy_lag1"] == pytest.approx(lookup.loc[row["date"]])


def test_macro_table_has_no_missing_values(real):
    macro = make_macro_supervised(real)
    assert macro.isna().sum().sum() == 0
    assert len(macro_feature_names(macro)) > 5
    assert len(macro) > 40
