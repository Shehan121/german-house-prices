"""Turn the raw downloads into tidy, analysis-ready tables.

Run with::

    python -m src.preprocess

Produces four files in ``data/processed``:

``hpi_germany.csv``      German house price index, one row per quarter x dwelling type
``hpi_europe.csv``       House price index for Germany and five peer economies
``hpi_real_germany.csv``  Nominal and inflation-adjusted German index, plus growth rates
``munich_rent.csv``      3,082 Munich dwellings with decoded, model-ready features
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import MUNICH_SURVEY_YEAR, PROCESSED_DIR, RAW_DIR, SOURCES

# --------------------------------------------------------------------------
# JSON-stat
# --------------------------------------------------------------------------


def read_jsonstat(path) -> pd.DataFrame:
    """Flatten a Eurostat JSON-stat 2.0 response into a long DataFrame.

    Eurostat returns a dense n-dimensional cube stored as a sparse ``value``
    mapping from flat offset to number. We invert the offsets back into one
    row per (dimension combination, value).
    """
    doc = json.loads(path.read_text())

    dim_ids = doc["id"]
    shape = doc["size"]

    # For each dimension, an ordered list of (code, human readable label).
    levels = []
    for dim in dim_ids:
        category = doc["dimension"][dim]["category"]
        codes = sorted(category["index"], key=category["index"].get)
        labels = category.get("label", {})
        levels.append([(code, labels.get(code, code)) for code in codes])

    offsets = np.array([int(k) for k in doc["value"]], dtype=np.int64)
    values = np.array([doc["value"][k] for k in doc["value"]], dtype=float)
    coords = np.unravel_index(offsets, shape)

    frame = {}
    for axis, dim in enumerate(dim_ids):
        frame[dim] = [levels[axis][i][0] for i in coords[axis]]
        frame[f"{dim}_label"] = [levels[axis][i][1] for i in coords[axis]]
    frame["value"] = values

    return pd.DataFrame(frame)


def quarter_to_timestamp(series: pd.Series) -> pd.Series:
    """Convert Eurostat quarter labels ('2024-Q3') to period-end timestamps."""
    return pd.PeriodIndex(series.str.replace("-", ""), freq="Q").to_timestamp(how="end").normalize()


# --------------------------------------------------------------------------
# Macro series: the German house price index
# --------------------------------------------------------------------------


def build_hpi_germany() -> pd.DataFrame:
    raw = read_jsonstat(RAW_DIR / SOURCES["hpi_germany"]["filename"])

    df = raw.rename(columns={"time": "quarter", "purchase_label": "dwelling_type"})
    df["date"] = quarter_to_timestamp(df["quarter"])
    df["year"] = df["date"].dt.year
    df["quarter_no"] = df["date"].dt.quarter

    # Two units live in the same download: the index level and the annual rate.
    measure = {"I15_Q": "index_2015", "RCH_A": "yoy_pct"}
    df["measure"] = df["unit"].map(measure)

    wide = (
        df.pivot_table(
            index=["quarter", "date", "year", "quarter_no", "purchase", "dwelling_type"],
            columns="measure",
            values="value",
        )
        .reset_index()
        .rename_axis(columns=None)
    )

    # Shorten Eurostat's verbose labels for use in plots and tables.
    short = {
        "TOTAL": "All dwellings",
        "DW_NEW": "New dwellings",
        "DW_EXST": "Existing dwellings",
    }
    wide["dwelling_type"] = wide["purchase"].map(short)

    return wide.sort_values(["purchase", "date"]).reset_index(drop=True)


def build_hpi_europe() -> pd.DataFrame:
    raw = read_jsonstat(RAW_DIR / SOURCES["hpi_europe"]["filename"])

    df = raw.rename(columns={"time": "quarter", "geo_label": "country"})
    df["date"] = quarter_to_timestamp(df["quarter"])
    df = df[["geo", "country", "quarter", "date", "value"]].rename(
        columns={"value": "index_2015"}
    )

    # "European Union - 27 countries (from 2020)" is unwieldy on a chart legend.
    df["country"] = df["country"].replace({"European Union - 27 countries (from 2020)": "EU-27"})

    return df.sort_values(["geo", "date"]).reset_index(drop=True)


def build_real_hpi(hpi_germany: pd.DataFrame) -> pd.DataFrame:
    """Deflate the nominal index by consumer prices to get real house prices.

    Nominal house prices only tell you what buyers paid in euros of the day.
    Dividing by the HICP shows what happened to purchasing power, which is the
    difference between the 2022-24 correction looking mild or looking severe.
    """
    hicp_raw = read_jsonstat(RAW_DIR / SOURCES["hicp_germany"]["filename"])
    hicp_raw["date"] = pd.PeriodIndex(hicp_raw["time"], freq="M").to_timestamp()

    # Monthly consumer prices -> quarterly averages, to match the house price index.
    hicp = (
        hicp_raw.set_index("date")["value"]
        .resample("QE")
        .mean()
        .rename("hicp_2015")
        .reset_index()
    )
    hicp["date"] = hicp["date"].dt.normalize()

    total = hpi_germany.query("purchase == 'TOTAL'")[["date", "quarter", "index_2015", "yoy_pct"]]
    merged = total.merge(hicp, on="date", how="inner").sort_values("date")

    merged = merged.rename(columns={"index_2015": "nominal_index", "yoy_pct": "nominal_yoy_pct"})
    merged["real_index"] = merged["nominal_index"] / merged["hicp_2015"] * 100
    merged["real_yoy_pct"] = merged["real_index"].pct_change(4) * 100

    # Quarter-on-quarter momentum, useful as a model feature later on.
    merged["nominal_qoq_pct"] = merged["nominal_index"].pct_change() * 100
    merged["inflation_yoy_pct"] = merged["hicp_2015"].pct_change(4) * 100

    return merged.reset_index(drop=True)


# --------------------------------------------------------------------------
# Micro data: the 1999 Munich rent index
# --------------------------------------------------------------------------

LOCATION_LABELS = {1: "Average", 2: "Good", 3: "Top"}
QUALITY_LABELS = {0: "Standard", 1: "Premium"}
HEATING_LABELS = {0: "No central heating", 1: "Central heating"}


def build_munich_rent() -> pd.DataFrame:
    """Load and decode the Munich rent index survey.

    The raw file is space separated with integer codes for the categorical
    variables. We decode those codes into readable labels and add the derived
    features used by the hedonic model.
    """
    path = RAW_DIR / SOURCES["munich_rent"]["filename"]
    df = pd.read_csv(path, sep=r"\s+")

    df = df.rename(
        columns={
            "rent": "rent_eur",
            "rentsqm": "rent_per_sqm",
            "area": "living_area_sqm",
            "yearc": "year_built",
            "cheating": "central_heating",
        }
    )

    df["location_quality"] = df["location"].map(LOCATION_LABELS)
    df["bathroom_quality"] = df["bath"].map(QUALITY_LABELS)
    df["kitchen_quality"] = df["kitchen"].map(QUALITY_LABELS)
    df["heating"] = df["central_heating"].map(HEATING_LABELS)

    # Derived features.
    df["building_age"] = MUNICH_SURVEY_YEAR - df["year_built"]
    df["construction_period"] = pd.cut(
        df["year_built"],
        bins=[1917, 1948, 1965, 1977, 1989, 2000],
        labels=["pre-1949", "1949-1965", "1966-1977", "1978-1989", "1990-1999"],
    ).astype(str)
    df["district"] = df["district"].astype(str)

    # A count of the three "premium" amenities, a compact quality proxy.
    df["amenity_score"] = df["bath"] + df["kitchen"] + df["central_heating"]

    ordered = [
        "rent_eur",
        "rent_per_sqm",
        "living_area_sqm",
        "year_built",
        "building_age",
        "construction_period",
        "location_quality",
        "bathroom_quality",
        "kitchen_quality",
        "heating",
        "amenity_score",
        "district",
        "location",
        "bath",
        "kitchen",
        "central_heating",
    ]
    return df[ordered]


# --------------------------------------------------------------------------


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    hpi_de = build_hpi_germany()
    hpi_eu = build_hpi_europe()
    real = build_real_hpi(hpi_de)
    munich = build_munich_rent()

    outputs = {
        "hpi_germany.csv": hpi_de,
        "hpi_europe.csv": hpi_eu,
        "hpi_real_germany.csv": real,
        "munich_rent.csv": munich,
    }

    for name, frame in outputs.items():
        path = PROCESSED_DIR / name
        frame.to_csv(path, index=False)
        print(f"  {name:<24} {frame.shape[0]:>6,} rows x {frame.shape[1]:>2} cols -> {path}")

    span = f"{hpi_de['quarter'].min()} to {hpi_de['quarter'].max()}"
    print(f"\nGerman house price index covers {span}")
    print(f"Munich survey: {len(munich):,} dwellings, {munich['district'].nunique()} districts")


if __name__ == "__main__":
    main()
