"""Generate every figure used in the report.

Run with::

    python -m src.plots

Writes PNGs to ``reports/figures``. Each function takes a DataFrame and returns
the saved path, so the notebooks can call them individually.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, PALETTE, PROCESSED_DIR, REPORTS_DIR, apply_plot_style

apply_plot_style()

ACCENT = PALETTE[1]


def _save(fig, name: str):
    path = FIGURES_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  {name}")
    return path


def _shade_correction(ax, start="2022-06-30", end="2024-03-31"):
    """Mark the 2022-24 downturn on a time axis."""
    ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#c8672e", alpha=0.08, zorder=0)


# --------------------------------------------------------------------------
# Macro figures
# --------------------------------------------------------------------------


def fig_hpi_by_dwelling_type(hpi: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4.6))

    for i, (label, grp) in enumerate(hpi.groupby("dwelling_type", sort=False)):
        grp = grp.sort_values("date")
        ax.plot(grp["date"], grp["index_2015"], label=label, lw=2 if label == "All dwellings" else 1.5,
                color=PALETTE[i])

    _shade_correction(ax)
    ax.axhline(100, color="#9aa0a8", lw=0.9, ls="--")
    ax.set_title("German house prices more than doubled, then fell back")
    ax.set_ylabel("Index (2015 = 100)")
    ax.set_xlabel("")
    ax.legend(loc="upper left")
    ax.text(0.99, 0.03, "Source: Eurostat prc_hpi_q", transform=ax.transAxes,
            ha="right", fontsize=8, color="#8a9098")
    return _save(fig, "01_hpi_by_dwelling_type.png")


def fig_yoy_growth(hpi: pd.DataFrame):
    total = hpi.query("purchase == 'TOTAL'").sort_values("date").dropna(subset=["yoy_pct"])

    fig, ax = plt.subplots(figsize=(9, 4.2))
    colours = [PALETTE[0] if v >= 0 else PALETTE[4] for v in total["yoy_pct"]]
    ax.bar(total["date"], total["yoy_pct"], width=75, color=colours)

    ax.axhline(0, color="#5b6068", lw=1)
    ax.set_title("Annual house price growth: the sharpest reversal on record")
    ax.set_ylabel("Change on same quarter a year earlier (%)")

    worst = total.loc[total["yoy_pct"].idxmin()]
    ax.annotate(
        f"{worst['quarter']}: {worst['yoy_pct']:.1f}%",
        xy=(worst["date"], worst["yoy_pct"]),
        xytext=(-10, -22), textcoords="offset points", fontsize=9, color=PALETTE[4],
        ha="right", arrowprops=dict(arrowstyle="-", color=PALETTE[4], lw=0.8),
    )
    ax.text(0.99, 0.04, "Source: Eurostat prc_hpi_q", transform=ax.transAxes,
            ha="right", fontsize=8, color="#8a9098")
    return _save(fig, "02_yoy_growth.png")


def fig_nominal_vs_real(real: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4.6))

    ax.plot(real["date"], real["nominal_index"], label="Nominal", lw=2, color=PALETTE[0])
    ax.plot(real["date"], real["real_index"], label="Real (deflated by HICP)", lw=2, color=PALETTE[1])
    ax.fill_between(real["date"], real["real_index"], real["nominal_index"],
                    color=PALETTE[0], alpha=0.07)

    peak = real.loc[real["real_index"].idxmax()]
    latest = real.iloc[-1]
    drop = (latest["real_index"] / peak["real_index"] - 1) * 100

    ax.scatter([peak["date"]], [peak["real_index"]], color=PALETTE[1], zorder=5, s=28)
    ax.annotate(
        f"Real peak {peak['quarter']}\n{drop:+.1f}% since",
        xy=(peak["date"], peak["real_index"]), xytext=(-95, 14),
        textcoords="offset points", fontsize=9, color=PALETTE[1],
        arrowprops=dict(arrowstyle="-", color=PALETTE[1], lw=0.8),
    )

    ax.axhline(100, color="#9aa0a8", lw=0.9, ls="--")
    ax.set_title("Adjusted for inflation, the correction is far deeper")
    ax.set_ylabel("Index (2015 = 100)")
    ax.legend(loc="upper left")
    ax.text(0.99, 0.04, "Source: Eurostat prc_hpi_q, prc_hicp_midx", transform=ax.transAxes,
            ha="right", fontsize=8, color="#8a9098")
    return _save(fig, "03_nominal_vs_real.png")


def fig_country_comparison(europe: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4.6))

    order = europe.groupby("country")["index_2015"].last().sort_values(ascending=False).index
    for i, country in enumerate(order):
        grp = europe[europe["country"] == country].sort_values("date")
        is_de = country == "Germany"
        ax.plot(grp["date"], grp["index_2015"], lw=2.4 if is_de else 1.2,
                color=PALETTE[0] if is_de else "#b9bfc7",
                zorder=5 if is_de else 2, label=country if is_de else None)
        ax.annotate(country, xy=(grp["date"].iloc[-1], grp["index_2015"].iloc[-1]),
                    xytext=(6, -3), textcoords="offset points", fontsize=8.5,
                    color=PALETTE[0] if is_de else "#8a9098",
                    fontweight="bold" if is_de else "normal")

    ax.set_xlim(right=europe["date"].max() + pd.Timedelta(days=900))
    ax.axhline(100, color="#9aa0a8", lw=0.9, ls="--")
    ax.set_title("Germany had the sharpest post-2022 correction of these markets (-12.9%)")
    ax.set_ylabel("Index (2015 = 100)")
    ax.text(0.99, 0.04, "Source: Eurostat prc_hpi_q", transform=ax.transAxes,
            ha="right", fontsize=8, color="#8a9098")
    return _save(fig, "04_country_comparison.png")


# --------------------------------------------------------------------------
# Munich micro-data figures
# --------------------------------------------------------------------------


def fig_rent_distribution(m: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))

    axes[0].hist(m["rent_eur"], bins=45, color=PALETTE[0], alpha=0.85)
    axes[0].axvline(m["rent_eur"].median(), color=ACCENT, lw=1.6,
                    label=f"median {m['rent_eur'].median():.0f} EUR")
    axes[0].set_title("Monthly net rent")
    axes[0].set_xlabel("EUR per month")
    axes[0].set_ylabel("Dwellings")
    axes[0].legend()

    axes[1].hist(m["rent_per_sqm"], bins=45, color=PALETTE[2], alpha=0.85)
    axes[1].axvline(m["rent_per_sqm"].median(), color=ACCENT, lw=1.6,
                    label=f"median {m['rent_per_sqm'].median():.2f} EUR")
    axes[1].set_title("Net rent per square metre")
    axes[1].set_xlabel("EUR per sqm per month")
    axes[1].legend()

    fig.suptitle("Rents are right-skewed; per-sqm rent is close to symmetric",
                 fontsize=12, fontweight="bold", y=1.03)
    return _save(fig, "05_rent_distribution.png")


def fig_area_vs_rent(m: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    for i, (label, grp) in enumerate(m.groupby("location_quality")):
        ax.scatter(grp["living_area_sqm"], grp["rent_eur"], s=9, alpha=0.45,
                   color=PALETTE[i], label=f"{label} location")

    coef = np.polyfit(m["living_area_sqm"], m["rent_eur"], 1)
    xs = np.linspace(m["living_area_sqm"].min(), m["living_area_sqm"].max(), 100)
    ax.plot(xs, np.polyval(coef, xs), color=ACCENT, lw=2,
            label=f"OLS fit: {coef[0]:.2f} EUR per extra sqm")

    r = m["living_area_sqm"].corr(m["rent_eur"])
    ax.set_title(f"Living area is the dominant driver of rent (r = {r:.2f})")
    ax.set_xlabel("Living area (sqm)")
    ax.set_ylabel("Monthly net rent (EUR)")
    ax.legend(loc="upper left")
    return _save(fig, "06_area_vs_rent.png")


def fig_rent_by_category(m: pd.DataFrame):
    groups = [
        ("location_quality", "Location quality", ["Average", "Good", "Top"]),
        ("heating", "Heating", ["No central heating", "Central heating"]),
        ("bathroom_quality", "Bathroom", ["Standard", "Premium"]),
        (
            "construction_period",
            "Construction period",
            ["pre-1949", "1949-1965", "1966-1977", "1978-1989", "1990-1999"],
        ),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.1))
    for ax, (col, title, order) in zip(axes, groups):
        stats = m.groupby(col)["rent_per_sqm"].agg(["mean", "count"]).reindex(order)

        ax.bar(range(len(stats)), stats["mean"], color=PALETTE[0], alpha=0.9)
        ax.set_xticks(range(len(stats)))
        rotate = col == "construction_period"
        ax.set_xticklabels(
            [str(i).replace(" ", "\n") for i in stats.index],
            rotation=35 if rotate else 0,
            ha="right" if rotate else "center",
            fontsize=8,
        )
        ax.set_title(title, fontsize=10.5)
        ax.set_ylim(0, m["rent_per_sqm"].mean() * 1.55)
        for j, (v, n) in enumerate(zip(stats["mean"], stats["count"])):
            ax.text(j, v + 0.12, f"{v:.2f}", ha="center", fontsize=8.5, color="#1f2429")
        if ax is axes[0]:
            ax.set_ylabel("Mean rent per sqm (EUR)")

    fig.suptitle("Rent per square metre by dwelling characteristic (Munich, 1999)",
                 fontsize=12, fontweight="bold", y=1.04)
    return _save(fig, "07_rent_by_category.png")


def fig_correlation_heatmap(m: pd.DataFrame):
    cols = ["rent_eur", "rent_per_sqm", "living_area_sqm", "building_age",
            "amenity_score", "location", "bath", "kitchen", "central_heating"]
    corr = m[cols].corr()

    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols, fontsize=8.5)
    ax.grid(False)

    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.55 else "#1f2429")

    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson correlation")
    ax.set_title("Correlation between dwelling attributes")
    return _save(fig, "08_correlation_heatmap.png")


# --------------------------------------------------------------------------
# Model diagnostics
# --------------------------------------------------------------------------


def fig_model_comparison(test_table: pd.DataFrame):
    table = test_table.sort_values("RMSE", ascending=False)

    fig, ax = plt.subplots(figsize=(8.5, 4))
    colours = [PALETTE[5] if "Baseline" in i else PALETTE[0] for i in table.index]
    colours[table["RMSE"].argmin()] = PALETTE[2]

    bars = ax.barh(range(len(table)), table["RMSE"], color=colours)
    ax.set_yticks(range(len(table)))
    ax.set_yticklabels(table.index, fontsize=9)
    ax.set_xlabel("Test RMSE (EUR per month) - lower is better")
    ax.set_title("Every model beats the mean-rent baseline; the linear models win")

    for bar, (_, row) in zip(bars, table.iterrows()):
        ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height() / 2,
                f"{row['RMSE']:.1f}  (R2 {row['R2']:.2f})", va="center", fontsize=8.5,
                color="#5b6068")
    ax.set_xlim(0, table["RMSE"].max() * 1.28)
    return _save(fig, "09_model_comparison.png")


def fig_predicted_vs_actual(y_true, y_pred, model_name: str):
    fig, ax = plt.subplots(figsize=(5.6, 5.4))

    ax.scatter(y_true, y_pred, s=12, alpha=0.4, color=PALETTE[0])
    lo = float(min(np.min(y_true), np.min(y_pred)))
    hi = float(max(np.max(y_true), np.max(y_pred)))
    ax.plot([lo, hi], [lo, hi], color=ACCENT, lw=1.6, ls="--", label="perfect prediction")

    ax.set_xlabel("Actual rent (EUR)")
    ax.set_ylabel("Predicted rent (EUR)")
    ax.set_title(f"Predicted vs actual - {model_name}")
    ax.legend(loc="upper left")
    return _save(fig, "10_predicted_vs_actual.png")


def fig_residuals(y_true, y_pred, model_name: str):
    resid = np.asarray(y_true) - np.asarray(y_pred)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].scatter(y_pred, resid, s=12, alpha=0.4, color=PALETTE[0])
    axes[0].axhline(0, color=ACCENT, lw=1.4)
    axes[0].set_xlabel("Predicted rent (EUR)")
    axes[0].set_ylabel("Residual (EUR)")
    axes[0].set_title("Residuals vs fitted")

    axes[1].hist(resid, bins=45, color=PALETTE[0], alpha=0.85)
    axes[1].axvline(0, color=ACCENT, lw=1.4)
    axes[1].set_xlabel("Residual (EUR)")
    axes[1].set_ylabel("Dwellings")
    axes[1].set_title(f"Residual distribution (sd = {resid.std():.0f} EUR)")

    fig.suptitle(f"Residual diagnostics - {model_name}", fontsize=12,
                 fontweight="bold", y=1.03)
    return _save(fig, "11_residuals.png")


def fig_feature_importance(importance: pd.Series, title: str, fname: str, unit: str):
    top = importance.reindex(importance.abs().sort_values().index)[-15:]

    fig, ax = plt.subplots(figsize=(8, 5.4))
    colours = [PALETTE[4] if v < 0 else PALETTE[0] for v in top]
    ax.barh(range(len(top)), top.values, color=colours)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top.index, fontsize=9)
    ax.axvline(0, color="#5b6068", lw=1)
    ax.set_xlabel(unit)
    ax.set_title(title)
    return _save(fig, fname)


def fig_macro_predictions(pred: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4.4))

    ax.plot(pred["date"], pred["actual"], lw=2.4, color=PALETTE[0], label="Actual", marker="o", ms=4)
    for i, col in enumerate([c for c in pred.columns if c not in {"date", "quarter", "actual"}]):
        ax.plot(pred["date"], pred[col], lw=1.5, ls="--", color=PALETTE[i + 1], label=col, alpha=0.9)

    ax.axhline(0, color="#5b6068", lw=1)
    ax.set_ylabel("Next-quarter YoY change (%)")
    ax.set_title("Out-of-sample test window: no model clearly beats persistence")
    ax.legend(loc="lower right", ncol=2)
    return _save(fig, "12_macro_predictions.png")


# --------------------------------------------------------------------------


def main() -> None:
    hpi = pd.read_csv(PROCESSED_DIR / "hpi_germany.csv", parse_dates=["date"])
    europe = pd.read_csv(PROCESSED_DIR / "hpi_europe.csv", parse_dates=["date"])
    real = pd.read_csv(PROCESSED_DIR / "hpi_real_germany.csv", parse_dates=["date"])
    munich = pd.read_csv(PROCESSED_DIR / "munich_rent.csv")

    print("Writing figures to reports/figures")
    fig_hpi_by_dwelling_type(hpi)
    fig_yoy_growth(hpi)
    fig_nominal_vs_real(real)
    fig_country_comparison(europe)
    fig_rent_distribution(munich)
    fig_area_vs_rent(munich)
    fig_rent_by_category(munich)
    fig_correlation_heatmap(munich)

    test_path = REPORTS_DIR / "metrics_hedonic_test.csv"
    if test_path.exists():
        fig_model_comparison(pd.read_csv(test_path, index_col=0))

    macro_path = REPORTS_DIR / "macro_test_predictions.csv"
    if macro_path.exists():
        fig_macro_predictions(pd.read_csv(macro_path, parse_dates=["date"]))


if __name__ == "__main__":
    main()
