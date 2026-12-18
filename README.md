# German House Prices — Data Science & AI Module Project

An end-to-end regression study of the German housing market, built on **real,
officially published data** rather than a tidied-up teaching dataset. Two
regression problems are tackled deliberately, because they demand different
methodology:

| | Problem | Target | Validation |
|---|---|---|---|
| **A** | **Hedonic model** — what makes one dwelling cost more than another? | monthly net rent (EUR) | random split + 5-fold CV |
| **B** | **Index forecast** — where do German house prices go next quarter? | next-quarter YoY change (%) | expanding-window `TimeSeriesSplit` |

[![tests](https://github.com/Shehan121/german-house-prices/actions/workflows/tests.yml/badge.svg)](https://github.com/Shehan121/german-house-prices/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.2-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-F7931E?logo=scikitlearn&logoColor=white)

All four datasets are downloaded from their original public endpoints by a
script, checksummed, and cited in **[DATA_SOURCES.md](DATA_SOURCES.md)**.


![Demo](./assets/demo.gif)

## Quick start

```bash
git clone https://github.com/Shehan121/german-house-prices.git
cd german-house-prices
pip install -r requirements.txt
make all
```

---

## Headline findings

### 1. German house prices roughly doubled, then had their sharpest reversal on record

Eurostat's index rose from **84.2** in 2005-Q1 to a peak of **167.4** in
2022-Q2 (+99%), then fell **−12.9%** to 145.8 by 2024-Q1 as interest rates
rose.

![German house price index](reports/figures/01_hpi_by_dwelling_type.png)

### 2. Adjusted for inflation, the correction is far deeper than it looks

This is the finding the nominal series hides. With German inflation peaking at
**10.8%** in 2022-Q4, deflating by the HICP shows real house prices **21.3%
below** their 2021-Q4 peak — buyers at the top are still substantially
underwater, even though the nominal index has recovered to −8.4%.

![Nominal vs real house prices](reports/figures/03_nominal_vs_real.png)

### 3. The second-hand market absorbed nearly all of the adjustment

Over the same peak-to-trough window, **existing dwellings fell −14.4%** while
**new builds fell only −4.0%**. Construction costs kept climbing even as demand
collapsed, so builders could not sell far below cost. New builds are now
*above* their 2022 peak (+2.5%); existing dwellings remain 10.2% below it.

### 4. Germany corrected harder than its neighbours

![Cross-country comparison](reports/figures/04_country_comparison.png)

Germany's −12.9% is the deepest fall in this group. Poland, the Netherlands and
Spain did not correct at all over the same window.

### 5. In the micro data, floor area dominates everything else

![Rent by dwelling characteristic](reports/figures/07_rent_by_category.png)

The hedonic model prices an extra square metre at **4.72 EUR per month** (1999
Munich), and permutation importance shows living area alone accounts for a
77 EUR increase in RMSE when shuffled — roughly eight times the next feature.

![Implicit prices](reports/figures/13_hedonic_coefficients.png)

---

## Results

### Part A — hedonic regression (3,082 Munich dwellings)

Test set = 617 held-out dwellings. Target = monthly net rent in EUR.

| Model | RMSE (EUR) | MAE (EUR) | R² | MAPE |
|---|---:|---:|---:|---:|
| **Ridge (α=10)** | **134.14** | **101.09** | **0.538** | 25.7% |
| Ridge (α=1) | 134.44 | 101.33 | 0.536 | 25.6% |
| Linear Regression | 134.53 | 101.42 | 0.535 | 25.7% |
| Ridge (log target) | 135.62 | 100.82 | 0.528 | **24.7%** |
| Random Forest | 135.77 | 101.62 | 0.527 | 25.7% |
| Gradient Boosting | 137.33 | 102.82 | 0.516 | 26.9% |
| *Baseline (mean rent)* | *197.60* | *149.82* | *−0.003* | *39.7%* |

The regularised **linear** models win and the tree ensembles do slightly
*worse*. With three numeric features and mostly binary categoricals there are
few interactions for a tree to exploit, so the extra flexibility only adds
variance. **32.1% lower RMSE than the baseline.**

### Part B — one-step-ahead index forecast

Held-out test = the final 16 quarters (2021-Q4 → 2025-Q3), which contain the
entire boom-to-bust turning point.

| Model | RMSE (pp) | MAE (pp) | R² |
|---|---:|---:|---:|
| Ridge (α=1) | 3.020 | 2.378 | 0.777 |
| *Persistence baseline* | *3.025* | *2.381* | *0.776* |
| Ridge (α=10) | 3.216 | 2.530 | 0.747 |
| Random Forest | 4.760 | 3.644 | 0.446 |

**Ridge does not meaningfully beat the naive rule** "next quarter's growth
equals this quarter's" — a 0.2% difference in RMSE is noise, and the Random
Forest is clearly worse.

![Macro predictions](reports/figures/12_macro_predictions.png)

This is reported as a result rather than buried. An R² of 0.78 looks impressive
until you notice the naive benchmark scores 0.776: essentially all of the
apparent skill comes from the target being autocorrelated, not from the model
learning anything. Quarterly house price growth is close to a random walk at
this horizon, and beating it would require information genuinely outside the
price series — mortgage rates, construction permits, household income,
migration.

The notebook also demonstrates *why* the validation strategy matters, rather
than just asserting it:

| CV strategy | RMSE |
|---|---:|
| Random 5-fold (leaks the future) | 1.34 pp |
| `TimeSeriesSplit` (honest) | 2.05 pp |

A random split makes the model look **35% more accurate than it is**, because
it trains on quarters that come after the ones it is scored on.

---

## Honest limitations

- **The micro data is Munich rents in 1999, not German sale prices today.** It
  is used because it is the openly redistributable German housing dataset with
  per-dwelling attributes. The richest alternative (RWI-GEO-RED, based on
  ImmobilienScout24 listings) prohibits redistribution and needs a signed data
  agreement, so it cannot back a public repo. See
  [DATA_SOURCES.md](DATA_SOURCES.md#sources-considered-and-rejected).
- **R² of 0.54 leaves half the variance unexplained.** Residuals fan out for
  expensive flats, so the model is materially worse at the top of the market.
  The log-target variant has the best MAPE for exactly this reason.
- **The coefficients are not causal effects.** `amenity_score` is by
  construction the sum of the bathroom, kitchen and heating flags, so ridge
  splits credit arbitrarily between collinear features — which is why
  "Bathroom: Premium" comes out slightly negative even though premium bathrooms
  plainly rent for more in the raw group means. The notebook works through this
  explicitly and cross-checks with permutation importance.
- **Only 60 training quarters** are available for Part B. That is far too few
  for a flexible model, which is exactly what the Random Forest result shows.

---

## What I would do next

1. Add mortgage rate, construction permit and household income series to Part B
   — the only plausible route past the persistence benchmark.
2. Model `log(rent)` with an area × location interaction to fix the
   heteroscedasticity at the top of the market.
3. Apply for RWI-GEO-RED access to redo Part A on present-day national sale
   prices, keeping the same pipeline.

---

## Project structure

```
german-house-prices/
├── src/
│   ├── config.py          paths, source URLs, shared plot style
│   ├── download_data.py   fetch all sources + write checksummed MANIFEST
│   ├── preprocess.py      JSON-stat parser -> tidy tables
│   ├── features.py        preprocessing pipelines & lag construction
│   ├── train.py           hedonic model comparison
│   ├── forecast.py        time-series regression with TimeSeriesSplit
│   ├── diagnostics.py     residuals, coefficients, permutation importance
│   ├── evaluate.py        shared scoring helpers
│   └── plots.py           every figure in the report
├── notebooks/
│   ├── 01_eda_german_house_prices.ipynb    EDA, executed with outputs
│   └── 02_regression_modelling.ipynb       modelling, executed with outputs
├── data/
│   ├── raw/               downloaded, not committed (see MANIFEST.json)
│   └── processed/         tidy analysis tables
├── reports/
│   ├── figures/           14 figures
│   └── metrics_*.csv      score tables
├── models/                fitted pipelines (.joblib)
├── tests/                 pipeline sanity checks
├── DATA_SOURCES.md        provenance, licences, citations
└── Makefile
```

## Reproducing

Requires Python 3.10+.

```bash
pip install -r requirements.txt
make all
```

`make all` runs the full chain: download → preprocess → train → forecast →
figures → diagnostics. Individual stages:

```bash
python -m src.download_data   # fetch the four public sources
python -m src.preprocess      # build data/processed/
python -m src.train           # hedonic model comparison
python -m src.forecast        # index forecast
python -m src.plots           # regenerate figures
python -m src.diagnostics     # residuals & interpretation
pytest -q                     # sanity checks
```

Eurostat revises and extends its series quarterly, so a later download will
shift the figures slightly. The SHA-256 checksums in `data/raw/MANIFEST.json`
pin the exact vintage behind the committed results (retrieved 17 August 2026).

## Techniques demonstrated

Data acquisition from REST APIs · JSON-stat parsing · provenance tracking and
checksumming · tidy-data reshaping · index deflation · exploratory analysis and
correlation structure · feature engineering · `ColumnTransformer` /`Pipeline`
composition · high-cardinality categorical encoding with frequency pooling ·
target transformation · linear, regularised and ensemble regression ·
cross-validation · time-series-aware validation and leakage demonstration ·
baseline benchmarking · residual diagnostics and heteroscedasticity ·
coefficient interpretation and collinearity · permutation importance ·
reproducible project layout

## Data attribution

Contains data from **Eurostat** (`prc_hpi_q`, `prc_hicp_midx`), reused under
Eurostat's copyright and licence policy. Munich rent index data supplied by the
Department of Statistics, LMU Munich, as published with Fahrmeir, Kneib, Lang
and Marx (2013), *Regression: Models, Methods and Applications*, Springer.

Full citations in [DATA_SOURCES.md](DATA_SOURCES.md).

## Licence

Project code is MIT licensed — see [LICENSE](LICENSE). The licence covers the
code only; the underlying datasets remain under the terms of their publishers.
