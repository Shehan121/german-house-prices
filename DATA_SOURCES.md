# Data sources

Every number in this project comes from one of the four public datasets below.
None of the data is simulated, synthesised or hand-edited.

Nothing in `data/raw/` is committed to the repository. Running
`python -m src.download_data` rebuilds it from the original URLs and writes
`data/raw/MANIFEST.json`, which records the exact URL, the retrieval timestamp
and a SHA-256 checksum for every file. That is what makes the results here
reproducible and auditable rather than just plausible.

Retrieval date for the figures currently in `reports/`: **17 August 2026**.

---

## 1. German house price index

| | |
|---|---|
| **Publisher** | Eurostat (European Statistical Office) |
| **Dataset code** | `prc_hpi_q` — House price index, quarterly data |
| **Coverage** | Germany, 2005-Q1 to 2026-Q1 (85 quarters) |
| **Breakdown** | Total / newly built dwellings / existing dwellings |
| **Units used** | `I15_Q` index (2015 = 100), `RCH_A` % change on same quarter of previous year |
| **Landing page** | https://ec.europa.eu/eurostat/databrowser/view/prc_hpi_q/default/table |
| **API endpoint** | https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/prc_hpi_q |
| **SHA-256** | `a6ca7d5db0a2a8789ba230488043ccce713cd8e17d63630a09790a62573fe90f` |

Eurostat compiles this index from data supplied by the national statistical
institutes. The German component is produced by the **Statistisches Bundesamt
(Destatis)** as the *Häuserpreisindex*, GENESIS table 61262, and covers actual
transaction prices for owner-occupied residential property.

- Destatis equivalent: https://www.destatis.de/EN/Themes/Economy/Prices/Construction-Prices-And-Real-Property-Prices/_node.html
- Methodology: Eurostat/ECB *Handbook on Residential Property Price Indices* (RPPI), 2013.

**Licence:** Eurostat's reuse policy permits reproduction with acknowledgement
of the source. See https://ec.europa.eu/eurostat/about-us/policies/copyright

**Citation**

> Eurostat (2026). *House price index (2015 = 100) — quarterly data* [dataset,
> code `prc_hpi_q`]. Retrieved 17 August 2026.

---

## 2. House price index for peer economies

Same dataset (`prc_hpi_q`), retrieved for `EU27_2020`, `DE`, `FR`, `NL`, `ES`
and `PL` so that the German cycle can be judged against comparable markets
rather than in isolation.

| | |
|---|---|
| **SHA-256** | `743ba7c8b8873c6d085a01250f6630545fd96c0558ac966c56cdd69dc6a78a8f` |

---

## 3. German consumer price index (HICP)

| | |
|---|---|
| **Publisher** | Eurostat |
| **Dataset code** | `prc_hicp_midx` — Harmonised Index of Consumer Prices, monthly |
| **Coverage** | Germany, 1996-01 onward; `CP00` (all items), index 2015 = 100 |
| **Landing page** | https://ec.europa.eu/eurostat/databrowser/view/prc_hicp_midx/default/table |
| **SHA-256** | `42c1aba25e900b1e29ece1c6e41e83c2e8d3af23eccbc68fdf0a991e7b978000` |

Used to deflate the nominal house price index into real terms. Monthly values
are averaged to quarters to match the frequency of the house price index.

**Citation**

> Eurostat (2026). *HICP — monthly data (index)* [dataset, code
> `prc_hicp_midx`]. Retrieved 17 August 2026.

---

## 4. Munich rent index 1999 (`rent99`)

| | |
|---|---|
| **Publisher** | Department of Statistics, LMU Munich (data archive) |
| **Original survey** | *Münchner Mietspiegel 1999* — the official Munich rent index survey |
| **Observations** | 3,082 dwellings, 336 districts |
| **Download URL** | http://www.bamlss.org/misc/rent99.raw |
| **SHA-256** | `7cdb3bf10a166040b73242b335862b8ab615720efcadf15967d5cea69b3ade43` |

A *Mietspiegel* is a legally mandated rent survey that German municipalities
publish to establish the local reference rent. The 1999 Munich edition is
distributed as teaching material with Fahrmeir et al. (2013) and is also
shipped in the R packages `gamlss.data` and `bamlss`.

### Variables as supplied

| Raw column | Meaning | Coding |
|---|---|---|
| `rent` | net rent per month | EUR |
| `rentsqm` | net rent per month per m² | EUR |
| `area` | living area | m² |
| `yearc` | year of construction | 1918–1997 |
| `location` | quality of location | 1 = average, 2 = good, 3 = top |
| `bath` | bathroom quality | 0 = standard, 1 = premium |
| `kitchen` | kitchen quality | 0 = standard, 1 = premium |
| `cheating` | central heating | 0 = without, 1 = with |
| `district` | district of Munich | numeric ID |

The categorical codings were verified empirically against group means before
use — dwellings coded `cheating = 1` rent for 7.38 EUR/m² against 4.80 EUR/m²
for those coded `0`, confirming that `1` means *with* central heating.

**Important caveat.** This dataset measures **rents in Munich in 1999**, not
national house purchase prices, and not present-day values. It is used here
because it is the openly redistributable German housing micro-dataset with
per-dwelling attributes — exactly the structure a hedonic model needs. Its
conclusions describe the 1999 Munich rental market and should not be read as
statements about German house prices today. That is what the Eurostat series
above is for.

**Citation**

> Fahrmeir, L., Kneib, T., Lang, S. and Marx, B. (2013). *Regression: Models,
> Methods and Applications*. Springer, Berlin. Munich rent index data, supplied
> by the Department of Statistics, LMU Munich.

---

## Sources considered and rejected

Documenting what was *not* used matters as much as what was, because the choice
constrained the whole project:

| Source | Why not used |
|---|---|
| **RWI-GEO-RED / REDX** (RWI Essen, ImmobilienScout24 listings, 2007–2024) | The richest German property micro-dataset available — millions of listings with full attributes. Licensed for non-commercial use with **redistribution explicitly prohibited**, and access requires a signed data-use agreement, so it cannot underpin a public repository. https://www.rwi-essen.de/en/research-advice/further/research-data-center-ruhr-fdz/data-sets/rwi-geo-red |
| **Kaggle "Apartment rental offers in Germany"** (268,850 ImmoScout24 listings) | Requires authenticated Kaggle API access, and its own provenance is a third-party scrape rather than an official statistical release. |
| **Bodenrichtwerte** (municipal land reference values, e.g. Bielefeld and Münster open data, CC-BY 4.0) | Genuinely open and genuinely German prices, but they value *undeveloped land per m²* rather than dwellings, and are published city by city with inconsistent schemas. |
| **Destatis GENESIS API** (tables 61262, 61511) | The authoritative national source, but the API requires free registration, which would stop this repository being reproducible by a stranger with one command. The Eurostat mirror of the same Destatis index needs no credentials. |

---

## Reproducing

```bash
python -m src.download_data   # fetch all four sources, write MANIFEST.json
python -m src.preprocess      # build the tidy tables in data/processed/
```

Because Eurostat revises and extends its series each quarter, re-running the
download at a later date will produce slightly different figures from those
reported here. The checksums in `MANIFEST.json` identify the exact vintage the
committed results were computed from.
