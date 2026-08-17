"""Central configuration: paths, data sources and plotting style.

Every external data source used in this project is declared here so that the
provenance of each file in ``data/raw`` can be traced back to a public URL.
See ``DATA_SOURCES.md`` for the full citations and licence terms.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

for _d in (RAW_DIR, PROCESSED_DIR, REPORTS_DIR, FIGURES_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Data sources
# --------------------------------------------------------------------------
EUROSTAT_API = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"

# Peer countries used to put the German house price cycle into context.
PEER_GEOS = ["EU27_2020", "DE", "FR", "NL", "ES", "PL"]

SOURCES = {
    # German house price index, quarterly, by type of dwelling.
    # purchase: TOTAL / DW_NEW (newly built) / DW_EXST (existing dwellings)
    # unit:     I15_Q (index, 2015 = 100) / RCH_A (% change on same quarter of previous year)
    "hpi_germany": {
        "url": (
            f"{EUROSTAT_API}/prc_hpi_q?format=JSON&lang=EN&geo=DE"
            "&purchase=TOTAL&purchase=DW_NEW&purchase=DW_EXST"
            "&unit=I15_Q&unit=RCH_A"
        ),
        "filename": "eurostat_hpi_germany.json",
        "title": "House price index (2015 = 100), quarterly, Germany",
        "dataset_code": "prc_hpi_q",
        "publisher": "Eurostat",
        "landing_page": "https://ec.europa.eu/eurostat/databrowser/view/prc_hpi_q/default/table",
        "licence": "Eurostat copyright/licence policy - reuse permitted with attribution",
    },
    # Same index for a set of peer economies, for cross-country comparison.
    "hpi_europe": {
        "url": (
            f"{EUROSTAT_API}/prc_hpi_q?format=JSON&lang=EN"
            + "".join(f"&geo={g}" for g in PEER_GEOS)
            + "&purchase=TOTAL&unit=I15_Q"
        ),
        "filename": "eurostat_hpi_europe.json",
        "title": "House price index (2015 = 100), quarterly, selected EU economies",
        "dataset_code": "prc_hpi_q",
        "publisher": "Eurostat",
        "landing_page": "https://ec.europa.eu/eurostat/databrowser/view/prc_hpi_q/default/table",
        "licence": "Eurostat copyright/licence policy - reuse permitted with attribution",
    },
    # Consumer price index, used to convert nominal house prices into real terms.
    "hicp_germany": {
        "url": (
            f"{EUROSTAT_API}/prc_hicp_midx?format=JSON&lang=EN"
            "&geo=DE&coicop=CP00&unit=I15"
        ),
        "filename": "eurostat_hicp_germany.json",
        "title": "HICP - all items (2015 = 100), monthly, Germany",
        "dataset_code": "prc_hicp_midx",
        "publisher": "Eurostat",
        "landing_page": "https://ec.europa.eu/eurostat/databrowser/view/prc_hicp_midx/default/table",
        "licence": "Eurostat copyright/licence policy - reuse permitted with attribution",
    },
    # Property-level micro data: the 1999 Munich rent index survey.
    "munich_rent": {
        "url": "http://www.bamlss.org/misc/rent99.raw",
        "filename": "munich_rent99.raw",
        "title": "Munich rent index 1999 (Munchner Mietspiegel), 3,082 dwellings",
        "dataset_code": "rent99",
        "publisher": "Department of Statistics, LMU Munich",
        "landing_page": "https://www.uni-goettingen.de/de/551625.html",
        "licence": "Published as supplementary teaching material to Fahrmeir et al. (2013)",
    },
}

# --------------------------------------------------------------------------
# Modelling
# --------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# The Munich rent index was collected in 1999; ages are measured against it.
MUNICH_SURVEY_YEAR = 1999

# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
FIG_DPI = 150

# A small, colour-blind-safe categorical palette used across every figure so
# the report reads as one visual system.
PALETTE = [
    "#3b6ea5",  # blue
    "#c8672e",  # orange
    "#4f8a5b",  # green
    "#8f5aa8",  # purple
    "#a8474a",  # red
    "#7a7f87",  # grey
]

INK = "#1f2429"
MUTED_INK = "#5b6068"
GRID = "#dfe3e8"


def apply_plot_style() -> None:
    """Apply the shared matplotlib style used by every figure in the report."""
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": FIG_DPI,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.labelsize": 10,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED_INK,
            "ytick.color": MUTED_INK,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "font.size": 10,
            "axes.prop_cycle": mpl.cycler(color=PALETTE),
        }
    )
