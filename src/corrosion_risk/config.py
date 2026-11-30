"""Settings and fixed facts for the PHMSA corrosion-cause analysis."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_LOG = REPO_ROOT / "output.log"  # copy of every reported line, rewritten each run
FIGURE_PATH = REPO_ROOT / "figures" / "corrosion_cause_ranking.png"
STYLE_PATH = Path(__file__).with_name("article.mplstyle")

DATA_DIR_VARIABLE = "MEDIUM_DATA_DIR"  # folder that holds the PHMSA export
DEFAULT_DATA_DIR = REPO_ROOT / "data"
PHMSA_FILE = "incident_gas_transmission_gathering_jan2010_present.txt"
PHMSA_URL = (
    "https://www.phmsa.dot.gov/data-and-statistics/pipeline/"
    "distribution-transmission-gathering-lng-and-liquid-accident-and-incident-data"
)
# SHA-256 of the export behind output.log (PHMSA replaces the file as reports arrive).
PHMSA_SHA256 = "3dccc17a9c750afc7031e5333437eff325426c35d2d2fe90d3ba9b7f5fc2dc05"

# Columns read from the export. Contact, address and narrative columns are never read.
YEAR = "IYEAR"
CAUSE = "CAUSE"
ITEM = "ITEM_INVOLVED"
MATERIAL = "MATERIAL_INVOLVED"
OPERATOR = "OPERATOR_ID"
INSTALLED = "INSTALLATION_YEAR"
DIAMETER = "PIPE_DIAMETER"
WALL = "PIPE_WALL_THICKNESS"
SMYS = "PIPE_SMYS"
PRESSURE = "MOP_PSIG"
CATEGORIES = (
    "PIPE_COATING_TYPE",
    "PIPE_SEAM_TYPE",
    "CLASS_LOCATION_TYPE",
    "COULD_BE_HCA",
    "ON_OFF_SHORE",
    "PIPELINE_FUNCTION",
)
READ_COLUMNS = (
    YEAR,
    CAUSE,
    ITEM,
    MATERIAL,
    OPERATOR,
    INSTALLED,
    DIAMETER,
    WALL,
    SMYS,
    PRESSURE,
    *CATEGORIES,
)

CORROSION = "CORROSION FAILURE"  # value of CAUSE that defines the target
# Form F 7100.2 asks items C3a-h (diameter, wall, SMYS, seam, coating) of every report whose
# item C3 is Pipe and whose item C2 is Carbon Steel, before and independent of the cause.
PIPE = "PIPE"
CARBON_STEEL = "CARBON STEEL"

AGE = "age_at_incident_years"
HOOP = "hoop_stress_at_mop_pct_smys"
NUMERIC_FEATURES = (AGE, "diameter_in", "wall_in", "smys_psi", "mop_psig", HOOP)
CATEGORY_FEATURES = tuple(name.lower() for name in CATEGORIES)
TARGET = "is_corrosion"
PERCENT = 100.0


@dataclass(frozen=True)
class ModelConfig:
    """Split, model and evaluation settings."""

    last_train_year: int = 2019
    """Incidents up to this year train the model; later ones are the test set."""
    last_test_year: int = 2025
    """Last complete year in the export behind the published log."""
    max_depth: int = 4
    """Maximum tree depth (article)."""
    learning_rate: float = 0.08
    """Boosting learning rate (article)."""
    max_iter: int = 100
    """Boosting rounds."""
    min_category_count: int = 10
    """Training rows a category needs to get its own column."""
    seed: int = 42
    """Random state of the models, folds, bootstrap and permutations."""
    folds: int = 5
    """Operator-grouped folds used for out-of-fold training predictions."""
    budget: int = 50
    """Length of the ranked list (article: 50)."""
    bootstrap_samples: int = 2000
    """Resamples behind the 95% interval of each ROC AUC."""
    importance_repeats: int = 20
    """Shuffles per feature for permutation importance on the test set."""


def resolve_export(flag: Path | None = None) -> Path:
    """Return the path of the PHMSA export.

    Args:
        flag: Path given on the command line, if any.

    Returns:
        ``flag``, or the export inside ``MEDIUM_DATA_DIR`` or ``data/``.

    Raises:
        FileNotFoundError: If the file is missing; the message says where to get it.
    """
    path = flag or Path(os.environ.get(DATA_DIR_VARIABLE, DEFAULT_DATA_DIR)) / PHMSA_FILE
    if not path.exists():
        raise FileNotFoundError(f"{PHMSA_FILE} not found; download it as described in {PHMSA_URL}")
    return path
