"""Read PHMSA incident reports and build the modelled table."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from corrosion_risk.config import (
    AGE,
    CARBON_STEEL,
    CATEGORIES,
    CAUSE,
    CORROSION,
    DIAMETER,
    HOOP,
    INSTALLED,
    ITEM,
    MATERIAL,
    OPERATOR,
    PERCENT,
    PIPE,
    PRESSURE,
    READ_COLUMNS,
    SMYS,
    TARGET,
    WALL,
    YEAR,
)


def hash_file(path: Path) -> str:
    """Return the SHA-256 of a file.

    Args:
        path: File to hash.

    Returns:
        Hexadecimal digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_incidents(path: Path) -> pd.DataFrame:
    """Read the needed columns of the tab-delimited export; contact columns stay unread.

    Args:
        path: PHMSA export.

    Returns:
        One row per incident report, text columns stripped, blanks as NaN.
    """
    frame = pd.read_csv(
        path, sep="\t", encoding="latin1", usecols=list(READ_COLUMNS), dtype=str, low_memory=False
    )
    return frame.apply(lambda column: column.str.strip()).replace("", np.nan)


def measure_fill_rates(incidents: pd.DataFrame) -> pd.DataFrame:
    """Return the share of usable values per column for corrosion and other causes.

    A numeric column counts as usable when it parses as a number ("UNKNOWN" does not).

    Args:
        incidents: Output of :func:`load_incidents` or a subset.

    Returns:
        Columns ``corrosion`` and ``other``, indexed by export column.
    """
    is_corrosion = incidents[CAUSE] == CORROSION
    numbers = incidents[[INSTALLED, DIAMETER, WALL, SMYS, PRESSURE]]
    usable = numbers.apply(pd.to_numeric, errors="coerce").join(incidents[list(CATEGORIES)])
    filled = usable.notna()
    return pd.DataFrame(
        {"corrosion": filled[is_corrosion].mean(), "other": filled[~is_corrosion].mean()}
    )


def select_pipe_incidents(incidents: pd.DataFrame) -> pd.DataFrame:
    """Keep the reports where the form asks for pipe attributes whatever the cause.

    Args:
        incidents: Output of :func:`load_incidents`.

    Returns:
        Reports whose item involved is carbon-steel pipe.
    """
    keep = (incidents[ITEM] == PIPE) & (incidents[MATERIAL] == CARBON_STEEL)
    return incidents[keep].reset_index(drop=True)


def build_features(incidents: pd.DataFrame) -> pd.DataFrame:
    """Build pre-incident pipe attributes and the target.

    Hoop stress is Barlow's formula, P D / (2 t), the relation behind the design formula in
    49 CFR 192.105, at the maximum operating pressure and as a percentage of SMYS.

    Args:
        incidents: Pipe incidents.

    Returns:
        Feature columns, ``is_corrosion``, the incident year and the operator id.
    """
    numbers = {
        name: pd.to_numeric(incidents[name], errors="coerce")
        for name in (YEAR, INSTALLED, DIAMETER, WALL, SMYS, PRESSURE)
    }
    frame = pd.DataFrame(
        {
            YEAR: numbers[YEAR].astype(int),
            OPERATOR: incidents[OPERATOR],
            TARGET: (incidents[CAUSE] == CORROSION).astype(int),
            AGE: numbers[YEAR] - numbers[INSTALLED],
            "diameter_in": numbers[DIAMETER],
            "wall_in": numbers[WALL],
            "smys_psi": numbers[SMYS],
            "mop_psig": numbers[PRESSURE],
        }
    )
    frame[AGE] = frame[AGE].where(frame[AGE] >= 0)
    stress = numbers[PRESSURE] * numbers[DIAMETER] / (2 * numbers[WALL].where(numbers[WALL] > 0))
    frame[HOOP] = PERCENT * stress / numbers[SMYS].where(numbers[SMYS] > 0)
    for name in CATEGORIES:
        frame[name.lower()] = incidents[name].fillna("NOT REPORTED")
    return frame
