"""Shared fixtures: 518 real PHMSA reports (every fourth), the columns the analysis reads."""

from __future__ import annotations

from pathlib import Path

import pytest

from corrosion_risk.config import PHMSA_FILE


@pytest.fixture
def export() -> Path:
    """Path of the small PHMSA export."""
    return Path(__file__).parent / "fixtures" / PHMSA_FILE
