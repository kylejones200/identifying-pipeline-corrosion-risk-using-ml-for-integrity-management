"""End-to-end run on the small real export."""

from __future__ import annotations

import pytest

from corrosion_risk import cli
from corrosion_risk.config import resolve_export


def run(export, folder):
    args = ["--phmsa", str(export), "--budget", "10", "--figure", str(folder / "fig.png")]
    assert cli.main([*args, "--output-log", str(folder / "output.log")]) == 0
    return (folder / "output.log").read_bytes(), (folder / "fig.png").read_bytes()


def test_cli_reports_and_reruns_identically(export, tmp_path):
    first = run(export, tmp_path)
    assert run(export, tmp_path) == first
    text = first[0].decode()
    for line in ("gradient boosting", "offshore first", "base rate", "not the probability"):
        assert line in text
    assert str(export.parent) not in text


def test_missing_export_names_the_source(tmp_path):
    with pytest.raises(FileNotFoundError, match="phmsa.dot.gov"):
        resolve_export(tmp_path / "missing.txt")
