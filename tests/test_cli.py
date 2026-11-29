"""End-to-end CLI runs on a small synthetic network."""

from __future__ import annotations

import logging

from corrosion_risk import cli

SMALL_ARGS = ["--n-joints", "800", "--logit-intercept", "9", "--max-iter", "40"]
SMALL_ARGS += ["--importance-repeats", "2", "--budget-joints", "20"]


def test_cli_writes_figure_and_output_log(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    figure = tmp_path / "fig.png"
    output_log = tmp_path / "logs" / "output.log"
    args = [*SMALL_ARGS, "--figure", str(figure), "--output-log", str(output_log)]
    assert cli.main(args) == 0
    assert figure.stat().st_size > 0
    text = output_log.read_text(encoding="utf-8")
    assert text.startswith("SIMULATED:")
    for line in ("Generated 800 pipeline joints:", "ROC AUC:", "BUSINESS VALUE ANALYSIS", "ROI:"):
        assert line in text
    assert text == "".join(f"{record.getMessage()}\n" for record in caplog.records)


def test_cli_output_log_is_reproducible(tmp_path):
    logs = [tmp_path / "a.log", tmp_path / "b.log"]
    for path in logs:
        assert cli.main([*SMALL_ARGS, "--no-figure", "--output-log", str(path)]) == 0
    assert logs[0].read_bytes() == logs[1].read_bytes()
