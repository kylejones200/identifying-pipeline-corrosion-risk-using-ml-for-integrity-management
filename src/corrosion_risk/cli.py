"""Command line entry point."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from corrosion_risk.config import (
    CAUSE,
    CORROSION,
    FIGURE_PATH,
    OPERATOR,
    OUTPUT_LOG,
    PERCENT,
    PHMSA_SHA256,
    TARGET,
    YEAR,
    ModelConfig,
    resolve_export,
)
from corrosion_risk.model import BOOSTING, Evaluation, Split, evaluate, split_by_year
from corrosion_risk.phmsa import (
    build_features,
    hash_file,
    load_incidents,
    measure_fill_rates,
    select_pipe_incidents,
)
from corrosion_risk.plotting import plot_capture

LOG_FORMAT = "%(message)s"
logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser; defaults come from :class:`ModelConfig`.

    Returns:
        Configured parser.
    """
    config = ModelConfig()
    parser = argparse.ArgumentParser(prog="python -m corrosion_risk")
    parser.add_argument("--phmsa", type=Path, default=None, help="path of the PHMSA export")
    parser.add_argument("--last-train-year", type=int, default=config.last_train_year)
    parser.add_argument("--budget", type=int, default=config.budget, help="ranked list length")
    parser.add_argument("--seed", type=int, default=config.seed)
    parser.add_argument("--figure", type=Path, default=FIGURE_PATH)
    parser.add_argument("--output-log", type=Path, default=OUTPUT_LOG)
    return parser


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log``.

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to close.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    return handler


def report_population(path: Path, config: ModelConfig) -> Split:
    """Log what was read and selected, and return the split.

    Args:
        path: PHMSA export.
        config: Split years.

    Returns:
        Training and test rows.
    """
    digest = hash_file(path)
    incidents = load_incidents(path)
    pipe = select_pipe_incidents(incidents)
    logger.info("PHMSA gas transmission and gathering incident reports, Jan 2010 to present")
    logger.info(
        "Export SHA-256 %s (%s)",
        digest,
        "the recorded export" if digest == PHMSA_SHA256 else "differs from the recorded export",
    )
    for label, frame in (("All reports", incidents), ("Carbon-steel pipe reports", pipe)):
        share = (frame[CAUSE] == CORROSION).mean()
        logger.info("%s: %d, corrosion %.1f%%", label, len(frame), PERCENT * share)
    logger.info("Usable values, corrosion / other causes (all reports -> pipe reports):")
    before, after = measure_fill_rates(incidents), measure_fill_rates(pipe)
    for name in before.index:
        logger.info(
            "  %-20s %3.0f%% / %3.0f%%  ->  %3.0f%% / %3.0f%%",
            name,
            *(PERCENT * before.loc[name]),
            *(PERCENT * after.loc[name]),
        )
    split = split_by_year(build_features(pipe), config)
    for label, part in (("Train", split.train), ("Test", split.test)):
        logger.info(
            "%s %d-%d: %d incidents, %d corrosion (%.1f%%), %d operators",
            label,
            part[YEAR].min(),
            part[YEAR].max(),
            len(part),
            part[TARGET].sum(),
            PERCENT * part[TARGET].mean(),
            part[OPERATOR].nunique(),
        )
    return split


def report_evaluation(result: Evaluation, split: Split, config: ModelConfig) -> None:
    """Log the model beside the baselines.

    Args:
        result: Evaluation tables.
        split: Training and test rows.
        config: Settings.
    """
    positives = int(split.test[TARGET].sum())
    logger.info(
        "Was the cause corrosion? Test results (top %d of %d):", config.budget, len(split.test)
    )
    for row in result.table.itertuples():
        logger.info(
            "  %-20s ROC AUC %.3f (95%% %.3f-%.3f)  AP %.3f  corrosion in top %d: %.1f of %d",
            row.ranking,
            row.roc_auc,
            row.low,
            row.high,
            row.average_precision,
            config.budget,
            row.top_hits,
            positives,
        )
    model = result.table.set_index("ranking").loc[BOOSTING]
    others = result.table[result.table["ranking"] != BOOSTING]
    best = others.loc[others["roc_auc"].idxmax()]
    logger.info(
        "%s %s the best other ranking by ROC AUC (%s, %.3f)",
        BOOSTING.capitalize(),
        "beats" if model["roc_auc"] > best["roc_auc"] else "does not beat",
        best["ranking"],
        best["roc_auc"],
    )
    logger.info("Threshold %.3f chosen on operator-grouped training folds:", result.threshold)
    for label, values in (
        (BOOSTING, result.at_threshold),
        ("flag every incident", result.flag_all),
    ):
        logger.info(
            "  %-20s flags %d: precision %.3f, recall %.3f, F1 %.3f",
            label,
            values["flagged"],
            values["precision"],
            values["recall"],
            values["f1"],
        )
    logger.info("Permutation importance (drop in test ROC AUC):")
    for name, value in result.importance.items():
        logger.info("  %-28s %+.3f", name, value)
    logger.info(
        "Reports exist only for pipe that failed, so these scores rank causes among incidents; "
        "they are not the probability that a pipe will fail."
    )


def main(argv: list[str] | None = None) -> int:
    """Run the analysis.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    config = ModelConfig(last_train_year=args.last_train_year, budget=args.budget, seed=args.seed)
    handler = configure_logging(args.output_log)
    try:
        split = report_population(resolve_export(args.phmsa), config)
        result = evaluate(split, config)
        report_evaluation(result, split, config)
        plot_capture(split.test[TARGET].to_numpy(), result.scores, args.figure)
        return 0
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
