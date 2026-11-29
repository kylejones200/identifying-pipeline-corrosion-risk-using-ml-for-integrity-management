"""Command line entry point: run the article's analysis end to end and write the figure."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from corrosion_risk.config import (
    DEFAULT_FIGURE_PATH,
    OUTPUT_LOG,
    REPO_ROOT,
    AnalysisConfig,
    DataConfig,
    ModelConfig,
    WorkListConfig,
)
from corrosion_risk.data import generate_pipeline_corrosion_data, log_data_summary, prepare_features
from corrosion_risk.model import analyze_feature_importance, train_corrosion_risk_model
from corrosion_risk.plotting import create_risk_visualizations
from corrosion_risk.worklist import analyze_business_value, create_work_list, score_test_joints

LOG_FORMAT = "%(message)s"  # bare report lines, no timestamps, so output.log is reproducible

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser; defaults come from the config dataclasses.

    Returns:
        Configured parser.
    """
    data, model, work = DataConfig(), ModelConfig(), WorkListConfig()
    parser = argparse.ArgumentParser(
        prog="corrosion-risk",
        description="Rank synthetic pipeline joints by corrosion risk and build a work list.",
    )
    parser.add_argument("--n-joints", type=int, default=data.n_joints)
    parser.add_argument("--seed", type=int, default=data.seed, help="data generator seed")
    parser.add_argument(
        "--logit-intercept",
        type=float,
        default=data.logit_intercept,
        help="constant added to the label model's failure logit (article: none)",
    )
    parser.add_argument("--max-iter", type=int, default=model.max_iter, help="boosting rounds")
    parser.add_argument("--importance-repeats", type=int, default=model.importance_repeats)
    parser.add_argument("--budget-joints", type=int, default=work.budget_joints)
    parser.add_argument("--figure", type=Path, default=DEFAULT_FIGURE_PATH, help="figure path")
    parser.add_argument("--no-figure", action="store_true", help="skip writing the figure")
    parser.add_argument(
        "--output-log",
        type=Path,
        default=OUTPUT_LOG,
        help=f"file that receives a copy of every reported line (default: {OUTPUT_LOG.name})",
    )
    return parser


def build_config(args: argparse.Namespace) -> AnalysisConfig:
    """Turn parsed arguments into an :class:`AnalysisConfig`.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Settings for one run.
    """
    return AnalysisConfig(
        data=DataConfig(
            n_joints=args.n_joints, seed=args.seed, logit_intercept=args.logit_intercept
        ),
        model=ModelConfig(max_iter=args.max_iter, importance_repeats=args.importance_repeats),
        work_list=WorkListConfig(budget_joints=args.budget_joints),
    )


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log`` (rewritten each run).

    The root logger is set to INFO even when handlers already exist (pytest, notebooks),
    so the file never ends up empty. Library warnings use ``warnings`` and stay on stderr.

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to remove and close when the run ends.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout), file_handler],
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if file_handler not in root.handlers:  # basicConfig is a no-op once root has handlers
        root.addHandler(file_handler)
    return file_handler


def display_path(path: Path) -> Path:
    """Show a path relative to the repository root when it lies inside it.

    Args:
        path: Path to report.

    Returns:
        ``path`` relative to ``REPO_ROOT``, or unchanged when outside it.
    """
    resolved = path.resolve()
    return resolved.relative_to(REPO_ROOT) if resolved.is_relative_to(REPO_ROOT) else path


def run_analysis(config: AnalysisConfig, figure: Path | None = None) -> dict:
    """Generate data, train, rank, value the work list and optionally draw the figure.

    Args:
        config: Settings for the run.
        figure: Where to save the figure, or ``None`` to skip it.

    Returns:
        ``metrics``, ``importance``, ``work_list``, ``risk_df`` and ``business_value``.
    """
    logger.info(
        "SIMULATED: synthetic pipeline joints from a seeded generator (seed %d), "
        "as in the article.",
        config.data.seed,
    )
    df = generate_pipeline_corrosion_data(config.data)
    log_data_summary(df)
    X, y, numeric_cols, categorical_cols = prepare_features(df)
    result = train_corrosion_risk_model(X, y, numeric_cols, categorical_cols, config.model)
    importance = analyze_feature_importance(result, config.model)
    risk_df = score_test_joints(result.X_test, result.y_test, result.y_pred_proba, config.work_list)
    work_list = create_work_list(risk_df, config.work_list)
    business_value = analyze_business_value(work_list, risk_df, config.work_list)
    if figure is not None:
        path = create_risk_visualizations(
            risk_df, work_list, result.metrics["optimal_threshold"], figure
        )
        logger.info("Created: %s", display_path(path))
    return {
        "metrics": result.metrics,
        "importance": importance,
        "work_list": work_list,
        "risk_df": risk_df,
        "business_value": business_value,
    }


def main(argv: list[str] | None = None) -> int:
    """Run the analysis and log the article's numbers.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    file_handler = configure_logging(args.output_log)
    try:
        run_analysis(build_config(args), None if args.no_figure else args.figure)
        return 0
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
