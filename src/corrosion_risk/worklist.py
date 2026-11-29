"""Work-list ranking and business value (article sections "Risk Ranking and Work
Prioritization" and "Model Calibration and Business Value")."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from corrosion_risk.config import (
    ACTUAL_FAILURE_COL,
    AGE_COL,
    COATING_COL,
    CP_COL,
    HCA_DISTANCE_COL,
    METAL_LOSS_COL,
    PERCENT_PER_UNIT,
    RISK_SCORE_COL,
    RISK_VALUE_COL,
    SOIL_COL,
    VALUE_PER_DOLLAR_COL,
    WORK_COST_COL,
    WorkListConfig,
)

logger = logging.getLogger(__name__)

RULE_WIDTH = 70  # width of the "=" banner around the business value table
TABLE_WIDTH = 100  # width of the "-" rule under the strategy table header


def score_test_joints(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred_proba: np.ndarray,
    config: WorkListConfig | None = None,
) -> pd.DataFrame:
    """Attach risk score, actual outcome, work cost, risk value and value per dollar.

    Work cost is the base cost plus a premium that falls linearly with distance
    to a High Consequence Area and reaches zero at
    ``hca_scale_points * hca_distance_per_point_m`` metres.

    Args:
        X_test: Held-out features.
        y_test: Held-out failure labels.
        y_pred_proba: Predicted failure probability per joint.
        config: Cost model.

    Returns:
        Copy of ``X_test`` with the five scoring columns added.
    """
    config = config or WorkListConfig()
    risk_df = X_test.copy()
    risk_df[RISK_SCORE_COL] = y_pred_proba
    risk_df[ACTUAL_FAILURE_COL] = y_test.values
    hca_points = np.maximum(
        0, config.hca_scale_points - risk_df[HCA_DISTANCE_COL] / config.hca_distance_per_point_m
    )
    risk_df[WORK_COST_COL] = config.base_cost_usd + config.cost_per_hca_point_usd * hca_points
    risk_df[RISK_VALUE_COL] = config.consequence_usd * risk_df[RISK_SCORE_COL]
    risk_df[VALUE_PER_DOLLAR_COL] = risk_df[RISK_VALUE_COL] / risk_df[WORK_COST_COL]
    return risk_df


def create_work_list(risk_df: pd.DataFrame, config: WorkListConfig | None = None) -> pd.DataFrame:
    """Take the budgeted number of joints with the highest value per dollar.

    Args:
        risk_df: Output of :func:`score_test_joints`.
        config: Budget and logging settings.

    Returns:
        The work list, highest value per dollar first.
    """
    config = config or WorkListConfig()
    budget = config.budget_joints
    work_list = risk_df.sort_values(VALUE_PER_DOLLAR_COL, ascending=False).head(budget)
    total_failures = int(risk_df[ACTUAL_FAILURE_COL].sum())
    captured = int(work_list[ACTUAL_FAILURE_COL].sum())
    logger.info("Work List Summary:")
    logger.info("  Budget: %d joints", budget)
    logger.info("  Total joints: %d", len(risk_df))
    logger.info("  Budget utilization: %.1f%%", PERCENT_PER_UNIT * budget / len(risk_df))
    logger.info("  Total failures in test set: %d", total_failures)
    logger.info("  Failures captured in work list: %d", captured)
    logger.info("  Capture rate: %.1f%%", PERCENT_PER_UNIT * captured / total_failures)
    logger.info("  Average risk score (top %d): %.3f", budget, work_list[RISK_SCORE_COL].mean())
    logger.info("  Average risk score (full set): %.3f", risk_df[RISK_SCORE_COL].mean())
    logger.info("  Total work cost: $%s", f"{work_list[WORK_COST_COL].sum():,.0f}")
    logger.info("  Average cost per joint: $%s", f"{work_list[WORK_COST_COL].mean():,.0f}")
    logger.info("Top %d Priority Joints:", config.top_joints_logged)
    for rank, row in enumerate(work_list.head(config.top_joints_logged).itertuples(), 1):
        logger.info("  Joint #%d (ID: %d):", rank, row.Index)
        logger.info("    Risk Score: %.3f", getattr(row, RISK_SCORE_COL))
        logger.info("    Value/Cost: $%.2f per $1", getattr(row, VALUE_PER_DOLLAR_COL))
        logger.info(
            "    Age: %d years, Coating: %s", getattr(row, AGE_COL), getattr(row, COATING_COL)
        )
        logger.info(
            "    CP: %.3f V, Soil: %.0f ohm-cm", getattr(row, CP_COL), getattr(row, SOIL_COL)
        )
        logger.info(
            "    Metal Loss: %.1f%%, HCA Distance: %.0f m",
            getattr(row, METAL_LOSS_COL),
            getattr(row, HCA_DISTANCE_COL),
        )
    return work_list


def select_strategy_joints(
    risk_df: pd.DataFrame, work_list: pd.DataFrame, config: WorkListConfig
) -> dict[str, pd.DataFrame]:
    """Pick the budgeted joints under each prioritization strategy.

    Args:
        risk_df: Output of :func:`score_test_joints`.
        work_list: Output of :func:`create_work_list` (the ML strategy).
        config: Budget and random-baseline seed.

    Returns:
        Strategy label -> selected joints, in the article's table order.
    """
    budget = config.budget_joints
    return {
        "ML Model (Value/Cost)": work_list,
        "ILI Metal Loss Sort": risk_df.sort_values(METAL_LOSS_COL, ascending=False).head(budget),
        "Age-Based Sort": risk_df.sort_values(AGE_COL, ascending=False).head(budget),
        "Random Sampling": risk_df.sample(budget, random_state=config.random_seed),
    }


def compute_lift_pct(captured: int, baseline_captured: int) -> float:
    """Percent more failures captured than a baseline (0 when the baseline captured none).

    Args:
        captured: Failures captured by the strategy.
        baseline_captured: Failures captured by the baseline.

    Returns:
        Lift in percent.
    """
    if baseline_captured == 0:
        return 0.0
    return (captured - baseline_captured) / baseline_captured * PERCENT_PER_UNIT


def analyze_business_value(
    work_list: pd.DataFrame, risk_df: pd.DataFrame, config: WorkListConfig | None = None
) -> dict[str, dict[str, float]]:
    """Compare failures captured and cost across strategies; value the ML gain over ILI.

    Args:
        work_list: Output of :func:`create_work_list`.
        risk_df: Output of :func:`score_test_joints`.
        config: Budget, consequence and random-baseline seed.

    Returns:
        Strategy label -> ``captured``, ``cost_usd``, ``capture_rate``; plus key
        ``"value"`` with ``additional_failures``, ``value_gain_usd`` and ``roi``.
    """
    config = config or WorkListConfig()
    total_joints = len(risk_df)
    total_failures = int(risk_df[ACTUAL_FAILURE_COL].sum())
    selections = select_strategy_joints(risk_df, work_list, config)

    logger.info("=" * RULE_WIDTH)
    logger.info("BUSINESS VALUE ANALYSIS")
    logger.info("=" * RULE_WIDTH)
    logger.info(
        "Total Network: %d joints, %d failures (%.1f%%)",
        total_joints,
        total_failures,
        PERCENT_PER_UNIT * total_failures / total_joints,
    )
    logger.info(
        "Inspection Budget: %d joints (%.1f%% of network)",
        config.budget_joints,
        PERCENT_PER_UNIT * config.budget_joints / total_joints,
    )
    logger.info(
        "%-25s %-20s %-15s %-15s %s",
        "Strategy",
        "Failures Captured",
        "Capture Rate",
        "Cost",
        "Cost/Failure",
    )
    logger.info("-" * TABLE_WIDTH)
    results: dict[str, dict[str, float]] = {}
    for label, joints in selections.items():
        captured = int(joints[ACTUAL_FAILURE_COL].sum())
        cost = float(joints[WORK_COST_COL].sum())
        cost_per_failure = cost / captured if captured > 0 else float("inf")
        results[label] = {
            "captured": captured,
            "cost_usd": cost,
            "capture_rate": captured / total_failures,
        }
        logger.info(
            "%s",
            f"{label:<25} {captured:>8}/{total_failures:<10} "
            f"{captured / total_failures:>14.1%} ${cost:>13,.0f} ${cost_per_failure:>12,.0f}",
        )

    ml, ili, age, rand = (results[label]["captured"] for label in selections)
    logger.info("ML Model Lift:")
    logger.info("  vs ILI Sort:      +%.1f%% failures captured", compute_lift_pct(ml, ili))
    logger.info("  vs Age Sort:      +%.1f%% failures captured", compute_lift_pct(ml, age))
    logger.info("  vs Random:        +%.1f%% failures captured", compute_lift_pct(ml, rand))

    ml_cost = results["ML Model (Value/Cost)"]["cost_usd"]
    value_gain = (ml - ili) * config.consequence_usd
    results["value"] = {
        "additional_failures": ml - ili,
        "value_gain_usd": value_gain,
        "roi": value_gain / ml_cost,
    }
    logger.info("Estimated Value (vs ILI Sort):")
    logger.info("  Additional failures prevented: %d", ml - ili)
    logger.info("  Value of prevented failures: $%s", f"{value_gain:,.0f}")
    logger.info("  ROI: %.1fx inspection cost", value_gain / ml_cost)
    return results
