"""Synthetic joint-level integrity data (article section "Synthetic Data Generation")."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from corrosion_risk.config import (
    AGE_COL,
    CATEGORICAL_COLS,
    COATING_COL,
    COATING_DEGRADATION,
    COATING_SHARES,
    COATINGS,
    CP_COL,
    HCA_DISTANCE_COL,
    METAL_LOSS_COL,
    NACE_CP_CRITERION_V,
    NEAR_WATER_COL,
    PERCENT_PER_UNIT,
    PRESSURE_COL,
    SOIL_COL,
    TARGET_COL,
    TEMP_COL,
    DataConfig,
)

logger = logging.getLogger(__name__)


def draw_joint_features(rng: np.random.Generator, config: DataConfig) -> pd.DataFrame:
    """Draw the feature columns, in the article's draw order.

    Args:
        rng: Random generator; its state advances by one draw per column.
        config: Distribution settings.

    Returns:
        One row per joint with age, soil, CP, coating, water, HCA distance,
        pressure, temperature and ILI metal loss columns.
    """
    n = config.n_joints
    return pd.DataFrame(
        {
            AGE_COL: rng.integers(config.age_min_years, config.age_max_years, n),
            SOIL_COL: rng.normal(config.soil_mean_ohm_cm, config.soil_sd_ohm_cm, n).clip(
                config.soil_min_ohm_cm, config.soil_max_ohm_cm
            ),
            CP_COL: rng.normal(config.cp_mean_v, config.cp_sd_v, n),
            COATING_COL: rng.choice(list(COATINGS), n, p=list(COATING_SHARES)),
            NEAR_WATER_COL: rng.choice(
                [0, 1], n, p=[1 - config.near_water_share, config.near_water_share]
            ),
            HCA_DISTANCE_COL: rng.exponential(config.hca_distance_mean_m, n),
            PRESSURE_COL: rng.normal(config.pressure_mean_psig, config.pressure_sd_psig, n),
            TEMP_COL: rng.normal(config.temp_mean_c, config.temp_sd_c, n),
            METAL_LOSS_COL: rng.beta(config.metal_loss_beta_a, config.metal_loss_beta_b, n)
            * PERCENT_PER_UNIT,
        }
    )


def compute_failure_logit(features: pd.DataFrame, config: DataConfig) -> pd.Series:
    """Compute the label model's log-odds of corrosion failure for each joint.

    Age, low soil resistivity, CP less negative than the NACE criterion, nearby
    water, poor coating and measured metal loss all raise the log-odds.

    Args:
        features: Output of :func:`draw_joint_features`.
        config: Label-model coefficients.

    Returns:
        Failure log-odds per joint.
    """
    return (
        config.logit_intercept
        + config.age_coef_per_year * features[AGE_COL]
        + config.soil_coef_per_ohm_cm * features[SOIL_COL]
        + config.cp_coef_per_v * (features[CP_COL] - NACE_CP_CRITERION_V)
        + features[NEAR_WATER_COL] * config.near_water_coef
        + features[COATING_COL].map(COATING_DEGRADATION).fillna(0)
        + config.metal_loss_coef_per_pct * features[METAL_LOSS_COL]
    )


def generate_pipeline_corrosion_data(config: DataConfig | None = None) -> pd.DataFrame:
    """Generate synthetic joints with failure labels from the logistic label model.

    Args:
        config: Data settings; defaults reproduce the article's call
            ``generate_pipeline_corrosion_data(n_joints=5000, random_seed=42)``.

    Returns:
        Feature columns plus ``corrosion_fail`` (1 = failure).
    """
    config = config or DataConfig()
    rng = np.random.default_rng(config.seed)
    df = draw_joint_features(rng, config)
    probability = 1 / (1 + np.exp(-compute_failure_logit(df, config)))
    df[TARGET_COL] = (rng.random(config.n_joints) < probability).astype(int)
    return df


def log_data_summary(df: pd.DataFrame) -> None:
    """Log the ranges, failure rate and coating mix, as the article's generator prints them.

    Args:
        df: Output of :func:`generate_pipeline_corrosion_data`.
    """
    logger.info("Generated %d pipeline joints:", len(df))
    logger.info("  Age range: %d - %d years", df[AGE_COL].min(), df[AGE_COL].max())
    logger.info("  Soil resistivity: %.0f - %.0f ohm-cm", df[SOIL_COL].min(), df[SOIL_COL].max())
    logger.info("  CP potential: %.3f - %.3f V", df[CP_COL].min(), df[CP_COL].max())
    logger.info(
        "  ILI metal loss: %.1f%% - %.1f%%", df[METAL_LOSS_COL].min(), df[METAL_LOSS_COL].max()
    )
    logger.info("  Failure rate: %.1f%%", PERCENT_PER_UNIT * df[TARGET_COL].mean())
    logger.info("  Coating distribution:")
    for coating, count in df[COATING_COL].value_counts().items():
        logger.info(
            "    %s: %d joints (%.1f%%)", coating, count, PERCENT_PER_UNIT * count / len(df)
        )


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Split features from the target and name the numeric and categorical columns.

    Args:
        df: Output of :func:`generate_pipeline_corrosion_data`.

    Returns:
        ``(X, y, numeric_cols, categorical_cols)``.
    """
    y = df[TARGET_COL]
    X = df.drop(columns=[TARGET_COL])
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = list(CATEGORICAL_COLS)
    logger.info("Feature preparation:")
    logger.info("  Numeric features (%d): %s", len(numeric_cols), ", ".join(numeric_cols))
    logger.info(
        "  Categorical features (%d): %s", len(categorical_cols), ", ".join(categorical_cols)
    )
    return X, y, numeric_cols, categorical_cols
