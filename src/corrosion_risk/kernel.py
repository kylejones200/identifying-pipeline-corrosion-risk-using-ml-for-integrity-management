"""NumPy reference for the Rust port in ``rust/`` (feature draw + logistic failure probability).

``benchmark_rust.py`` times this kernel against the PyO3 build and checks that both give the
same probabilities. The coefficients below are the ones the Rust crate uses; they are not the
article's label model (that lives in :mod:`corrosion_risk.data` and :class:`DataConfig`).
"""

from __future__ import annotations

import numpy as np

# Coating degradation by coating index 0..3 (FBE, PE, CoalTar, Tape), as in rust/core.
KERNEL_COATING_DEGRADATION = np.array([0.0, 0.3, 0.6, 0.9])
KERNEL_COATING_WEIGHT = 1.5  # logit per unit of coating degradation
KERNEL_AGE_COEF_PER_YEAR = 0.04
KERNEL_SOIL_COEF_PER_OHM_CM = -0.001
KERNEL_CP_COEF_PER_V = -4.0
KERNEL_NEAR_WATER_COEF = 1.0
KERNEL_METAL_LOSS_COEF_PER_PCT = 0.025
KERNEL_CP_CRITERION_V = -0.85  # NACE SP0169, V vs Cu/CuSO4

# Feature distributions (same meaning as DataConfig; age is continuous here).
AGE_RANGE_YEARS = (1.0, 60.0)
SOIL_MEAN_OHM_CM, SOIL_SD_OHM_CM = 3000.0, 800.0
SOIL_CLIP_OHM_CM = (200.0, 8000.0)
CP_MEAN_V, CP_SD_V = -0.95, 0.08
N_COATINGS = 4
NEAR_WATER_SHARE = 0.2
METAL_LOSS_BETA = (1.5, 10.0)
PERCENT_PER_UNIT = 100.0


def generate_corrosion_features(n_joints: int = 5000, seed: int = 42) -> tuple[np.ndarray, ...]:
    """Draw the six kernel inputs.

    Args:
        n_joints: Number of joints.
        seed: Seed for ``numpy.random.default_rng``.

    Returns:
        ``(age_years, soil_ohm_cm, cp_v, coating_index, near_water, metal_loss_pct)``.
    """
    rng = np.random.default_rng(seed)
    age = rng.uniform(*AGE_RANGE_YEARS, n_joints)
    soil = np.clip(rng.normal(SOIL_MEAN_OHM_CM, SOIL_SD_OHM_CM, n_joints), *SOIL_CLIP_OHM_CM)
    cp = rng.normal(CP_MEAN_V, CP_SD_V, n_joints)
    coat = rng.integers(0, N_COATINGS, n_joints).astype(float)
    water = (rng.random(n_joints) < NEAR_WATER_SHARE).astype(float)
    ili = rng.beta(*METAL_LOSS_BETA, n_joints) * PERCENT_PER_UNIT
    return age, soil, cp, coat, water, ili


def logistic_failure_probability(
    age: np.ndarray,
    soil: np.ndarray,
    cp: np.ndarray,
    coat: np.ndarray,
    water: np.ndarray,
    ili: np.ndarray,
) -> np.ndarray:
    """Failure probability from the kernel's logistic model.

    Args:
        age: Age in years.
        soil: Soil resistivity in ohm-cm.
        cp: CP potential in V vs Cu/CuSO4.
        coat: Coating index 0..3.
        water: 1.0 near water, else 0.0.
        ili: ILI metal loss in percent.

    Returns:
        Probability per joint.
    """
    coat_deg = KERNEL_COATING_DEGRADATION[np.clip(coat.astype(int), 0, N_COATINGS - 1)]
    logit = (
        KERNEL_AGE_COEF_PER_YEAR * age
        + KERNEL_SOIL_COEF_PER_OHM_CM * soil
        + KERNEL_CP_COEF_PER_V * (cp - KERNEL_CP_CRITERION_V)
        + water * KERNEL_NEAR_WATER_COEF
        + coat_deg * KERNEL_COATING_WEIGHT
        + KERNEL_METAL_LOSS_COEF_PER_PCT * ili
    )
    return 1 / (1 + np.exp(-logit))
