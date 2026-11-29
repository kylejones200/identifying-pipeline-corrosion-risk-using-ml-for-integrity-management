"""Run settings and fixed facts for the corrosion risk example.

Every dataclass default is the value used in the article's code, so
``python -m corrosion_risk`` runs the article's analysis. Units: age in years,
soil resistivity in ohm-cm, CP potential in volts versus a Cu/CuSO4 reference
electrode, distances in metres, pressure in psig, temperature in degrees Celsius,
metal loss in percent of wall thickness, money in US dollars.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Repository layout: this file is src/corrosion_risk/config.py, so the root is two up.
REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_LOG = REPO_ROOT / "output.log"  # copy of every reported line, rewritten each run
DEFAULT_FIGURE_PATH = REPO_ROOT / "figures" / "corrosion_risk_main.png"

# Column names of the joint table.
AGE_COL = "age_years"
SOIL_COL = "soil_resistivity"  # ohm-cm
CP_COL = "cp_potential"  # V vs Cu/CuSO4
COATING_COL = "coating"
NEAR_WATER_COL = "near_water"  # 1 if the joint is near water, else 0
HCA_DISTANCE_COL = "hca_distance_m"  # distance to the nearest High Consequence Area
PRESSURE_COL = "pressure_psig"
TEMP_COL = "temp_c"
METAL_LOSS_COL = "ili_metal_loss"  # percent of wall thickness
TARGET_COL = "corrosion_fail"

# Columns added when the test joints are scored.
RISK_SCORE_COL = "risk_score"
ACTUAL_FAILURE_COL = "actual_failure"
WORK_COST_COL = "work_cost"
RISK_VALUE_COL = "risk_value"
VALUE_PER_DOLLAR_COL = "value_per_dollar"

CATEGORICAL_COLS = (COATING_COL,)

# Coating types in the article's order, with their sampling shares and the logit
# added for coating degradation (FBE best durability, tape wrap poorest).
COATINGS = ("FBE", "PE", "CoalTar", "Tape")
COATING_SHARES = (0.4, 0.3, 0.2, 0.1)
COATING_DEGRADATION = {"FBE": 0.0, "PE": 0.3, "CoalTar": 0.6, "Tape": 0.9}

# NACE SP0169 criterion: CP potentials at or below -0.85 V (Cu/CuSO4) are protective.
NACE_CP_CRITERION_V = -0.85

PERCENT_PER_UNIT = 100.0  # fraction -> percent


@dataclass(frozen=True)
class DataConfig:
    """Synthetic joint-level data and the label model behind the failure flags.

    Attributes:
        n_joints: Number of pipeline joints to simulate.
        seed: Seed for ``numpy.random.default_rng``.
        age_min_years: Smallest joint age, in years (inclusive).
        age_max_years: Upper bound of joint age, in years (exclusive).
        soil_mean_ohm_cm: Mean soil resistivity, in ohm-cm.
        soil_sd_ohm_cm: Standard deviation of soil resistivity, in ohm-cm.
        soil_min_ohm_cm: Lower clip of soil resistivity, in ohm-cm.
        soil_max_ohm_cm: Upper clip of soil resistivity, in ohm-cm.
        cp_mean_v: Mean CP potential, in volts vs Cu/CuSO4.
        cp_sd_v: Standard deviation of CP potential, in volts.
        near_water_share: Fraction of joints near water.
        hca_distance_mean_m: Mean of the exponential distance to a High Consequence Area, in m.
        pressure_mean_psig: Mean operating pressure, in psig.
        pressure_sd_psig: Standard deviation of operating pressure, in psig.
        temp_mean_c: Mean temperature, in degrees Celsius.
        temp_sd_c: Standard deviation of temperature, in degrees Celsius.
        metal_loss_beta_a: First shape parameter of the Beta draw for ILI metal loss.
        metal_loss_beta_b: Second shape parameter of the Beta draw for ILI metal loss.
        logit_intercept: Constant added to the failure logit (the article's code has none).
        age_coef_per_year: Failure logit added per year of age.
        soil_coef_per_ohm_cm: Failure logit added per ohm-cm of soil resistivity.
        cp_coef_per_v: Failure logit added per volt above the NACE criterion.
        near_water_coef: Failure logit added for a joint near water.
        metal_loss_coef_per_pct: Failure logit added per percent of metal loss.
    """

    n_joints: int = 5000
    seed: int = 42
    age_min_years: int = 1
    age_max_years: int = 60
    soil_mean_ohm_cm: float = 3000.0
    soil_sd_ohm_cm: float = 800.0
    soil_min_ohm_cm: float = 200.0
    soil_max_ohm_cm: float = 8000.0
    cp_mean_v: float = -0.95
    cp_sd_v: float = 0.08
    near_water_share: float = 0.2
    hca_distance_mean_m: float = 1500.0
    pressure_mean_psig: float = 800.0
    pressure_sd_psig: float = 60.0
    temp_mean_c: float = 18.0
    temp_sd_c: float = 8.0
    metal_loss_beta_a: float = 1.5
    metal_loss_beta_b: float = 10.0
    logit_intercept: float = 0.0
    age_coef_per_year: float = 0.03
    soil_coef_per_ohm_cm: float = -0.004
    cp_coef_per_v: float = -3.0
    near_water_coef: float = 0.8
    metal_loss_coef_per_pct: float = 0.02


@dataclass(frozen=True)
class ModelConfig:
    """Train/test split, gradient boosting and importance settings.

    Attributes:
        test_size: Fraction of joints held out for testing (stratified).
        split_seed: ``random_state`` for ``train_test_split``.
        max_depth: Maximum tree depth of ``HistGradientBoostingClassifier``.
        learning_rate: Boosting learning rate.
        max_iter: Number of boosting iterations.
        model_seed: ``random_state`` of the classifier.
        importance_repeats: Shuffles per feature for permutation importance.
        importance_seed: ``random_state`` for permutation importance.
        importance_scoring: Score whose drop measures a feature's importance.
        f1_denominator_floor: Smallest precision + recall used when computing F1,
            so thresholds with zero precision and recall give F1 = 0.
    """

    test_size: float = 0.25
    split_seed: int = 42
    max_depth: int = 4
    learning_rate: float = 0.08
    max_iter: int = 400
    model_seed: int = 42
    importance_repeats: int = 10
    importance_seed: int = 42
    importance_scoring: str = "roc_auc"
    f1_denominator_floor: float = 1e-8


@dataclass(frozen=True)
class WorkListConfig:
    """Cost model and inspection budget for the prioritized work list.

    Attributes:
        budget_joints: Number of joints the inspection budget covers.
        base_cost_usd: Inspection, excavation and basic repair cost per joint, in USD.
        hca_scale_points: HCA cost points for a joint at zero distance from an HCA.
        hca_distance_per_point_m: Metres of HCA distance that remove one cost point.
        cost_per_hca_point_usd: Dollars added per HCA cost point.
        consequence_usd: Consequence of one failure, in USD (risk value = score x this).
        random_seed: ``random_state`` of the random-sampling baseline.
        top_joints_logged: Number of work-list joints described in the log.
    """

    budget_joints: int = 50
    base_cost_usd: float = 15000.0
    hca_scale_points: float = 100.0
    hca_distance_per_point_m: float = 20.0
    cost_per_hca_point_usd: float = 100.0
    consequence_usd: float = 100000.0
    random_seed: int = 42
    top_joints_logged: int = 10


@dataclass(frozen=True)
class AnalysisConfig:
    """All settings for one end-to-end run.

    Attributes:
        data: Synthetic data settings.
        model: Model and evaluation settings.
        work_list: Work-list cost model and budget.
    """

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    work_list: WorkListConfig = field(default_factory=WorkListConfig)
