"""Synthetic data generator and label model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from corrosion_risk.config import COATINGS, TARGET_COL, DataConfig
from corrosion_risk.data import (
    compute_failure_logit,
    generate_pipeline_corrosion_data,
    prepare_features,
)


def test_generator_is_deterministic_and_has_article_columns():
    config = DataConfig(n_joints=300)
    first = generate_pipeline_corrosion_data(config)
    pd.testing.assert_frame_equal(first, generate_pipeline_corrosion_data(config))
    assert list(first.columns) == [
        "age_years",
        "soil_resistivity",
        "cp_potential",
        "coating",
        "near_water",
        "hca_distance_m",
        "pressure_psig",
        "temp_c",
        "ili_metal_loss",
        TARGET_COL,
    ]
    assert len(first) == 300


def test_generator_respects_ranges():
    df = generate_pipeline_corrosion_data(DataConfig(n_joints=2000))
    assert df["age_years"].between(1, 59).all()
    assert df["soil_resistivity"].between(200, 8000).all()
    assert df["ili_metal_loss"].between(0, 100).all()
    assert set(df["coating"]) <= set(COATINGS)
    assert set(df["near_water"]) <= {0, 1}
    assert set(df[TARGET_COL]) <= {0, 1}


def test_failure_logit_matches_hand_calculation():
    row = pd.DataFrame(
        {
            "age_years": [40],
            "soil_resistivity": [1000.0],
            "cp_potential": [-0.75],
            "coating": ["Tape"],
            "near_water": [1],
            "ili_metal_loss": [50.0],
        }
    )
    # 0.03*40 - 0.004*1000 - 3.0*(-0.75 + 0.85) + 0.8 + 0.9 + 0.02*50 (article coefficients)
    expected = 1.2 - 4.0 - 0.3 + 0.8 + 0.9 + 1.0
    assert compute_failure_logit(row, DataConfig())[0] == pytest.approx(expected)
    shifted = compute_failure_logit(row, DataConfig(logit_intercept=2.0))[0]
    assert shifted == pytest.approx(expected + 2.0)


def test_intercept_raises_failure_rate():
    base = generate_pipeline_corrosion_data(DataConfig(n_joints=2000))[TARGET_COL].mean()
    lifted = generate_pipeline_corrosion_data(DataConfig(n_joints=2000, logit_intercept=9.0))
    assert lifted[TARGET_COL].mean() > base


def test_prepare_features_splits_numeric_and_categorical(small_data_config):
    X, y, numeric_cols, categorical_cols = prepare_features(
        generate_pipeline_corrosion_data(small_data_config)
    )
    assert TARGET_COL not in X.columns
    assert len(numeric_cols) == 8
    assert categorical_cols == ["coating"]
    assert np.issubdtype(y.dtype, np.integer)
