"""Shared fixtures: a small synthetic run with enough failures to train on.

The article's label model has no intercept and gives a 0.4% failure rate; a positive
intercept gives the small test samples enough failures for a stratified split.
"""

from __future__ import annotations

import pytest

from corrosion_risk.config import DataConfig, ModelConfig, WorkListConfig

SMALL_N_JOINTS = 800
TEST_INTERCEPT = 9.0  # lifts the failure rate to roughly 15-25% on the article's features


@pytest.fixture(scope="session")
def small_data_config() -> DataConfig:
    return DataConfig(n_joints=SMALL_N_JOINTS, logit_intercept=TEST_INTERCEPT)


@pytest.fixture(scope="session")
def fast_model_config() -> ModelConfig:
    return ModelConfig(max_iter=40, importance_repeats=2)


@pytest.fixture(scope="session")
def small_work_config() -> WorkListConfig:
    return WorkListConfig(budget_joints=20)
