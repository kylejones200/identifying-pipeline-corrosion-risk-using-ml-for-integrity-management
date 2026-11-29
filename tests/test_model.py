"""Classifier training, F1-optimal threshold and permutation importance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from corrosion_risk.data import generate_pipeline_corrosion_data, prepare_features
from corrosion_risk.model import (
    analyze_feature_importance,
    find_f1_optimal_threshold,
    train_corrosion_risk_model,
)


@pytest.fixture(scope="module")
def trained(small_data_config, fast_model_config):
    X, y, numeric_cols, categorical_cols = prepare_features(
        generate_pipeline_corrosion_data(small_data_config)
    )
    return train_corrosion_risk_model(X, y, numeric_cols, categorical_cols, fast_model_config)


def test_training_holds_out_a_stratified_quarter(trained, small_data_config):
    assert len(trained.X_test) == small_data_config.n_joints // 4
    assert trained.y_pred_proba.shape == (len(trained.X_test),)
    assert ((trained.y_pred_proba >= 0) & (trained.y_pred_proba <= 1)).all()


def test_model_beats_chance(trained):
    assert trained.metrics["roc_auc"] > 0.7
    assert 0 < trained.metrics["optimal_f1"] <= 1


def test_f1_threshold_on_separable_scores():
    y = pd.Series([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    best = find_f1_optimal_threshold(y, scores, 1e-8)
    assert best["optimal_threshold"] == pytest.approx(0.8)
    assert best["optimal_precision"] == best["optimal_recall"] == best["optimal_f1"] == 1.0


def test_permutation_importance_covers_every_input(trained, fast_model_config):
    importance = analyze_feature_importance(trained, fast_model_config)
    assert set(importance["feature"]) == set(trained.X_test.columns)
    assert importance["importance"].is_monotonic_decreasing
