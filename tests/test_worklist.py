"""Work-list cost model, ranking and strategy comparison on a hand-built table."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from corrosion_risk.config import WorkListConfig
from corrosion_risk.worklist import (
    analyze_business_value,
    compute_lift_pct,
    create_work_list,
    score_test_joints,
)


@pytest.fixture()
def scored():
    X = pd.DataFrame(
        {
            "age_years": [10, 50, 30, 40],
            "soil_resistivity": [3000.0, 1500.0, 2500.0, 2000.0],
            "cp_potential": [-0.95, -0.80, -0.90, -0.85],
            "coating": ["FBE", "Tape", "PE", "CoalTar"],
            "hca_distance_m": [0.0, 2000.0, 1000.0, 3000.0],
            "ili_metal_loss": [5.0, 40.0, 10.0, 60.0],
        }
    )
    y = pd.Series([0, 1, 0, 1])
    proba = np.array([0.10, 0.90, 0.20, 0.50])
    return score_test_joints(X, y, proba, WorkListConfig(budget_joints=2))


def test_work_cost_falls_with_hca_distance(scored):
    # 15000 + 100 * max(0, 100 - d / 20): d = 0 -> 25000, 1000 -> 20000, >= 2000 -> 15000
    assert scored["work_cost"].tolist() == [25000.0, 15000.0, 20000.0, 15000.0]
    assert scored["risk_value"].tolist() == pytest.approx([10000, 90000, 20000, 50000])
    assert scored["value_per_dollar"].iloc[1] == pytest.approx(6.0)


def test_work_list_takes_highest_value_per_dollar(scored):
    work_list = create_work_list(scored, WorkListConfig(budget_joints=2))
    assert work_list.index.tolist() == [1, 3]


def test_business_value_compares_strategies(scored):
    config = WorkListConfig(budget_joints=2)
    results = analyze_business_value(create_work_list(scored, config), scored, config)
    assert results["ML Model (Value/Cost)"]["captured"] == 2
    assert results["ILI Metal Loss Sort"]["captured"] == 2  # metal loss 60 and 40
    assert results["Age-Based Sort"]["captured"] == 2  # ages 50 and 40
    assert results["value"]["additional_failures"] == 0
    assert results["value"]["roi"] == 0.0


def test_lift_is_zero_against_an_empty_baseline():
    assert compute_lift_pct(3, 0) == 0.0
    assert compute_lift_pct(78, 54) == pytest.approx(44.444, abs=1e-3)  # article: +44.4%
