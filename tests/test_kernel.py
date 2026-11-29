"""NumPy reference kernel for the Rust port."""

from __future__ import annotations

import numpy as np
import pytest

from corrosion_risk.kernel import generate_corrosion_features, logistic_failure_probability


def test_kernel_shapes_and_probability_range():
    features = generate_corrosion_features(500, 42)
    assert all(f.shape == (500,) for f in features)
    probability = logistic_failure_probability(*features)
    assert ((probability > 0) & (probability < 1)).all()


def test_kernel_probability_hand_value():
    one = [np.array([v]) for v in (40.0, 1000.0, -0.75, 3.0, 1.0, 50.0)]
    # 0.04*40 - 0.001*1000 - 4*(0.10) + 1.0 + 0.9*1.5 + 0.025*50 = 3.8 (rust/core coefficients)
    assert logistic_failure_probability(*one)[0] == pytest.approx(1 / (1 + np.exp(-3.8)))
