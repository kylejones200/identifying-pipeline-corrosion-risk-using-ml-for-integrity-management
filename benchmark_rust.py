#!/usr/bin/env python3
"""Time the NumPy kernel against the Rust (PyO3) build and check they agree.

Build the extension first: ``maturin develop --release -m rust/py/Cargo.toml``.
"""

from __future__ import annotations

import logging
import sys
import time

import numpy as np

from corrosion_risk.kernel import generate_corrosion_features, logistic_failure_probability

N_JOINTS = 5000
SEED = 42
ITERATIONS = 100
CHECK_JOINTS = 200
RELATIVE_TOLERANCE = 1e-10
RUST_MODULE = "identifying_pipeline_corrosion_risk_using_ml_for_integrity_management_rs"

logger = logging.getLogger(__name__)


def time_python_kernel(n_joints: int, seed: int, iterations: int) -> float:
    """Seconds for ``iterations`` draws + probability evaluations in NumPy."""
    start = time.perf_counter()
    for _ in range(iterations):
        logistic_failure_probability(*generate_corrosion_features(n_joints, seed))
    return time.perf_counter() - start


def main() -> int:
    """Run the benchmark; return 1 when the Rust extension is not built."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    python_s = time_python_kernel(N_JOINTS, SEED, ITERATIONS)
    try:
        rs = __import__(RUST_MODULE)
    except ImportError:
        logger.info("Python %.3fs; build the Rust extension to compare", python_s)
        return 1
    rust_s = rs.bench_kernel_py(N_JOINTS, SEED, ITERATIONS)
    logger.info("Python %.3fs Rust %.3fs", python_s, rust_s)
    features = generate_corrosion_features(CHECK_JOINTS, SEED)
    np.testing.assert_allclose(
        logistic_failure_probability(*features),
        rs.logistic_failure_probability_py(*features),
        rtol=RELATIVE_TOLERANCE,
    )
    logger.info("Correctness: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
