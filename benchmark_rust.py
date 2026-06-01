#!/usr/bin/env python3
import time, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent; sys.path.insert(0,str(ROOT/"src"))
from compute_kernel import generate_corrosion_features, logistic_failure_probability
def main():
    t0=time.perf_counter()
    for _ in range(100):
        f=generate_corrosion_features(5000,42)
        logistic_failure_probability(*f)
    py_s=time.perf_counter()-t0
    try:
        import identifying_pipeline_corrosion_risk_using_ml_for_integrity_management_rs as rs
    except ImportError:
        print("Build rust extension"); return
    rs_s=rs.bench_kernel_py(5000,42,100)
    print(f"Python {py_s:.3f}s Rust {rs_s:.3f}s")
    pf=generate_corrosion_features(200,42)
    np.testing.assert_allclose(logistic_failure_probability(*pf), rs.logistic_failure_probability_py(*pf), rtol=1e-10)
    print("Correctness: OK")
if __name__=="__main__": main()
