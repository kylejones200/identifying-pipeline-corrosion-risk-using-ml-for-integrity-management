use identifying_pipeline_corrosion_risk_using_ml_for_integrity_management_core::{generate_corrosion_features, logistic_failure_probability};
use numpy::{PyArray1, PyReadonlyArray1, IntoPyArray};
use pyo3::prelude::*;

#[pyfunction]
#[pyo3(signature = (n_joints, seed=42))]
fn generate_corrosion_features_py<'py>(py: Python<'py>, n_joints: usize, seed: u64) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let f = generate_corrosion_features(n_joints, seed);
    Ok((f.age_years.into_pyarray(py), f.soil_resistivity.into_pyarray(py), f.cp_potential.into_pyarray(py),
        f.coating_index.into_pyarray(py), f.near_water.into_pyarray(py), f.ili_metal_loss.into_pyarray(py)))
}

#[pyfunction]
fn logistic_failure_probability_py<'py>(py: Python<'py>, age: PyReadonlyArray1<f64>, soil: PyReadonlyArray1<f64>, cp: PyReadonlyArray1<f64>, coat: PyReadonlyArray1<f64>, water: PyReadonlyArray1<f64>, ili: PyReadonlyArray1<f64>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(logistic_failure_probability(age.as_slice()?, soil.as_slice()?, cp.as_slice()?, coat.as_slice()?, water.as_slice()?, ili.as_slice()?).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (n_joints=5000, seed=42, iterations=100))]
fn bench_kernel_py(n_joints: usize, seed: u64, iterations: usize) -> PyResult<f64> {
    let start = std::time::Instant::now();
    for _ in 0..iterations {
        let f = generate_corrosion_features(n_joints, seed);
        let _ = logistic_failure_probability(&f.age_years, &f.soil_resistivity, &f.cp_potential, &f.coating_index, &f.near_water, &f.ili_metal_loss);
    }
    Ok(start.elapsed().as_secs_f64())
}

#[pymodule]
fn identifying_pipeline_corrosion_risk_using_ml_for_integrity_management_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(generate_corrosion_features_py, m)?)?;
    m.add_function(wrap_pyfunction!(logistic_failure_probability_py, m)?)?;
    m.add_function(wrap_pyfunction!(bench_kernel_py, m)?)?;
    Ok(())
}
