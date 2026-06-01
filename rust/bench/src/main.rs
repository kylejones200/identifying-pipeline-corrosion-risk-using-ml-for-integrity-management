use identifying_pipeline_corrosion_risk_using_ml_for_integrity_management_core::{generate_corrosion_features, logistic_failure_probability};
fn main() { for _ in 0..100 { let f=generate_corrosion_features(5000,42); let _=logistic_failure_probability(&f.age_years,&f.soil_resistivity,&f.cp_potential,&f.coating_index,&f.near_water,&f.ili_metal_loss); } }
