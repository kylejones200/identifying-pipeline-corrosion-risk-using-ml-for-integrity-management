//! Synthetic corrosion features and logistic failure probability.

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 33) as u32
    }

    fn uniform(&mut self) -> f64 {
        self.next_u32() as f64 / u32::MAX as f64
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

const COATING_DEGRADATION: [f64; 4] = [0.0, 0.3, 0.6, 0.9];

#[derive(Debug, Clone, PartialEq)]
pub struct CorrosionFeatures {
    pub age_years: Vec<f64>,
    pub soil_resistivity: Vec<f64>,
    pub cp_potential: Vec<f64>,
    pub coating_index: Vec<f64>,
    pub near_water: Vec<f64>,
    pub ili_metal_loss: Vec<f64>,
}

pub fn generate_corrosion_features(n_joints: usize, seed: u64) -> CorrosionFeatures {
    let mut rng = Lcg::new(seed);
    let mut age_years = Vec::with_capacity(n_joints);
    let mut soil_resistivity = Vec::with_capacity(n_joints);
    let mut cp_potential = Vec::with_capacity(n_joints);
    let mut coating_index = Vec::with_capacity(n_joints);
    let mut near_water = Vec::with_capacity(n_joints);
    let mut ili_metal_loss = Vec::with_capacity(n_joints);

    for _ in 0..n_joints {
        age_years.push(1.0 + rng.uniform() * 59.0);
        soil_resistivity.push((3000.0 + rng.normal() * 800.0).clamp(200.0, 8000.0));
        cp_potential.push(-0.95 + rng.normal() * 0.08);
        let coat = if rng.uniform() < 0.4 {
            0.0
        } else if rng.uniform() < 0.75 {
            1.0
        } else if rng.uniform() < 0.67 {
            2.0
        } else {
            3.0
        };
        coating_index.push(coat);
        near_water.push(if rng.uniform() < 0.2 { 1.0 } else { 0.0 });
        let a = rng.uniform().powf(1.0 / 1.5);
        let b = rng.uniform().powf(1.0 / 10.0);
        ili_metal_loss.push(a / (a + b).max(1e-9) * 100.0);
    }

    CorrosionFeatures {
        age_years,
        soil_resistivity,
        cp_potential,
        coating_index,
        near_water,
        ili_metal_loss,
    }
}

pub fn logistic_failure_probability(
    age_years: &[f64],
    soil_resistivity: &[f64],
    cp_potential: &[f64],
    coating_index: &[f64],
    near_water: &[f64],
    ili_metal_loss: &[f64],
) -> Vec<f64> {
    let n = age_years.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let coat_idx = coating_index[i].round() as usize;
        let coat_deg = COATING_DEGRADATION
            .get(coat_idx.min(COATING_DEGRADATION.len() - 1))
            .copied()
            .unwrap_or(0.0);
        let logit = 0.04 * age_years[i]
            + -0.001 * soil_resistivity[i]
            + -4.0 * (cp_potential[i] + 0.85)
            + near_water[i] * 1.0
            + coat_deg * 1.5
            + 0.025 * ili_metal_loss[i];
        out.push(1.0 / (1.0 + (-logit).exp()));
    }
    out
}
