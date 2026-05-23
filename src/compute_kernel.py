import numpy as np
COAT = [0.0, 0.3, 0.6, 0.9]

def generate_corrosion_features(n_joints=5000, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.uniform(1, 60, n_joints)
    soil = np.clip(rng.normal(3000, 800, n_joints), 200, 8000)
    cp = rng.normal(-0.95, 0.08, n_joints)
    coat = rng.integers(0, 4, n_joints).astype(float)
    water = (rng.random(n_joints) < 0.2).astype(float)
    ili = rng.beta(1.5, 10, n_joints) * 100
    return age, soil, cp, coat, water, ili

def logistic_failure_probability(age, soil, cp, coat, water, ili):
    coat_deg = np.array(COAT)[np.clip(coat.astype(int), 0, 3)]
    logit = 0.04 * age - 0.001 * soil - 4 * (cp + 0.85) + water * 1.0 + coat_deg * 1.5 + 0.025 * ili
    return 1 / (1 + np.exp(-logit))
