"""
data_generation.py
------------------
Generates a realistic synthetic dataset for blast-induced PPV prediction
using the CMRI (Central Mining Research Institute) empirical formula and
physics-based noise injection.

CMRI Formula:
    PPV = K * (Q^0.5 / D)^n
    where K=200, n=1.6 are site constants for typical Indian hard-rock mines.

Dominant Frequency and Duration are derived from empirical sub-models with
geomechanical coupling.
"""

import numpy as np
import pandas as pd
import os

SEED = 42
N_SAMPLES = 1200

K = 200.0
N_EXP = 1.6


def cmri_ppv(charge_per_delay, distance):
    sd = distance / np.sqrt(charge_per_delay)
    return K * (sd ** -N_EXP)


def dominant_frequency(ppv, distance, rock_density):
    alpha, beta = 55.0, 0.45
    return alpha * ((rock_density / distance) ** beta)


def blast_duration(charge_per_delay, num_holes, hole_depth):
    gamma, delta = 12.0, 0.6
    return gamma * ((num_holes * hole_depth / charge_per_delay) ** delta)


def generate_dataset(n_samples=N_SAMPLES, seed=SEED):
    rng = np.random.default_rng(seed)

    charge_per_delay = rng.uniform(25, 300, n_samples)
    distance         = rng.uniform(30, 800, n_samples)
    burden           = rng.uniform(1.5, 5.0, n_samples)
    spacing          = rng.uniform(2.0, 6.5, n_samples)
    hole_depth       = rng.uniform(3.0, 15.0, n_samples)
    num_holes        = rng.integers(5, 60, n_samples)
    stemming_length  = rng.uniform(0.5, 3.5, n_samples)
    rock_density     = rng.uniform(2400, 3100, n_samples)
    scaled_distance  = distance / np.sqrt(charge_per_delay)

    ppv_clean  = cmri_ppv(charge_per_delay, distance)
    freq_clean = dominant_frequency(ppv_clean, distance, rock_density)
    dur_clean  = blast_duration(charge_per_delay, num_holes, hole_depth)

    noise_ppv  = rng.normal(1.0, 0.12, n_samples)
    noise_freq = rng.normal(1.0, 0.10, n_samples)
    noise_dur  = rng.normal(1.0, 0.08, n_samples)

    ppv       = np.clip(ppv_clean  * noise_ppv,  0.1, None)
    frequency = np.clip(freq_clean * noise_freq, 1.0, None)
    duration  = np.clip(dur_clean  * noise_dur,  5.0, None)

    df = pd.DataFrame({
        "charge_per_delay_kg":   charge_per_delay,
        "distance_m":            distance,
        "burden_m":              burden,
        "spacing_m":             spacing,
        "hole_depth_m":          hole_depth,
        "num_holes":             num_holes,
        "stemming_length_m":     stemming_length,
        "rock_density_kgm3":     rock_density,
        "scaled_distance":       scaled_distance,
        "PPV_mms":               ppv,
        "dominant_frequency_Hz": frequency,
        "duration_ms":           duration,
    })

    for col in ["PPV_mms", "dominant_frequency_Hz", "duration_ms"]:
        df[col] = df[col].clip(upper=df[col].quantile(0.99))

    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_dataset()
    df.to_csv("data/blast_dataset.csv", index=False)
    print(f"Dataset saved: {df.shape[0]} rows x {df.shape[1]} columns")
    print(df.describe().round(2))
