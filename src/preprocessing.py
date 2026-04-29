"""
preprocessing.py
----------------
Data preprocessing pipeline: log-transform targets, scale features,
split into train/test partitions, and persist transformers for inference.
"""

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "charge_per_delay_kg",
    "distance_m",
    "burden_m",
    "spacing_m",
    "hole_depth_m",
    "num_holes",
    "stemming_length_m",
    "rock_density_kgm3",
    "scaled_distance",
]

TARGET_PPV   = "PPV_mms"
TARGET_FREQ  = "dominant_frequency_Hz"
TARGET_DUR   = "duration_ms"
ALL_TARGETS  = [TARGET_PPV, TARGET_FREQ, TARGET_DUR]

TEST_SIZE    = 0.20
RANDOM_STATE = 42


def load_dataset(path: str = "data/blast_dataset.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    assert all(c in df.columns for c in FEATURE_COLS + ALL_TARGETS), \
        "Dataset missing required columns."
    return df


def apply_log_transform(df: pd.DataFrame) -> pd.DataFrame:
    """Log-transform skewed targets to improve model linearity."""
    df = df.copy()
    for col in ALL_TARGETS:
        df[f"log_{col}"] = np.log1p(df[col])
    return df


def build_preprocessor(X_train: pd.DataFrame):
    """Fit and return a StandardScaler on training features."""
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


def preprocess(path: str = "data/blast_dataset.csv", save_dir: str = "models"):
    """
    Full preprocessing pipeline.

    Returns
    -------
    X_train, X_test, y_train, y_test (raw PPV),
    X_train_sc, X_test_sc (scaled),
    log_y_train, log_y_test (log-transformed PPV),
    scaler
    """
    os.makedirs(save_dir, exist_ok=True)

    df = load_dataset(path)
    df = apply_log_transform(df)

    X = df[FEATURE_COLS]
    y = df[TARGET_PPV]
    log_y = df[f"log_{TARGET_PPV}"]
    y_multi = df[[f"log_{t}" for t in ALL_TARGETS]]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    _, _, log_y_train, log_y_test = train_test_split(
        X, log_y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    _, _, ym_train, ym_test = train_test_split(
        X, y_multi, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    scaler = build_preprocessor(X_train)
    X_train_sc = scaler.transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    joblib.dump(scaler, os.path.join(save_dir, "scaler.pkl"))
    print(f"Scaler saved. Train: {X_train.shape}, Test: {X_test.shape}")

    return (X_train, X_test, y_train, y_test,
            X_train_sc, X_test_sc,
            log_y_train, log_y_test,
            ym_train, ym_test,
            scaler)


if __name__ == "__main__":
    preprocess()
