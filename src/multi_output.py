"""
multi_output.py
---------------
Multi-output regression model predicting PPV, Dominant Frequency, and
Blast Duration simultaneously using XGBoost with MultiOutputRegressor.
"""

import os
import numpy as np
import joblib
import pandas as pd
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

from src.preprocessing import preprocess, FEATURE_COLS, ALL_TARGETS

MODEL_DIR = "models"


def train_multi_output(save_dir=MODEL_DIR):
    os.makedirs(save_dir, exist_ok=True)

    (X_train, X_test, y_train, y_test,
     X_train_sc, X_test_sc,
     log_y_train, log_y_test,
     ym_train, ym_test,
     scaler) = preprocess()

    base = XGBRegressor(
        n_estimators=250, learning_rate=0.06, max_depth=6,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbosity=0, n_jobs=-1
    )
    model = MultiOutputRegressor(base, n_jobs=-1)
    model.fit(X_train.values, ym_train.values)

    path = os.path.join(save_dir, "MultiOutput.pkl")
    joblib.dump(model, path)
    print(f"Multi-output model saved -> {path}")

    log_preds = model.predict(X_test.values)
    preds     = np.expm1(log_preds)

    result_df = pd.DataFrame(preds, columns=ALL_TARGETS)
    result_df.to_csv(os.path.join("results", "multi_output_predictions.csv"), index=False)
    print(f"Multi-output predictions saved.")

    return model


def predict_multi(inputs: dict, model=None, scaler=None):
    """
    Predict PPV, frequency, and duration for a single blast scenario.

    Parameters
    ----------
    inputs : dict of feature values (same keys as FEATURE_COLS)

    Returns
    -------
    dict: {ppv, frequency, duration}
    """
    if model is None:
        model = joblib.load(os.path.join(MODEL_DIR, "MultiOutput.pkl"))

    row = np.array([[inputs[c] for c in FEATURE_COLS]])
    log_pred = model.predict(row)[0]
    pred     = np.expm1(log_pred)

    return {
        "PPV_mms":               round(float(pred[0]), 4),
        "dominant_frequency_Hz": round(float(pred[1]), 4),
        "duration_ms":           round(float(pred[2]), 4),
    }


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    train_multi_output()
