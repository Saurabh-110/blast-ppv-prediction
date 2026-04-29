"""
utils.py
--------
Shared utility functions used across the pipeline and Streamlit app.
"""

import os
import io
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from typing import Dict, Any

from src.preprocessing import FEATURE_COLS
from src.recommendation_engine import classify_risk, DGMS_SAFE, DGMS_CAUTION, DGMS_DAMAGE

MODEL_DIR = "models"

# DGMS colour mapping for UI
RISK_COLOURS = {
    "SAFE":     "#00c853",
    "CAUTION":  "#ffd600",
    "DANGER":   "#ff6d00",
    "CRITICAL": "#d50000",
}

RISK_EMOJI = {
    "SAFE":     "✅",
    "CAUTION":  "⚠️",
    "DANGER":   "🔶",
    "CRITICAL": "🚨",
}


def load_model(name: str):
    return joblib.load(os.path.join(MODEL_DIR, f"{name}.pkl"))


def load_scaler():
    return joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))


def predict_ppv(inputs: dict, model_name: str = "XGBoost") -> float:
    """
    Single-point PPV prediction.

    Returns
    -------
    PPV in mm/s (float)
    """
    X = np.array([[inputs[c] for c in FEATURE_COLS]])
    model = load_model(model_name)

    if model_name in ("SVR", "MLP"):
        scaler = load_scaler()
        X = scaler.transform(X)

    log_pred = model.predict(X)[0]
    return float(np.expm1(log_pred))


def cmri_ppv_formula(charge_per_delay: float, distance: float,
                     K: float = 200.0, n: float = 1.6) -> float:
    """Reference CMRI PPV for comparison."""
    sd = distance / np.sqrt(charge_per_delay)
    return K * (sd ** -n)


def generate_report(inputs: dict, prediction: float,
                    uncertainty: dict, recommendation) -> str:
    """
    Generate a structured plain-text report for the blast scenario.
    """
    risk  = classify_risk(prediction)
    emoji = RISK_EMOJI[risk]
    ts    = datetime.now().strftime("%d %B %Y, %H:%M")

    lines = [
        "=" * 64,
        "  BLAST VIBRATION ASSESSMENT REPORT",
        f"  Generated: {ts}",
        "=" * 64,
        "",
        "1. BLAST PARAMETERS",
        "-" * 40,
        f"   Charge per Delay        : {inputs.get('charge_per_delay_kg', 'N/A'):>8.1f} kg",
        f"   Distance                : {inputs.get('distance_m', 'N/A'):>8.1f} m",
        f"   Scaled Distance         : {inputs.get('scaled_distance', 'N/A'):>8.2f} m/kg\u00b9\u00b2",
        f"   Burden                  : {inputs.get('burden_m', 'N/A'):>8.2f} m",
        f"   Spacing                 : {inputs.get('spacing_m', 'N/A'):>8.2f} m",
        f"   Hole Depth              : {inputs.get('hole_depth_m', 'N/A'):>8.2f} m",
        f"   Number of Holes         : {inputs.get('num_holes', 'N/A'):>8}",
        f"   Stemming Length         : {inputs.get('stemming_length_m', 'N/A'):>8.2f} m",
        f"   Rock Density            : {inputs.get('rock_density_kgm3', 'N/A'):>8.0f} kg/m\u00b3",
        "",
        "2. PREDICTION RESULTS",
        "-" * 40,
        f"   Predicted PPV           : {prediction:>8.3f} mm/s",
        f"   95% Confidence Interval : [{uncertainty.get('lower_95', 0):.3f}, {uncertainty.get('upper_95', 0):.3f}] mm/s",
        f"   Standard Deviation      : {uncertainty.get('std_dev', 0):.3f} mm/s",
        "",
        "3. COMPLIANCE STATUS",
        "-" * 40,
        f"   Risk Classification     : {emoji} {risk}",
        f"   DGMS Safe Limit (PPV)   : {DGMS_SAFE} mm/s",
        f"   Compliant               : {'YES' if prediction < DGMS_SAFE else 'NO'}",
        "",
        "4. RECOMMENDATIONS",
        "-" * 40,
    ]

    for i, rec in enumerate(recommendation.recommendations, 1):
        lines.append(f"   {i}. {rec}")

    lines += [
        "",
        f"   Priority Action: {recommendation.priority_action}",
        f"   Expected PPV After Mitigation: {recommendation.expected_ppv_after:.3f} mm/s",
        "",
        "=" * 64,
        "  END OF REPORT",
        "=" * 64,
    ]

    return "\n".join(lines)


def validate_upload(df: pd.DataFrame) -> tuple[bool, str]:
    """Validate user-uploaded dataset has required feature columns."""
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        return False, f"Missing columns: {', '.join(missing)}"
    if df.shape[0] < 10:
        return False, "Dataset must have at least 10 rows."
    return True, "OK"


def batch_predict(df: pd.DataFrame, model_name: str = "XGBoost") -> pd.DataFrame:
    """Run batch PPV prediction on an uploaded DataFrame."""
    X = df[FEATURE_COLS].values
    model = load_model(model_name)

    if model_name in ("SVR", "MLP"):
        scaler = load_scaler()
        X = scaler.transform(X)

    log_preds = model.predict(X)
    preds     = np.expm1(log_preds)

    result = df[FEATURE_COLS].copy()
    result["predicted_PPV_mms"] = preds.round(4)
    result["risk_level"] = result["predicted_PPV_mms"].apply(classify_risk)
    return result
