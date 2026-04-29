"""
shap_analysis.py
----------------
SHAP (SHapley Additive exPlanations) feature importance analysis for the
XGBoost model. Generates summary plots and returns importances for the
Streamlit dashboard.
"""

import os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from src.preprocessing import preprocess, FEATURE_COLS

FIGURES_DIR = "figures"
MODEL_DIR   = "models"


def run_shap_analysis(save_dir=FIGURES_DIR):
    os.makedirs(save_dir, exist_ok=True)

    (X_train, X_test, y_train, y_test,
     X_train_sc, X_test_sc,
     log_y_train, log_y_test,
     ym_train, ym_test,
     scaler) = preprocess()

    model = joblib.load(os.path.join(MODEL_DIR, "XGBoost.pkl"))
    X_te  = pd.DataFrame(X_test.values, columns=FEATURE_COLS)

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_te)

    # Summary bar plot
    fig, ax = plt.subplots(figsize=(9, 5))
    shap.summary_plot(shap_values, X_te, plot_type="bar",
                      show=False, max_display=9)
    plt.title("SHAP Feature Importance — XGBoost", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(save_dir, "shap_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")

    # Beeswarm plot
    fig, ax = plt.subplots(figsize=(9, 5))
    shap.summary_plot(shap_values, X_te, show=False, max_display=9)
    plt.title("SHAP Beeswarm — XGBoost", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path2 = os.path.join(save_dir, "shap_beeswarm.png")
    plt.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path2}")

    mean_abs = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        "Feature": FEATURE_COLS,
        "Mean |SHAP|": mean_abs
    }).sort_values("Mean |SHAP|", ascending=False)

    importance_df.to_csv(os.path.join("results", "shap_importance.csv"), index=False)
    return importance_df, shap_values, X_te


def get_shap_importances():
    """Return SHAP importance dict for dashboard use (no plot generation)."""
    (X_train, X_test, y_train, y_test,
     X_train_sc, X_test_sc,
     log_y_train, log_y_test,
     ym_train, ym_test,
     scaler) = preprocess()

    model = joblib.load(os.path.join(MODEL_DIR, "XGBoost.pkl"))
    X_te  = pd.DataFrame(X_test.values, columns=FEATURE_COLS)

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_te)
    mean_abs    = np.abs(shap_values).mean(axis=0)

    return dict(zip(FEATURE_COLS, mean_abs)), shap_values, X_te


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    run_shap_analysis()
