"""
evaluate.py
-----------
Comprehensive model evaluation: metrics, comparison table, actual vs. predicted
plots, and residual analysis. All outputs saved to results/ and figures/.
"""

import os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from src.preprocessing import preprocess

RESULTS_DIR = "results"
FIGURES_DIR = "figures"
MODEL_DIR   = "models"

MODELS_USING_SCALED = {"SVR", "MLP"}


def mape(y_true, y_pred):
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def load_trained_models(model_dir=MODEL_DIR):
    names = ["LinearRegression", "SVR", "RandomForest", "XGBoost", "MLP"]
    return {n: joblib.load(os.path.join(model_dir, f"{n}.pkl")) for n in names}


def evaluate_models():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    (X_train, X_test, y_train, y_test,
     X_train_sc, X_test_sc,
     log_y_train, log_y_test,
     ym_train, ym_test,
     scaler) = preprocess()

    models = load_trained_models()
    records = []
    predictions = {}

    for name, model in models.items():
        X_te = X_test_sc if name in MODELS_USING_SCALED else X_test.values
        log_pred = model.predict(X_te)
        y_pred   = np.expm1(log_pred)
        y_true   = y_test.values

        r2   = r2_score(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae  = mean_absolute_error(y_true, y_pred)
        mp   = mape(y_true, y_pred)

        records.append({
            "Model": name, "R²": round(r2, 4),
            "RMSE (mm/s)": round(rmse, 4),
            "MAE (mm/s)": round(mae, 4),
            "MAPE (%)": round(mp, 2),
        })
        predictions[name] = y_pred

    metrics_df = pd.DataFrame(records).sort_values("R²", ascending=False)
    metrics_df.to_csv(os.path.join(RESULTS_DIR, "model_metrics.csv"), index=False)
    print("\nModel Comparison:\n")
    print(metrics_df.to_string(index=False))

    _plot_actual_vs_predicted(y_test.values, predictions)
    _plot_residuals(y_test.values, predictions)

    return metrics_df, predictions, y_test.values


def _plot_actual_vs_predicted(y_true, predictions):
    names = list(predictions.keys())
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, name in enumerate(names):
        ax = axes[i]
        y_pred = predictions[name]
        ax.scatter(y_true, y_pred, alpha=0.45, s=18, color="#1e90ff", edgecolors="none")
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        ax.plot(lims, lims, "r--", linewidth=1.4, label="Perfect fit")
        r2 = r2_score(y_true, y_pred)
        ax.set_title(f"{name}  (R²={r2:.3f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Actual PPV (mm/s)", fontsize=9)
        ax.set_ylabel("Predicted PPV (mm/s)", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_visible(False)
    fig.suptitle("Actual vs Predicted PPV — All Models", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "actual_vs_predicted.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def _plot_residuals(y_true, predictions):
    names = list(predictions.keys())
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, name in enumerate(names):
        ax = axes[i]
        residuals = y_true - predictions[name]
        ax.scatter(predictions[name], residuals, alpha=0.45, s=18,
                   color="#ff6b6b", edgecolors="none")
        ax.axhline(0, color="black", linewidth=1.2, linestyle="--")
        ax.set_title(f"{name} — Residual Plot", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted PPV (mm/s)", fontsize=9)
        ax.set_ylabel("Residual (mm/s)", fontsize=9)
        ax.grid(True, alpha=0.3)

    axes[-1].set_visible(False)
    fig.suptitle("Residual Analysis — All Models", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "residual_analysis.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


if __name__ == "__main__":
    evaluate_models()
