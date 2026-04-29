"""
train_models.py
---------------
Trains all ML models on the preprocessed blast dataset.
Models are trained on log(PPV) to handle the skewed target distribution,
then predictions are inverse-transformed for evaluation.

Models:
    1. Linear Regression
    2. Support Vector Regression (SVR)
    3. Random Forest Regressor
    4. XGBoost Regressor
    5. Multi-Layer Perceptron (MLP)
"""

import os
import numpy as np
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

from src.preprocessing import preprocess

MODEL_DIR = "models"


def get_models():
    return {
        "LinearRegression": LinearRegression(),
        "SVR": SVR(kernel="rbf", C=10, epsilon=0.05, gamma="scale"),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=12,
            min_samples_leaf=3, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0, n_jobs=-1
        ),
        "MLP": MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu", solver="adam",
            learning_rate_init=0.001, max_iter=500,
            early_stopping=True, random_state=42
        ),
    }


def train_all(save_dir: str = MODEL_DIR):
    os.makedirs(save_dir, exist_ok=True)

    (X_train, X_test, y_train, y_test,
     X_train_sc, X_test_sc,
     log_y_train, log_y_test,
     ym_train, ym_test,
     scaler) = preprocess()

    models = get_models()
    trained = {}

    for name, model in models.items():
        # SVR and MLP use scaled input
        if name in ("SVR", "MLP"):
            X_tr, X_te = X_train_sc, X_test_sc
        else:
            X_tr, X_te = X_train.values, X_test.values

        model.fit(X_tr, log_y_train.values)

        path = os.path.join(save_dir, f"{name}.pkl")
        joblib.dump(model, path)
        trained[name] = model
        print(f"  [{name}] trained and saved -> {path}")

    return trained, X_train, X_test, y_train, y_test, X_train_sc, X_test_sc, log_y_test, scaler


if __name__ == "__main__":
    print("Training models...")
    train_all()
    print("All models saved.")
