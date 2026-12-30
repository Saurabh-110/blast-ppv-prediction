"""Illustrative spread around PPV estimates, without calibrated coverage."""

import numpy as np

from src.preprocessing import FEATURE_COLS
from src.utils import load_model, predict_rows


def predict_with_uncertainty(inputs: dict, model_name: str = "XGBoost"):
    """Keep the same point estimate as evaluation, batch and single predictions."""
    row = np.array([[inputs[c] for c in FEATURE_COLS]])
    model = load_model(model_name)
    mean = float(predict_rows(row, model_name, model=model)[0])
    if model_name == "RandomForest":
        # Invert individual tree outputs only for dispersion. The forest
        # averages in log space before its prediction is converted to mm/s.
        trees = [tree.predict(row)[0] for tree in model.estimators_]
        std = float(np.std(np.expm1(trees)))
    else:
        std = 0.10 * mean  # Illustrative assumption for non-forest models.
    return {
        "prediction": round(mean, 4),
        "lower_95": round(max(0.0, mean - 1.96 * std), 4),
        "upper_95": round(mean + 1.96 * std, 4),
        "std_dev": round(std, 4),
    }


if __name__ == "__main__":
    sample = {
        "charge_per_delay_kg": 120,
        "distance_m": 200,
        "burden_m": 3.2,
        "spacing_m": 4.0,
        "hole_depth_m": 8.0,
        "num_holes": 20,
        "stemming_length_m": 1.8,
        "rock_density_kgm3": 2700,
        "scaled_distance": 200 / (120 ** 0.5),
    }
    for mn in ["XGBoost", "RandomForest", "SVR"]:
        r = predict_with_uncertainty(sample, mn)
        print(f"{mn}: {r['prediction']:.3f} mm/s  "
              f"[{r['lower_95']:.3f}, {r['upper_95']:.3f}]")
