# BlastIQ — ML-Based Prediction of Blast-Induced Peak Particle Velocity (PPV)

## Overview

BlastIQ is a production-grade decision-support system for mining engineers, designed to predict blast-induced ground vibration (Peak Particle Velocity) and assess structural safety compliance in accordance with DGMS (Directorate General of Mines Safety, India) standards. The system integrates physics-based modelling (CMRI empirical formula), multiple machine learning models, uncertainty quantification, and an adaptive retraining capability within a professional Streamlit dashboard.

---

## Features

- Physics-informed synthetic dataset using CMRI formula with realistic noise
- Five ML models: Linear Regression, SVR, Random Forest, XGBoost, MLP
- Multi-output prediction: PPV + Dominant Frequency + Blast Duration
- Prediction confidence intervals using Random Forest tree variance
- Rule-based and physics-aware recommendation engine
- Scenario simulator for real-time parameter comparison
- SHAP-based feature importance and local sensitivity analysis
- Batch dataset upload with risk classification
- Adaptive retraining on field-measured data
- Automated structured report generation (TXT + JSON)
- Professional dark/light mode Streamlit dashboard

---

## Repository Structure

```
blast_ppv_prediction/
├── app.py                  # Streamlit dashboard (8 tabs)
├── run_all.py              # Master pipeline script
├── requirements.txt
├── README.md
├── src/
│   ├── data_generation.py  # Physics-based dataset generation
│   ├── preprocessing.py    # Feature engineering, scaling, splitting
│   ├── train_models.py     # All ML model training
│   ├── evaluate.py         # Metrics, comparison, plots
│   ├── shap_analysis.py    # SHAP feature importance
│   ├── multi_output.py     # Multi-target regression
│   ├── recommendation_engine.py  # Rule-based safety recommendations
│   ├── uncertainty.py      # Confidence interval estimation
│   └── utils.py            # Shared utilities
├── data/                   # Generated dataset (CSV)
├── models/                 # Saved model files (.pkl)
├── results/                # Metrics and prediction outputs
└── figures/                # Evaluation and SHAP plots
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/blast_ppv_prediction.git
cd blast_ppv_prediction

# Create virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

**Step 1: Run the full pipeline (required once)**
```bash
python run_all.py
```
This generates the dataset, trains all models, evaluates performance, and runs SHAP analysis. Estimated runtime: 3–8 minutes depending on hardware.

**Step 2: Launch the dashboard**
```bash
streamlit run app.py
```
The dashboard opens at `http://localhost:8501`.

---

## Dashboard Tabs

| Tab | Description |
|-----|-------------|
| Prediction & Compliance | PPV prediction with gauge, CMRI comparison, confidence interval, DGMS compliance status |
| Explainability | SHAP feature importance + local sensitivity analysis |
| Safety Visualization | PPV–distance attenuation curves with DGMS zone overlays |
| Multi-Output | Simultaneous prediction of PPV, frequency, and duration |
| Scenario Simulator | Real-time baseline vs. alternative parameter comparison |
| Dataset Upload | Batch prediction on uploaded CSV with risk classification |
| Adaptive Learning | Retrain XGBoost on field-measured data |
| Report Generator | Structured text/JSON blast assessment report |

---

## DGMS Compliance Limits

| PPV (mm/s) | Classification |
|------------|----------------|
| < 5        | Safe           |
| 5 – 10     | Caution        |
| 10 – 25    | Danger         |
| > 25       | Critical       |

Source: DGMS Circular No. 7 of 1997, CMRI Blasting Guidelines.

---

## Example Prediction

```python
from src.utils import predict_ppv

inputs = {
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

ppv = predict_ppv(inputs, model_name="XGBoost")
print(f"Predicted PPV: {ppv:.3f} mm/s")
```

---

## Dataset Description

The synthetic dataset (1,200 samples) is generated using the CMRI predictor equation:

```
PPV = K × (√Q / D)^n
```

where K = 200, n = 1.6 are typical site constants for Indian hard-rock mines. Multiplicative Gaussian noise (σ = 12%) is applied to simulate field measurement uncertainty. Features include charge per delay, monitoring distance, burden, spacing, hole depth, number of holes, stemming length, rock density, and scaled distance.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| scikit-learn | ML models, preprocessing |
| xgboost | Gradient boosting |
| shap | Explainability |
| plotly | Interactive charts |
| streamlit | Web dashboard |
| matplotlib | Static evaluation plots |
| joblib | Model serialisation |

