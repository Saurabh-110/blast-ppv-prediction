# BlastIQ · Predicting blast-induced ground vibration

*M.Tech. thesis, IIT Kharagpur · Python, scikit-learn, XGBoost, SHAP, Streamlit*

How closely can a regression model reproduce the peak ground vibration in a simulated blast? I compared five models on the same 240 held-out cases, using peak particle velocity (PPV) in millimetres per second as the target.

**Random Forest achieved an R² of 0.9919 and the lowest mean absolute error (0.2374 mm/s).** Its average error was 47% lower than XGBoost’s in the [saved evaluation](results/model_metrics.csv). Both training and test cases come from the same simulation. Field performance remains untested.

## Model comparison

| Model | R² | MAE (mm/s) | RMSE (mm/s) | MAPE |
|:--|--:|--:|--:|--:|
| **Random Forest** | **0.9919** | **0.2374** | **0.5743** | **10.31%** |
| XGBoost | 0.9463 | 0.4501 | 1.4763 | 11.86% |
| Multilayer perceptron | 0.8300 | 0.7454 | 2.6272 | 21.84% |
| Support vector regression | 0.7885 | 0.8458 | 2.9301 | 30.51% |
| Linear regression | 0.3251 | 1.7888 | 5.2343 | 75.78% |

![Predicted versus simulated PPV for all five models. Random Forest tracks the diagonal most closely.](figures/actual_vs_predicted.png)

Each dot represents a test case. Points below the dashed line show underprediction. Linear regression misses many of the larger values, while Random Forest stays closer to the line. The [residual plots](figures/residual_analysis.png) show how errors vary across predictions.

## Why scaled distance ranked first

I used [SHAP to explain XGBoost](src/shap_analysis.py), the default dashboard model. Across the 240 test cases, **scaled distance** had the largest mean absolute SHAP value, followed by distance and charge per delay. The [simulator](src/data_generation.py) uses scaled distance to generate PPV and supplies it as an input. That helps explain the high scores and makes the feature ranking a useful check on what XGBoost learned.

[Feature importance chart](figures/shap_importance.png) · [SHAP beeswarm](figures/shap_beeswarm.png) · [Feature rankings](results/shap_importance.csv)

## How the experiment works

1. **Generate the data.** The [dataset](data/blast_dataset.csv) contains 1,200 synthetic records with nine inputs and three targets. The generator adds noise to a CMRI-based vibration model and caps each target at its 99th percentile before splitting. This limits what the benchmark can tell us about extreme cases.
2. **Split and scale.** [Preprocessing](src/preprocessing.py) assigns 960 rows to training and 240 to testing with `random_state=42`. Only SVR and the neural network use standardized inputs. The scaler is fitted on training rows.
3. **Fit and compare.** The [training script](src/train_models.py) fits each regressor to `log1p(PPV)`. The [evaluation script](src/evaluate.py) applies `expm1` once to return predictions to mm/s before calculating errors.
4. **Explore additional targets.** A [separate XGBoost model](src/multi_output.py) predicts PPV, dominant frequency and duration. Its [prediction file](results/multi_output_predictions.csv) contains estimates for all three targets. The table above covers PPV only.

## Run locally

The pipeline was tested with Python 3.12 on Linux. Start with a fresh clone because [run_all.py](run_all.py) regenerates the dataset, model files, metrics and figures.

```bash
git clone https://github.com/Saurabh-110/blast-ppv-prediction.git
cd blast-ppv-prediction
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_all.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. To review a fresh run, check `results/model_metrics.csv` and `results/shap_importance.csv`. The [requirements](requirements.txt) specify minimum versions, so scores can vary between environments.

## Dashboard and limitations

The [Streamlit app](app.py) includes scenario comparisons, feature explanations, batch predictions and downloadable reports. To explore the CSV workflow, use `data/blast_dataset.csv` in **Dataset Upload**. The [upload check](src/utils.py) requires all nine feature columns and at least ten rows.

**Checking prediction units.** The dashboard, CSV downloads and reports use the same PPV conversion as the offline evaluation. The report follows the sidebar model. SHAP and the multi-output model use XGBoost independently. After training, run `python -m unittest discover -s tests` to check prediction consistency.

The [uncertainty estimates](src/uncertainty.py) use variation across trees for Random Forest and an assumed spread for other models. Their coverage has not been calibrated against field measurements. Use this project only as a research demonstration. Operational safety and regulatory compliance are outside its scope.
