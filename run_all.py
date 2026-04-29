"""
run_all.py
----------
Master execution script. Run once before launching the Streamlit app.
Executes the full pipeline:
    1. Generate dataset
    2. Preprocess
    3. Train all models
    4. Multi-output model
    5. Evaluate & save metrics
    6. SHAP analysis

Usage:
    python run_all.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

def run_step(name, fn):
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    t0 = time.time()
    fn()
    print(f"  Completed in {time.time() - t0:.1f}s")


def step_generate():
    from src.data_generation import generate_dataset
    os.makedirs("data", exist_ok=True)
    df = generate_dataset()
    df.to_csv("data/blast_dataset.csv", index=False)
    print(f"  Generated {df.shape[0]} samples.")


def step_train():
    from src.train_models import train_all
    train_all()


def step_multi():
    from src.multi_output import train_multi_output
    os.makedirs("results", exist_ok=True)
    train_multi_output()


def step_evaluate():
    from src.evaluate import evaluate_models
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    metrics_df, _, _ = evaluate_models()
    print(metrics_df.to_string(index=False))


def step_shap():
    from src.shap_analysis import run_shap_analysis
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    imp, _, _ = run_shap_analysis()
    print(imp.to_string(index=False))


if __name__ == "__main__":
    print("\nBlast PPV Prediction — Full Pipeline Execution")
    print("=" * 60)

    run_step("STEP 1: Dataset Generation", step_generate)
    run_step("STEP 2: Model Training",     step_train)
    run_step("STEP 3: Multi-Output Model", step_multi)
    run_step("STEP 4: Evaluation",         step_evaluate)
    run_step("STEP 5: SHAP Analysis",      step_shap)

    print(f"\n{'='*60}")
    print("  Pipeline complete. Launch dashboard with:")
    print("  streamlit run app.py")
    print(f"{'='*60}\n")
