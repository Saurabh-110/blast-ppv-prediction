"""Run after python run_all.py, using locally generated models."""
import json
from pathlib import Path
import unittest
import joblib
import numpy as np
import pandas as pd

from src.multi_output import predict_multi
from src.preprocessing import FEATURE_COLS
from src.recommendation_engine import classify_risk
from src.uncertainty import predict_with_uncertainty
from src.utils import batch_predict, predict_ppv


class PredictionUnits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = pd.read_csv("data/blast_dataset.csv").iloc[:12]
        cls.features = cls.rows[FEATURE_COLS].values

    def test_single_batch_and_report_match_offline_transform(self):
        for name in ["RandomForest", "SVR", "LinearRegression", "MLP", "XGBoost"]:
            with self.subTest(model=name):
                model = joblib.load(f"models/{name}.pkl")
                x = self.features
                if name in ("SVR", "MLP"):
                    x = joblib.load("models/scaler.pkl").transform(self.rows[FEATURE_COLS])
                expected = np.expm1(model.predict(x)).astype(float)
                batch = batch_predict(self.rows, name)
                np.testing.assert_allclose(batch.predicted_PPV_mms, expected, atol=0.000051)
                self.assertEqual(batch.risk_level.tolist(), [classify_risk(p) for p in batch.predicted_PPV_mms])
                row = self.rows.iloc[0].to_dict()
                self.assertAlmostEqual(predict_ppv(row, name), expected[0], places=5)
                report = predict_with_uncertainty(row, name)
                json.dumps(report, allow_nan=False)
                self.assertAlmostEqual(report["prediction"], expected[0], delta=0.000051)
                self.assertLessEqual(report["lower_95"], report["prediction"])
                self.assertGreaterEqual(report["upper_95"], report["prediction"])

    def test_multi_output_units(self):
        model = joblib.load("models/MultiOutput.pkl")
        expected = np.expm1(model.predict(self.features[:1]))[0]
        actual = predict_multi(self.rows.iloc[0].to_dict(), model)
        np.testing.assert_allclose(list(actual.values()), expected, atol=0.000051)

    def test_dashboard_does_not_convert_already_decoded_values(self):
        from unittest.mock import patch
        from streamlit.testing.v1 import AppTest

        # Inject physical-unit outputs to catch an extra inverse transform in the UI.
        unc = dict(prediction=2.5, lower_95=2.01, upper_95=2.99, std_dev=0.25)
        multi = dict(PPV_mms=3.5, dominant_frequency_Hz=40.0, duration_ms=120.0)
        with patch("src.uncertainty.predict_with_uncertainty", return_value=unc), \
             patch("src.multi_output.predict_multi", return_value=multi):
            app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=120).run()
            self.assertFalse(app.exception)
            self.assertIn("2.500 mm/s", " ".join(t.value for t in app.tabs[0].markdown))
            self.assertIn("3.500", " ".join(t.value for t in app.tabs[3].markdown))
            self.assertIn("2.500 mm/s", app.code[0].value)
