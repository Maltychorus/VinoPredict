"""Unittest-compatible tests also discovered by pytest."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

from tests.fixture import SAMPLE, make_fixture
from vinopredict.api import create_app
from vinopredict.schema import FEATURES, LABELS
from vinopredict.train import load_data, train


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.csv = Path(cls.tmp.name) / "synthetic.csv"
        cls.model = Path(cls.tmp.name) / "model.joblib"
        make_fixture(cls.csv)
        cls.report = train(cls.csv, cls.model, quick=True)

    def test_dedup_and_schema(self):
        x, y, stats = load_data(self.csv)
        self.assertEqual(list(x.columns), list(FEATURES))
        self.assertEqual(set(y), set(LABELS))
        self.assertEqual(stats["input_rows"] - stats["retained_rows"], 1)
        self.assertFalse(x.duplicated().any())

    def test_training_artifact_and_holdout(self):
        artifact = joblib.load(self.model)
        self.assertIsInstance(artifact["pipeline"], Pipeline)
        self.assertIn("scaler", artifact["pipeline"].named_steps)
        self.assertEqual(sum([self.report["training_rows"], self.report["holdout_rows"]]), 68)
        self.assertEqual(set(self.report["training_cv_candidates"]), {
            "random_forest", "svm", "logistic_regression", "decision_tree",
        })
        self.assertIn("classification_report", self.report["holdout"])
        self.assertTrue(self.model.with_suffix(".metrics.json").exists())

    def test_scaler_only_sees_training_observations(self):
        from sklearn.model_selection import train_test_split
        import numpy as np
        from vinopredict.train import SEED
        x, y, _ = load_data(self.csv)
        x_train, _, _, _ = train_test_split(x, y, test_size=0.2, stratify=y, random_state=SEED)
        scaler = joblib.load(self.model)["pipeline"].named_steps["scaler"]
        np.testing.assert_allclose(scaler.mean_, x_train.mean().to_numpy())
        self.assertEqual(scaler.n_samples_seen_, len(x_train))

    def test_predict_and_health(self):
        with TestClient(create_app(self.model)) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            response = client.post("/predict", json=SAMPLE)
            self.assertEqual(response.status_code, 200, response.text)
            body = response.json()
            self.assertIn(body["predicted_quality"], LABELS)
            self.assertEqual(set(body["class_probabilities"]), set(LABELS))
            self.assertAlmostEqual(sum(body["class_probabilities"].values()), 1.0, places=6)
            self.assertIn("/predict", client.get("/openapi.json").json()["paths"])

    def test_invalid_requests(self):
        with TestClient(create_app(self.model)) as client:
            for payload in (
                {**SAMPLE, "ph": 15},
                {**SAMPLE, "density": 0},
                {**SAMPLE, "unknown": 1},
                {k: v for k, v in SAMPLE.items() if k != "alcohol"},
            ):
                self.assertEqual(client.post("/predict", json=payload).status_code, 422)

    def test_missing_model_returns_unavailable(self):
        with TestClient(create_app(Path(self.tmp.name) / "missing.joblib")) as client:
            self.assertEqual(client.get("/health").status_code, 503)
            self.assertEqual(client.post("/predict", json=SAMPLE).status_code, 503)

    def test_invalid_dataset(self):
        invalid = Path(self.tmp.name) / "invalid.csv"
        pd.DataFrame({"quality": [5, 6]}).to_csv(invalid, index=False)
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            load_data(invalid)


if __name__ == "__main__":
    unittest.main()
