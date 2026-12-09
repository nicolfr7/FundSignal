"""Test advanced model estimators, temporal isolation and persisted validation outputs."""

import unittest
from unittest.mock import patch

from scientific_artifacts import PREPROCESSING, requires_scientific_artifacts

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from research.advanced_models.advanced_models import (
    ARTIFACTS, BASELINE_CONFIG, CONFIG, PREP, REPORTS, SOURCE, baseline_predictions, dense_float32,
    experiment_plan, feature_groups, make_classifier, sha256,
)
from research.baseline.baseline_models import raw_development, split_contract, validate_design
from research.evaluation.model_evaluation import metrics
from research.data_preparation.prepare_training_data import load_config


class TestAdvancedEstimators(unittest.TestCase):
    def test_design_grid_and_encoding_groups(self):
        plan = list(experiment_plan({"full": 248, "reduced": 242, "no_history": 231}))
        self.assertEqual(len(plan), 24)
        self.assertEqual(sum(row[-1] for row in plan), 18)
        self.assertEqual(len(set(row[0] for row in plan)), 24)
        groups = feature_groups(["category__industry_other", "category__industry_energy",
                                 "numeric__amount_sold", "indicator__has_previous_funding"])
        self.assertEqual(groups["industry"], [0, 1])
        self.assertIn("has_previous_funding", groups)

    def test_probability_and_repeatability_on_cpu(self):
        config = load_config(CONFIG)
        config["random_forest"]["n_estimators"] = 8
        config["xgboost"]["n_estimators"] = 8
        config["n_jobs"] = 1
        generator = np.random.default_rng(2)
        X = sparse.csr_matrix(generator.integers(0, 15, size=(250, 4)).astype(np.float32))
        y = (X.toarray()[:, 0] > 9).astype(int)
        for family in ("decision_tree", "random_forest", "xgboost", "dummy"):
            a = make_classifier(family, "balanced", y, config)
            b = make_classifier(family, "balanced", y, config)
            train = dense_float32(X) if family == "xgboost" else X
            if family == "xgboost":
                self.assertEqual(train.dtype, np.float32)
                np.testing.assert_array_equal(train, X.toarray())
                self.assertEqual(a.get_params()["device"], "cpu")
                self.assertAlmostEqual(a.get_params()["scale_pos_weight"], np.sum(y == 0) / np.sum(y))
            p = a.fit(train, y).predict_proba(train)[:, 1]
            np.testing.assert_array_equal(p, b.fit(train, y).predict_proba(train)[:, 1])
            self.assertTrue(np.isfinite(p).all() and np.all((p >= 0) & (p <= 1)))


@requires_scientific_artifacts(PREPROCESSING)
class TestAdvancedArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original = pd.read_csv

        def guarded(path, *args, **kwargs):
            text = str(path)
            if "test_labels" in text or "_test.npz" in text or "_purge" in text and "labels" in text:
                raise AssertionError("A reserved input was requested.")
            if text == str(SOURCE):
                assert "target_24m" not in kwargs["usecols"]
                assert kwargs["nrows"] == 70746
            return original(path, *args, **kwargs)

        with patch("pandas.read_csv", side_effect=guarded):
            config, cls.metadata, cls.labels, cls.splits = split_contract(PREP)
            cls.raw = raw_development(cls.metadata, config, SOURCE)
            _, cls.baseline = baseline_predictions(cls.metadata, cls.labels)

    def test_split_and_source_digests(self):
        self.assertEqual(self.splits.rows.tolist(), [47935, 21325, 22811, 22225, 7006])
        self.assertLess(self.splits.loc[0, "last_deadline"], pd.Timestamp("2020-01-01"))
        self.assertLess(self.splits.loc[2, "last_deadline"], pd.Timestamp("2024-01-01"))
        details = load_config(ARTIFACTS / "run_metadata.json")
        self.assertTrue(details["source_unchanged"])
        key = "sec_form_d/ml/funding_ml_dataset.csv.gz"
        recorded = {name.replace("\\", "/"): digest for name, digest in details["sha256"].items()}
        self.assertEqual(recorded[key], sha256(SOURCE))

    def test_no_history_pipeline_excludes_history_and_identifiers(self):
        payload = joblib.load(ARTIFACTS / "random_forest_no_history_standard.joblib")
        name = payload["configuration"]
        pipeline = payload["pipeline"].named_steps["preprocessor"]
        matrix = pipeline.transform(self.raw["validation"])
        ids = {"validation": self.metadata["validation"]}
        validate_design(pipeline, name, load_config(BASELINE_CONFIG)["expected_widths"], True,
                        {"validation": matrix}, ids)
        self.assertEqual(matrix.shape, (22811, 231))
        self.assertNotIn("cik", self.raw["validation"])
        self.assertNotIn("target_24m", self.raw["validation"])

    def test_saved_models_align_and_reproduce_metrics(self):
        output = pd.read_csv(ARTIFACTS / "validation_predictions.csv.gz", dtype={"accession_number": str})
        np.testing.assert_array_equal(output.accession_number, self.metadata["validation"].accession_number)
        np.testing.assert_array_equal(output.target_24m, self.labels["validation"])
        validation = pd.read_csv(REPORTS / "tables" / "validation_metrics.csv").set_index("model")
        models = list(output.columns[5:])
        self.assertEqual(len(models), 25)
        self.assertFalse((ARTIFACTS / "test_predictions.csv.gz").exists())
        for name in models:
            checkpoint = joblib.load(ARTIFACTS / f"{name}.joblib")
            scores = checkpoint["pipeline"].predict_proba(self.raw["validation"].head(25))[:, 1]
            np.testing.assert_allclose(scores, output[name].iloc[:25], rtol=1e-6, atol=1e-8)
            result = metrics(self.labels["validation"], output[name])
            for key in ("roc_auc", "average_precision", "brier", "f1", "fp"):
                self.assertAlmostEqual(result[key], validation.at[name, key], places=6)


if __name__ == "__main__":
    unittest.main()
