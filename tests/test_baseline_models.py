"""Unit and artifact tests for development-only baseline evaluation."""

import json
import unittest
from unittest.mock import patch

from scientific_artifacts import PREPROCESSING, requires_scientific_artifacts

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn import metrics as sklearn_metrics

from research.baseline.baseline_models import (
    ARTIFACTS, CONFIG, REPORTS, PREPROCESSING_ARTIFACTS, fit_logistic, raw_development,
    split_contract, validate_design,
)
from research.evaluation.model_evaluation import calibration, grouped_bootstrap, metrics
from research.data_preparation.prepare_training_data import SEC


class TestBaselineMath(unittest.TestCase):
    def test_metrics_match_sklearn(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        p = np.array([.12, .75, .30, .41, .82, .60])
        pred = p >= .5
        result = metrics(y, p)
        self.assertEqual([result[k] for k in ["tn", "fp", "fn", "tp"]], [2, 1, 1, 2])
        for key, expected in {
            "accuracy": sklearn_metrics.accuracy_score(y, pred),
            "balanced_accuracy": sklearn_metrics.balanced_accuracy_score(y, pred),
            "precision": sklearn_metrics.precision_score(y, pred),
            "recall": sklearn_metrics.recall_score(y, pred),
            "f1": sklearn_metrics.f1_score(y, pred),
            "mcc": sklearn_metrics.matthews_corrcoef(y, pred),
            "roc_auc": sklearn_metrics.roc_auc_score(y, p),
            "average_precision": sklearn_metrics.average_precision_score(y, p),
            "brier": sklearn_metrics.brier_score_loss(y, p),
            "log_loss": sklearn_metrics.log_loss(y, p),
        }.items():
            self.assertAlmostEqual(result[key], expected, msg=key)

    def test_single_class_and_no_positive_predictions(self):
        result = metrics([0, 0], [.1, .2])
        self.assertFalse(result["precision_defined"])
        self.assertEqual(result["precision"], 0)
        self.assertTrue(np.isnan(result["roc_auc"]))
        self.assertTrue(np.isnan(result["recall"]))
        with self.assertRaises(ValueError):
            metrics([0, 1], [0, 1.001])

    def test_calibration_preserves_ties_and_counts(self):
        rows = calibration(np.array([0, 1, 0, 1]), np.array([0., 0., 1., 1.]))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows.n.sum(), 4)

    def test_cluster_bootstrap_is_deterministic_and_pairwise(self):
        y = np.tile([0, 1], 8)
        p = np.tile([.2, .8], 8)
        cik = np.repeat(np.arange(8), 2)
        args = (y, {"a": p, "b": p}, cik, 12, 34, .5, [("a", "b")])
        first = grouped_bootstrap(*args)
        pd.testing.assert_frame_equal(first, grouped_bootstrap(*args))
        self.assertTrue(first.query("model_or_contrast == 'a minus b'").ci_lower.eq(0).all())

    def test_sparse_fits_converge_and_repeat(self):
        X = sparse.csr_matrix([[0.], [1.], [1.], [2.], [3.], [4.]])
        y = np.array([0, 0, 1, 0, 1, 1])
        args = (X, y, "balanced", {"max_iter": 2000, "tolerance": 1e-5, "seed": 2026})
        a, it, warnings = fit_logistic(*args)
        b, _, _ = fit_logistic(*args)
        self.assertLess(it, 2000)
        self.assertEqual(warnings, "")
        np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))


@requires_scientific_artifacts(PREPROCESSING)
class TestBaselineArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reads = []
        original = pd.read_csv

        def guarded(path, *args, **kwargs):
            reads.append((str(path), kwargs))
            if "test_labels" in str(path) or "_test.npz" in str(path):
                raise AssertionError("Reserved material accessed.")
            return original(path, *args, **kwargs)

        with patch("pandas.read_csv", side_effect=guarded):
            config, cls.metadata, cls.labels, cls.overview = split_contract(PREPROCESSING_ARTIFACTS)
            cls.raw = raw_development(cls.metadata, config, SEC / "ml" / "funding_ml_dataset.csv.gz")
        cls.reads = reads

    def test_contract_and_sealed_labels(self):
        self.assertEqual(self.overview.rows.tolist(), [47935, 21325, 22811, 22225, 7006])
        self.assertLess(self.overview.loc[0, "last_deadline"], pd.Timestamp("2020-01-01"))
        self.assertLess(self.overview.loc[2, "last_deadline"], pd.Timestamp("2024-01-01"))
        reads = [path for path, _ in self.reads if "labels.csv" in path]
        self.assertEqual(len(reads), 2)
        source = next(kwargs for path, kwargs in self.reads if "funding_ml_dataset" in path)
        self.assertNotIn("target_24m", source["usecols"])
        self.assertEqual(source["nrows"], 70746)

    def test_design_excludes_ids_target_and_ablation_fields(self):
        cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
        prep = joblib.load(PREPROCESSING_ARTIFACTS / "no_history_linear.joblib")
        matrices = {split: sparse.load_npz(PREPROCESSING_ARTIFACTS / f"no_history_linear_{split}.npz") for split in self.labels}
        names = validate_design(prep, "no_history", cfg["expected_widths"], True, matrices, self.metadata)
        self.assertEqual(len(names), 231)
        self.assertFalse(any("previous" in x or "funding_growth" in x for x in names))

    def test_predictions_artifacts_match_validation_rows_and_models(self):
        exported = pd.read_csv(ARTIFACTS / "validation_predictions.csv.gz", dtype={"accession_number": str})
        val = pd.read_csv(REPORTS / "tables" / "validation_metrics.csv")
        convergence = pd.read_csv(REPORTS / "tables" / "convergence.csv")
        self.assertTrue(convergence.converged.all())
        self.assertEqual(len(val), 14)
        np.testing.assert_array_equal(exported.accession_number, self.metadata["validation"].accession_number)
        np.testing.assert_array_equal(exported.target_24m, self.labels["validation"])
        self.assertEqual(set(exported.columns[5:]), set(val.model))
        self.assertTrue(exported[val.model.tolist()].apply(lambda s: s.between(0, 1).all()).all())
        for row in val.itertuples():
            estimator = joblib.load(ARTIFACTS / f"{row.model}.joblib")
            np.testing.assert_allclose(estimator.predict_proba(self.raw["validation"].head(12))[:, 1],
                                       exported[row.model].iloc[:12], rtol=1e-8, atol=1e-10)
            self.assertEqual(row.tp + row.tn + row.fp + row.fn, 22811)
        majority = val.query("model == 'dummy_most_frequent'").iloc[0]
        self.assertAlmostEqual(majority.accuracy, np.mean(self.labels["validation"] == 0))


if __name__ == "__main__":
    unittest.main()
