"""Integration checks for the public inference release."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from quick_start import evaluate_holdout, load_release, predictors, validation_sample, verify


class QuickStartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame, cls.models = load_release()

    def test_seeded_inference_and_frozen_threshold(self):
        sample = predictors(validation_sample(self.frame, size=1))
        pipe, threshold = self.models["l1_selected"]
        score = pipe.predict_proba(sample)[0, 1]
        np.testing.assert_allclose(score, 0.553648, atol=5e-7, rtol=0)
        self.assertEqual(threshold, 0.3027580380439758)
        self.assertGreaterEqual(score, threshold)

    def test_archived_holdout(self):
        n, positives, result, compared = evaluate_holdout(self.frame, self.models)
        self.assertTrue(compared)
        self.assertEqual((n, positives), (7006, 1346))
        self.assertEqual(set(result.model), {"l1_selected", "top_20"})

    def test_corrupt_file_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tampered.joblib"
            path.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "Empreinte SHA-256 différente"):
                verify(path, "0" * 64)


if __name__ == "__main__":
    unittest.main()
