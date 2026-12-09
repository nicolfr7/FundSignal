"""Checks for temporal feature selection and frozen experiment artifacts."""
import json
import unittest
from unittest.mock import patch

from scientific_artifacts import PREPROCESSING, requires_scientific_artifacts

import joblib
import numpy as np
import pandas as pd

from research.advanced_models.advanced_models import PREP, SOURCE, sha256
from research.baseline.baseline_models import raw_development, split_contract
from research.feature_selection.feature_selection import ARTIFACTS, REPORTS, prepare
from research.feature_selection.feature_selection_methods import GROUPS, choose_groups, closure, fold_windows, permute_source
from research.data_preparation.preprocessing import CANDIDATES, CATEGORICAL, HISTORY, ID, TARGET
from test_preprocessing import sample_features


class TestFeatureSelectionLogic(unittest.TestCase):
    def test_calendar_purge_is_strict(self):
        dates = pd.Series(pd.to_datetime(["2013-12-31", "2014-01-01", "2014-12-31", "2015-01-01",
                                          "2016-01-01", "2017-01-01"]))
        folds = list(fold_windows(dates, [2016, 2017]))
        np.testing.assert_array_equal(folds[0][1], [0])
        np.testing.assert_array_equal(folds[0][2], [1, 2, 3])
        np.testing.assert_array_equal(folds[1][1], [0, 1, 2])
        np.testing.assert_array_equal(folds[1][3], [5])

    def test_selection_is_reproducible_and_dependency_closed(self):
        ranking = ["funding_completion_rate", "industry", "average_investment", *GROUPS]
        first = choose_groups(ranking, 5)
        self.assertEqual(first, choose_groups(ranking, 5))
        self.assertEqual(len(first), 5)
        self.assertEqual(set(first), closure(first))
        self.assertIn("amount_sold", first)
        self.assertIn("offering_amount", first)
        self.assertNotIn("filing_year", first)

    def test_fold_preprocessor_learns_only_train_data(self):
        frame = sample_features()
        train = frame.iloc[:3]
        valid = frame.iloc[3:].copy()
        valid["industry"] = "future-only"
        t, _, mapping = prepare(train, "tree", ("industry", "amount_sold"), 1)
        names = mapping.encoded_column.tolist()
        self.assertTrue(any(x.endswith("industry_known") for x in names))
        self.assertFalse(any("future-only" in x for x in names))
        self.assertEqual(t.transform(valid).shape[1], len(names))
        with self.assertRaises(ValueError):
            prepare(train.assign(cik="99"), "tree", ("industry",), 1)
        with self.assertRaises(ValueError):
            prepare(train.assign(target_24m=0), "tree", ("industry",), 1)

    def test_excluded_sources_cannot_change_encoded_outputs(self):
        sample = sample_features()
        fields = ("industry", "previous_round_count", "amount_sold", "investor_count", "average_investment")
        pre, _, mapping = prepare(sample.iloc[:3], "linear", fields, 1)
        altered = sample.copy()
        for name in set(CANDIDATES) - set(fields):
            altered[name] = "somewhere" if name in CATEGORICAL else -9000
        np.testing.assert_allclose(pre.transform(sample).toarray(), pre.transform(altered).toarray())
        self.assertFalse(mapping.encoded_field.isin(["funding_completion_rate", "funding_growth_rate", "filing_year"]).any())
        self.assertTrue(mapping.encoded_field.eq("has_previous_funding").any())

    def test_permutation_rebuilds_historical_derivations(self):
        data = sample_features()
        order = np.arange(len(data))[::-1]
        moved = permute_source(data, ["amount_sold"], order)
        expected = moved.amount_sold / moved.previous_single_round_amount.where(moved.previous_single_round_amount.gt(0)) - 1
        pd.testing.assert_series_equal(moved.funding_growth_rate, expected, check_names=False)
        self.assertTrue(moved.investor_count.equals(data.investor_count))


@requires_scientific_artifacts(PREPROCESSING)
class TestFrozenSelectionArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        read = pd.read_csv

        def guarded(path, *args, **kwargs):
            if "test_labels" in str(path):
                raise AssertionError("2024 target requested.")
            if str(path) == str(SOURCE):
                assert TARGET not in kwargs["usecols"] and kwargs["nrows"] == 70746
            return read(path, *args, **kwargs)

        with patch("pandas.read_csv", side_effect=guarded):
            config, cls.metadata, cls.y, _ = split_contract(PREP)
            cls.raw = raw_development(cls.metadata, config, SOURCE)
        cls.manifest = json.loads((ARTIFACTS/"selection_manifest.json").read_text(encoding="utf-8"))

    def test_fold_artifacts_and_source_integrity(self):
        folds = pd.read_csv(REPORTS/"tables"/"fold_windows.csv", parse_dates=["first_date","last_label_end"])
        for _, frame in folds.groupby("fold"):
            p = frame.set_index("partition")
            self.assertLess(p.at["train","last_label_end"], p.at["validation","first_date"])
        self.assertEqual(sha256(SOURCE), self.manifest["source_sha256"])
        self.assertGreaterEqual(len(self.manifest["shortlist"]), 1)
        self.assertLessEqual(len(self.manifest["shortlist"]), 2)
        self.assertEqual(len(pd.read_csv(REPORTS/"tables"/"internal_cv_results.csv")), 22)

    def test_saved_pipelines_align_on_main_validation(self):
        prediction = pd.read_csv(ARTIFACTS/"validation_predictions.csv.gz", dtype={c: str for c in ID[:3]},
                                 parse_dates=["filing_date"])
        pd.testing.assert_frame_equal(prediction[ID], self.metadata["validation"])
        np.testing.assert_array_equal(prediction[TARGET], self.y["validation"])
        comparison = pd.read_csv(REPORTS/"tables"/"model_comparison.csv")
        for row in comparison.itertuples():
            payload = joblib.load(ARTIFACTS/f"{row.model}.joblib")["payload"]
            saved_groups = tuple(row.groups.split("|"))
            mask = payload["pipeline"].named_steps["source_mask"]
            self.assertEqual(saved_groups, mask.groups)
            self.assertEqual(len(payload["mapping"]), row.encoded_count)
            self.assertFalse(set(payload["mapping"].group) & {*ID,TARGET,"filing_year"})
            expected = payload["pipeline"].predict_proba(self.raw["validation"].head(10))[:,1]
            np.testing.assert_allclose(prediction[row.model].head(10), expected, atol=1e-7)
            self.assertTrue(prediction[row.model].between(0, 1).all())
