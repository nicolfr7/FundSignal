"""Integrity, grouping and frozen explanation artifact tests."""
import unittest
from unittest.mock import patch

from scientific_artifacts import FROZEN_MANIFEST, requires_scientific_artifacts
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from research.advanced_models.advanced_models import PREP,SOURCE,sha256
from research.baseline.baseline_models import raw_development,split_contract
from research.explainability.explainability_methods import aggregate,draw,encoded_mapping
from research.explainability.model_explainability import ARTIFACTS,FROZEN,FROZEN_CONFIG,REPORTS,read_frozen
from research.data_preparation.preprocessing import ID,TARGET


class TestExplanationMethods(unittest.TestCase):
    def test_signed_aggregation_preserves_rows_and_cancellation(self):
        matrix=np.array([[1.,-1.,2.],[3.,-4.,1.]])
        aggregated,names,membership=aggregate(matrix,["a","a","b"])
        self.assertEqual(names,["a","b"])
        np.testing.assert_array_equal(aggregated,[[0,2],[-1,1]])
        np.testing.assert_array_equal(membership.sum(axis=1),[1,1,1])

    def test_random_draw_is_unique_and_reproducible(self):
        a=draw(500,128,42)
        np.testing.assert_array_equal(a,draw(500,128,42))
        self.assertEqual(len(set(a)),128)


class TestFrozenExplainability(unittest.TestCase):
    @requires_scientific_artifacts(FROZEN_MANIFEST)
    def test_pins_and_cached_probability_additivity_without_training(self):
        original=pd.read_csv

        def guarded(path,*args,**kwargs):
            if "test_labels" in str(path):
                raise AssertionError("Reserve outcomes requested.")
            if str(path)==str(SOURCE):
                self.assertNotIn(TARGET,kwargs["usecols"])
                self.assertEqual(kwargs["nrows"],70746)
            return original(path,*args,**kwargs)

        with patch("pandas.read_csv",side_effect=guarded), patch("xgboost.XGBClassifier.fit",side_effect=AssertionError("Fit called.")):
            manifest=read_frozen()
            prep,metadata,labels,_=split_contract(PREP)
            raw=raw_development(metadata,prep,SOURCE)
            for name,entry in manifest["candidates"].items():
                pipeline=joblib.load(FROZEN/entry["artifact"])["pipeline"]
                mapping=encoded_mapping(pipeline,entry["groups"])
                self.assertFalse(mapping.encoded_column.duplicated().any())
                values,base,_=joblib.load(ARTIFACTS/f"{name}_shap.joblib")["payload"]
                self.assertEqual(values.shape,(22811,len(mapping)))
                self.assertTrue(np.isfinite(values).all())
                p=original(ARTIFACTS/f"{name}_private_predictions.csv.gz",dtype={c:str for c in ID[:3]},parse_dates=["filing_date"])
                pd.testing.assert_frame_equal(p[ID],metadata["validation"])
                np.testing.assert_array_equal(p[TARGET],labels["validation"])
                np.testing.assert_allclose(values.sum(axis=1,dtype=float)+base,p.raw_margin,atol=2e-4)
                np.testing.assert_allclose(expit(p.raw_margin),p.probability,atol=2e-7)
                np.testing.assert_allclose(pipeline.predict_proba(raw["validation"].head(10))[:,1],p.probability.head(10))
                np.testing.assert_array_equal(p.probability.ge(entry["thresholds"]["f1"]),p.prediction)
                grouped,_,_=aggregate(values,mapping.group)
                blocks,_,_=aggregate(values,mapping.block)
                np.testing.assert_allclose(grouped.sum(axis=1),blocks.sum(axis=1),atol=2e-5)
                idx=np.load(ARTIFACTS/f"{name}_aligned_arrays.npz")["interaction_indices"]
                interactions=joblib.load(ARTIFACTS/f"{name}_interactions.joblib")["payload"]
                np.testing.assert_allclose(interactions.sum(axis=2),values[idx],atol=2e-4)
        self.assertEqual(sha256(FROZEN_CONFIG),sha256(FROZEN/"frozen_decisions.json"))
        self.assertTrue((REPORTS/"tables"/"additivity_audit.csv").exists())
