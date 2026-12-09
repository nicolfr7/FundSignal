"""Checks for imbalance interventions, temporal safety and saved inference."""
import unittest
from unittest.mock import patch

from scientific_artifacts import PREPROCESSING, requires_scientific_artifacts

import joblib
import numpy as np
import pandas as pd

from research.advanced_models.advanced_models import PREP, SOURCE, sha256
from research.baseline.baseline_models import raw_development, split_contract
from research.class_imbalance.class_imbalance import ARTIFACTS, REPORTS
from research.feature_selection.feature_selection_methods import fold_windows
from research.class_imbalance.imbalance_methods import augmented, class_ratio, match_point, operating_curve, sample_indices
from research.data_preparation.prepare_training_data import load_config
from research.data_preparation.preprocessing import ID, TARGET


class TestImbalanceMethods(unittest.TestCase):
    def test_sampling_preserves_row_identity_and_is_seeded(self):
        y=np.r_[np.zeros(12,dtype=int),np.ones(4,dtype=int)]
        for method,expected in [("over",(12,9)),("under",(5,4))]:
            idx=sample_indices(y,method,.75,42)
            np.testing.assert_array_equal(idx,sample_indices(y,method,.75,42))
            np.testing.assert_array_equal(np.bincount(y[idx]),expected)
            self.assertTrue(np.all((idx>=0)&(idx<len(y))))
            if method=="under":
                self.assertEqual(len(np.unique(idx)),len(idx))
        self.assertEqual(class_ratio(y),3.)

    def test_matched_ties_and_f2(self):
        y=np.array([1,0,1,0,1,0])
        p=np.array([.8,.8,.7,.6,.5,.4])
        wanted=match_point(operating_curve(y,p),"recall",.3)
        self.assertEqual(wanted["threshold"],.8)
        self.assertEqual(wanted["precision"],.5)
        self.assertEqual(wanted["fp"],1)
        m=augmented(y,p)
        self.assertAlmostEqual(m["f2"],5*m["tp"]/(5*m["tp"]+4*m["fn"]+m["fp"]))

    def test_weighted_curve_keeps_cluster_multiplicities(self):
        y=np.array([1,0,1,0])
        p=np.array([.9,.8,.4,.1])
        w=np.array([2,0,3,1])
        weighted=match_point(operating_curve(y,p,w),"recall",.5)
        expanded=match_point(operating_curve(np.repeat(y,w),np.repeat(p,w)),"recall",.5)
        self.assertEqual(weighted,expanded)


@requires_scientific_artifacts(PREPROCESSING)
class TestImbalanceArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base=pd.read_csv
        def guarded(path,*args,**kwargs):
            if "test_labels" in str(path):
                raise AssertionError("Reserved outcomes requested.")
            if str(path)==str(SOURCE):
                assert TARGET not in kwargs["usecols"] and kwargs["nrows"]==70746
            return base(path,*args,**kwargs)
        with patch("pandas.read_csv",side_effect=guarded):
            prep,cls.meta,cls.y,_=split_contract(PREP)
            cls.raw=raw_development(cls.meta,prep,SOURCE)

    def test_safe_split_and_natural_validation(self):
        dates=self.meta["train"].filing_date
        for year,ti,_,vi in fold_windows(dates,[2016,2017]):
            self.assertLess((dates.iloc[ti]+pd.DateOffset(months=24)).max(),dates.iloc[vi].min())
            frame=pd.read_csv(REPORTS/"tables"/"internal_cv_results.csv").query("fold==@year")
            self.assertTrue(frame.n.eq(len(vi)).all())
            self.assertTrue(frame.positives.eq(self.y["train"][vi].sum()).all())
            weights=frame.loc[frame.setting.eq("train_ratio"),"scale_pos_weight"]
            np.testing.assert_allclose(weights,class_ratio(self.y["train"][ti]))
        source=load_config(ARTIFACTS/"frozen_candidates.json")["source_sha256"]
        self.assertEqual(sha256(SOURCE),source)

    def test_prediction_alignment_and_saved_pipelines(self):
        p=pd.read_csv(ARTIFACTS/"validation_predictions.csv.gz",dtype={c:str for c in ID[:3]},parse_dates=["filing_date"])
        pd.testing.assert_frame_equal(p[ID],self.meta["validation"])
        np.testing.assert_array_equal(p[TARGET],self.y["validation"])
        table=pd.read_csv(REPORTS/"tables"/"model_comparison.csv")
        self.assertEqual(len(table),7)
        for name in table.model[table.model.str.endswith("_rebalanced")]:
            bundle=joblib.load(ARTIFACTS/f"{name}.joblib")["payload"]
            self.assertFalse(set(bundle["mapping"].group)&{*ID,TARGET})
            np.testing.assert_allclose(bundle["pipeline"].predict_proba(self.raw["validation"].head(12))[:,1],
                                       p[name].head(12),atol=1e-7)
            self.assertTrue(p[name].between(0,1).all())
        np.testing.assert_allclose(pd.read_csv(REPORTS/"tables"/"standard_reproduction.csv").ap,
                                   pd.read_csv(REPORTS/"tables"/"standard_reproduction.csv").prior_ap,atol=1e-9)
