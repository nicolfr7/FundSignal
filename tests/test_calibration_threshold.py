"""Check temporal provenance, monotonic mappings and frozen decision artifacts."""
import unittest
from unittest.mock import patch

from scientific_artifacts import PREPROCESSING, requires_scientific_artifacts
import joblib
import numpy as np
import pandas as pd
from research.advanced_models.advanced_models import PREP,SOURCE,sha256
from research.baseline.baseline_models import split_contract,raw_development
from research.calibration.calibration_methods import apply_mapping,fit_mapping
from research.calibration.calibration_threshold import ARTIFACTS,REPORTS,assert_mature
from research.class_imbalance.imbalance_methods import operating_curve
from research.evaluation.model_evaluation import metrics
from research.data_preparation.prepare_training_data import load_config
from research.data_preparation.preprocessing import ID,TARGET
from research.calibration.threshold_methods import at_threshold,cost_rules,enrich,policies


class TestCalibrators(unittest.TestCase):
    def test_strict_calendar_maturity(self):
        assert_mature(pd.Series(pd.to_datetime(["2017-12-31"])),"2020-01-01")
        with self.assertRaises(ValueError):
            assert_mature(pd.Series(pd.to_datetime(["2018-01-01"])),"2020-01-01")

    def test_mapping_is_monotone_and_reproducible_at_extremes(self):
        p=np.array([.02,.1,.2,.3,.4,.5,.6,.7,.8,.99])
        y=np.array([0,0,1,0,0,1,0,1,1,1])
        q=np.linspace(0,1,101)
        for method in ("original","platt","isotonic"):
            a=apply_mapping(method,fit_mapping(method,p,y),q)
            b=apply_mapping(method,fit_mapping(method,p,y),q)
            np.testing.assert_array_equal(a,b)
            self.assertTrue(np.all((a>=0)&(a<=1)))
            self.assertTrue(np.all(np.diff(a)>=0))

    def test_threshold_ties_confusion_and_cost(self):
        y=np.array([0,1,0,1])
        p=np.array([.8,.8,.2,.1])
        curve=enrich(operating_curve(y,p))
        row=at_threshold(curve,.8)
        m=metrics(y,p,.8)
        for key in ["tp","tn","fp","fn","f1"]:
            self.assertEqual(row[key],m[key])
        self.assertAlmostEqual(m["brier"],np.mean((p-y)**2))
        self.assertAlmostEqual(m["log_loss"],-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))
        costs=cost_rules(curve,[1,5])
        self.assertTrue((costs.total_cost==costs.fp+costs.ratio*costs.fn).all())
        opt=policies(curve,{"recall_targets":[.7],"precision_targets":[.8]})
        self.assertFalse(opt.loc[opt.strategy.eq("precision_0.8"),"feasible"].item())
        self.assertGreaterEqual(opt.loc[opt.strategy.eq("recall_0.7"),"recall"].item(),.7)


class TestFrozenCalibration(unittest.TestCase):
    @requires_scientific_artifacts(PREPROCESSING)
    def test_aligned_oof_and_frozen_pipeline(self):
        base=pd.read_csv

        def guarded(path,*args,**kwargs):
            if "test_labels" in str(path):
                raise AssertionError("Reserved outcomes requested.")
            if str(path)==str(SOURCE):
                self.assertNotIn(TARGET,kwargs["usecols"])
                self.assertEqual(kwargs["nrows"],70746)
            return base(path,*args,**kwargs)

        with patch("pandas.read_csv",side_effect=guarded):
            prep,ids,y,_=split_contract(PREP)
            raw=raw_development(ids,prep,SOURCE)
        oof=base(ARTIFACTS/"oof_predictions.csv.gz",dtype={c:str for c in ID[:3]},parse_dates=["filing_date"])
        indices=np.flatnonzero(ids["train"].filing_date.dt.year.isin([2016,2017]))
        self.assertEqual(len(oof),19912)
        self.assertFalse(oof.accession_number.duplicated().any())
        pd.testing.assert_frame_equal(oof[ID],ids["train"].iloc[indices].reset_index(drop=True))
        np.testing.assert_array_equal(oof[TARGET],y["train"][indices])
        assert_mature(oof.filing_date,"2020-01-01")
        assert_mature(ids["validation"].filing_date,"2024-01-01")
        manifest=load_config(ARTIFACTS/"frozen_decisions.json")
        self.assertEqual(manifest["fingerprints"][str(SOURCE.relative_to(PREP.parent.parent))],sha256(SOURCE))
        saved=base(ARTIFACTS/"validation_predictions.csv.gz",dtype={c:str for c in ID[:3]},parse_dates=["filing_date"])
        pd.testing.assert_frame_equal(saved[ID],ids["validation"])
        np.testing.assert_array_equal(saved[TARGET],y["validation"])
        for recipe,entry in manifest["candidates"].items():
            self.assertFalse(set(raw["validation"])&{*ID,TARGET})
            path=ARTIFACTS/entry["artifact"]
            self.assertEqual(sha256(path),entry["sha256"])
            data=joblib.load(path)
            self.assertEqual(data["thresholds"],entry["thresholds"])
            p=data["pipeline"].predict_proba(raw["validation"].head(20))[:,1]
            p=apply_mapping(data["method"],data["calibrator"],p)
            np.testing.assert_allclose(p,saved[f"{recipe}_{data['method']}"].head(20),atol=1e-8)
            row=base(REPORTS/"tables"/"optimal_thresholds.csv").query(
                "model==@name and period=='all' and strategy=='f1'",local_dict={"name":f"{recipe}_{data['method']}"})
            self.assertAlmostEqual(row.threshold.item(),data["thresholds"]["f1"])
