"""Temporal protocol, Optuna resume and frozen-pipeline regression checks."""

import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from scientific_artifacts import PREPROCESSING, requires_scientific_artifacts

import joblib
import numpy as np
import optuna
import pandas as pd
from optuna.trial import TrialState

from research.advanced_models.advanced_models import PREP, SOURCE, sha256
from research.baseline.baseline_models import raw_development, split_contract
from research.feature_selection.feature_selection_methods import fold_windows
from research.hyperparameter_tuning.hyperparameter_tuning import ARTIFACTS, CONFIG, REPORTS
from research.data_preparation.prepare_training_data import load_config
from research.data_preparation.preprocessing import ID, TARGET
from research.hyperparameter_tuning.tuning_methods import choose_trial, design_fold, objective, run_study
from test_preprocessing import sample_features


class TestTuningMethods(unittest.TestCase):
    def test_design_uses_fold_train_and_preserves_zero(self):
        raw = sample_features()
        validation = raw.iloc[3:].copy()
        validation.loc[:, "industry"] = "unseen-validation-level"
        fold = design_fold(2016, raw.iloc[:3], np.array([0,1,0]), validation, np.array([1,0]),
                           ("industry","amount_sold"), {"rare_min_count":1})
        self.assertEqual(fold.X_train.dtype, np.float32)
        self.assertGreater(fold.zero_count, 0)
        self.assertEqual(fold.X_train.shape[1], fold.X_validation.shape[1])
        with self.assertRaises(ValueError):
            design_fold(2016, raw.iloc[:3].assign(cik="1"), fold.y_train, validation, fold.y_validation,
                        fold.groups, {"rare_min_count":1})

    def test_objective_uses_equal_fold_weights(self):
        raw = sample_features()
        fold = design_fold(2016, raw.iloc[:3], np.array([0,1,0]), raw.iloc[3:], np.array([1,0]),
                           ("industry","amount_sold"), {"rare_min_count":1})
        cfg = load_config(CONFIG)
        advancing = {"xgboost":{"max_depth":4}}
        params = {key:lo for key,(_,lo,_) in cfg["search_space"].items()}
        trial = optuna.trial.FixedTrial(params)
        a = {"average_precision":.3}
        b = {"average_precision":.7}
        with patch("research.hyperparameter_tuning.tuning_methods.fitted_classifier",return_value=(None,.1)), patch(
                "research.hyperparameter_tuning.tuning_methods.evaluate",side_effect=[(a,None),(b,None)]):
            value = objective(trial,[fold,fold],cfg,advancing)
        self.assertEqual(value,.5)
        self.assertAlmostEqual(trial.user_attrs["ap_std"],.2)
        self.assertEqual(len(trial.user_attrs["folds"]),2)

    def test_tie_resolution_and_ap_priority(self):
        frame=pd.DataFrame({"trial":[1,2,3],"average_precision":[.6,.5995,.58],
                            "ap_std":[.02,.01,.0],"brier":[.14,.15,.01],
                            "leaves":[400,400,1],"fit_seconds":[1.,1.,1.]})
        self.assertEqual(choose_trial(frame,.001).trial,2)
        self.assertEqual(choose_trial(frame,.0001).trial,1)

    def test_study_resumes_and_seeded_trials_repeat(self):
        cfg={"seed":42,"trials_per_recipe":4,"search_space":{"max_depth":["int",2,7]}}
        advancing={"xgboost":{"max_depth":5}}

        def fast(trial,*_):
            value=trial.suggest_int("max_depth",2,7)
            return (value-4)**2

        with TemporaryDirectory() as folder, patch("research.hyperparameter_tuning.tuning_methods.objective",side_effect=fast):
            file=Path(folder)/"partial.sqlite"
            study=run_study(file,"test",[],cfg,advancing,"signature",budget=2)
            initial=[trial.params for trial in study.trials]
            resumed=run_study(file,"test",[],cfg,advancing,"signature")
            uninterrupted=run_study(Path(folder)/"fresh.sqlite","test",[],cfg,advancing,"signature")
            self.assertEqual([t.params for t in resumed.trials[:2]],initial)
            self.assertEqual([t.params for t in resumed.trials],[t.params for t in uninterrupted.trials])
            self.assertEqual(initial[0],{"max_depth":5})
            running=resumed.ask()
            recovered=run_study(file,"test",[],cfg,advancing,"signature")
            self.assertEqual(recovered.trials[running.number].state,TrialState.FAIL)
            self.assertEqual(len(recovered.get_trials(states=(TrialState.COMPLETE,))),4)
            # Close SQLite pools before Windows removes the temporary directory.
            for experiment in (study, resumed, uninterrupted, recovered):
                storage = experiment._storage._backend
                storage.remove_session()
                storage.engine.dispose()


@requires_scientific_artifacts(PREPROCESSING)
class TestTuningArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        read=pd.read_csv

        def guarded(path,*args,**kwargs):
            if "test_labels" in str(path):
                raise AssertionError("Reserved outcome requested.")
            if str(path)==str(SOURCE):
                assert TARGET not in kwargs["usecols"] and kwargs["nrows"]==70746
            return read(path,*args,**kwargs)

        with patch("pandas.read_csv",side_effect=guarded):
            prep,cls.metadata,cls.y,cls.overview=split_contract(PREP)
            cls.raw=raw_development(cls.metadata,prep,SOURCE)
        cls.frozen=json.loads((ARTIFACTS/"frozen_candidates.json").read_text(encoding="utf-8"))

    def test_temporal_and_source_integrity(self):
        self.assertEqual(self.overview.rows.tolist(),[47935,21325,22811,22225,7006])
        dates=self.metadata["train"].filing_date
        source_windows=list(fold_windows(dates,[2016,2017]))
        for (_, train, purge, valid), (nt,npurge,nv) in zip(source_windows, [(8661,19362,9588),(18323,19288,10324)]):
            self.assertEqual((len(train),len(purge),len(valid)),(nt,npurge,nv))
            self.assertLess((dates.iloc[train]+pd.DateOffset(months=24)).max(),dates.iloc[valid].min())
        self.assertEqual(sha256(SOURCE),self.frozen["source_sha256"])

    def test_tpe_trial_parameters_and_aligned_validation(self):
        cfg=load_config(CONFIG)
        trials=pd.read_csv(REPORTS/"tables"/"optuna_trials.csv")
        self.assertEqual(trials.groupby("recipe").size().tolist(),[40,40])
        internal=pd.read_csv(REPORTS/"tables"/"internal_cv_results.csv").groupby(["recipe","trial"]).average_precision.mean()
        np.testing.assert_allclose(internal,trials.set_index(["recipe","trial"]).average_precision.sort_index())
        for key,(kind,lo,hi) in cfg["search_space"].items():
            self.assertTrue(trials[key].between(lo,hi).all())
            if kind=="int":
                self.assertTrue(trials[key].mod(1).eq(0).all())
        reproduction=pd.read_csv(REPORTS/"tables"/"reference_reproduction.csv")
        self.assertTrue(reproduction.matched_groups.all())
        np.testing.assert_allclose(reproduction.ap_delta,0,atol=1e-9)
        p=pd.read_csv(ARTIFACTS/"validation_predictions.csv.gz",dtype={c:str for c in ID[:3]},parse_dates=["filing_date"])
        pd.testing.assert_frame_equal(p[ID],self.metadata["validation"])
        np.testing.assert_array_equal(p[TARGET],self.y["validation"])
        for recipe in self.frozen["selected"]:
            key=recipe+"_tuned"
            model=joblib.load(ARTIFACTS/f"{key}.joblib")["payload"]
            self.assertEqual(model["parameters"],self.frozen["parameters"][recipe])
            self.assertFalse(set(model["mapping"].group) & {*ID,TARGET,"filing_year"})
            sample=model["pipeline"].predict_proba(self.raw["validation"].head(15))[:,1]
            np.testing.assert_allclose(sample,p[key].head(15),atol=1e-7)
            self.assertTrue(p[key].between(0,1).all())
