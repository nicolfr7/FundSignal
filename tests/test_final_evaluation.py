import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scientific_artifacts import FROZEN_MANIFEST, PREPROCESSING, requires_scientific_artifacts

import numpy as np
import pandas as pd

import research.evaluation.final_evaluation as final
from research.explainability.explainability_methods import aggregate, verify_hashes
from research.evaluation.final_evaluation_methods import NAMES, clustered_ci, expect_alignment, score
from research.evaluation.final_evaluation_report import cost_rows
from research.calibration.threshold_methods import lift


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([0, 1, 0, 1, 1, 0])
        self.p = np.array([.6, .9, .4, .6, .3, .1])
        self.meta = pd.DataFrame({
            "accession_number":list("abcdef"),"cik":list("aabbcd"),"file_number":list("abcdef"),
            "filing_date":pd.to_datetime(["2024-01-02"]*6),
        })

    def test_alignment_and_duplicate_rejection(self):
        expect_alignment(self.meta,self.meta.copy())
        with self.assertRaises(AssertionError):
            expect_alignment(self.meta,self.meta.iloc[::-1])
        repeated = self.meta.assign(accession_number="a")
        with self.assertRaises(ValueError):
            expect_alignment(repeated,repeated)

    def test_confusion_cost_and_lift(self):
        row = score(self.y,self.p,.5)
        self.assertEqual([row[k] for k in ("tp","tn","fp","fn")],[2,2,1,1])
        self.assertEqual(row,score(self.y,self.p,.5))
        cap = lift(self.p,self.y,self.meta,[.2,.5])
        self.assertEqual(cap.filings.tolist(),[2,3])
        self.assertEqual(cap.detected.tolist(),[1,2])
        self.assertAlmostEqual(cap.iloc[0].lift,1)
        costs = cost_rows(self.y,{"model":self.p},{"model":{"default":.5}},[1,5])
        self.assertEqual(costs.query("rule == 'default'").total_cost.tolist(),[2,6])
        self.assertEqual(costs.query("rule == 'theoretical'").threshold.tolist(),[.5,1/6])

    def test_bootstrap_is_paired_and_reproducible(self):
        p = {k:self.p for k in NAMES}
        cuts = {k:{"default":.5} for k in NAMES}
        cfg = {"seed":42,"bootstrap_replicates":10}
        a,b = clustered_ci(self.y,p,self.meta.cik,cuts,cfg)
        aa,bb = clustered_ci(self.y,p,self.meta.cik,cuts,cfg)
        pd.testing.assert_frame_equal(a,aa)
        pd.testing.assert_frame_equal(b,bb)
        self.assertTrue(b[["difference","ci_lower","ci_upper"]].eq(0).all().all())

    def test_hash_rejects_modified_file(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            path=root/"asset"
            path.write_bytes(b"frozen")
            pins={"asset":final.sha256(path)}
            verify_hashes(root,pins)
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_hashes(root,pins)

    def test_refuses_to_open_outcomes_without_verified_lock(self):
        with patch.object(final,"checked_lock",side_effect=ValueError("Invalid lock")), patch.object(final,"read_tail") as read:
            with self.assertRaises(ValueError):
                final.evaluate()
            read.assert_not_called()

    @requires_scientific_artifacts(FROZEN_MANIFEST)
    def test_model_and_threshold_settings_are_read_only(self):
        self.assertNotIn(".fit(",inspect.getsource(final.prepare))
        self.assertNotIn(".fit(",inspect.getsource(final.load_pipelines))
        self.assertNotIn("cost_rules",inspect.getsource(cost_rows))
        manifest = final.read_frozen()
        for candidate in manifest["candidates"].values():
            self.assertEqual(candidate["thresholds"]["default"],.5)
            self.assertEqual(candidate["method"],"original")

    @requires_scientific_artifacts(PREPROCESSING)
    def test_maturity_and_temporal_contract(self):
        _,_,_,split,preceding = final.development()
        self.assertEqual(preceding,114296)
        test = split.iloc[-1]
        self.assertEqual(test.rows,7006)
        self.assertEqual(test.last_deadline,pd.Timestamp("2026-09-27"))
        self.assertLess(split.iloc[2].last_deadline,test.first_date)

    def test_grouped_shap_reconstruction_is_reproducible(self):
        values=np.array([[.2,-.4,.1],[.5,.1,-.2]],dtype=np.float32)
        a,names,_=aggregate(values,["historical","current","historical"])
        b,_,_=aggregate(values,["historical","current","historical"])
        self.assertEqual(names,["historical","current"])
        np.testing.assert_array_equal(a,b)
        np.testing.assert_allclose(a.sum(axis=1),values.sum(axis=1),atol=1e-7)
