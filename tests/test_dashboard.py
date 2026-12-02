import unittest

from scipy.special import expit
from streamlit.testing.v1 import AppTest

from dashboard.data_loader import display_sample, filter_filings, validation_cohort, validation_row
from dashboard.model_loader import explain, probabilities, reproduce
from dashboard.presentation_mode import outline
from quick_start import ROOT, load_release


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame, cls.models = load_release()

    def test_preview_omits_identifiers_and_respects_filters(self):
        selected = filter_filings(self.frame, (2020, 2021), [], [], True)
        self.assertGreater(len(selected), 15)
        self.assertTrue(selected.filing_year.between(2020, 2021).all())
        self.assertTrue(selected.previous_round_count.gt(0).all())
        preview = display_sample(selected)
        self.assertEqual(len(preview), 15)
        self.assertFalse({"cik", "accession_number", "filing_date"} & set(preview))

    def test_portable_and_validation_predictions(self):
        cohort = validation_cohort(self.frame)
        self.assertGreater(len(cohort), 1)
        self.assertEqual(validation_row(self.frame, 0).index[0], cohort.index[0])
        with self.assertRaises(IndexError):
            validation_row(self.frame, len(cohort))
        outputs = probabilities(self.models, validation_row(self.frame))
        self.assertEqual(set(outputs), {"l1_selected", "top_20"})
        self.assertAlmostEqual(outputs["l1_selected"][0], 0.553648, places=6)
        for key, (probability, threshold) in outputs.items():
            self.assertTrue(0 <= probability <= 1)
            self.assertEqual(threshold, self.models[key][1])

    def test_shap_reconstructs_both_probabilities(self):
        row = validation_row(self.frame)
        for key, (pipeline, _) in self.models.items():
            with self.subTest(model=key):
                base, margin, score, groups, blocks = explain(pipeline, row)
                self.assertAlmostEqual(base + groups.sum(), margin)
                self.assertAlmostEqual(groups.sum(), blocks.sum())
                self.assertAlmostEqual(expit(margin), score, places=6)
                self.assertAlmostEqual(probabilities(self.models, row)[key][0], score)

    def test_holdout_replays_archived_values(self):
        rows, events, metrics, matched = reproduce(self.frame, self.models)
        self.assertEqual((rows, events), (7006, 1346))
        self.assertTrue(matched)
        self.assertEqual(set(metrics.model), set(self.models))

    def test_live_widget_runs_real_inference(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
        app.query_params["page"] = "13"
        app.run()
        next(button for button in app.button if button.label == "Calculer les deux prédictions").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual({metric.label for metric in app.metric}, {"XGBoost L1", "XGBoost Top-20"})

    def test_all_exploration_routes_render(self):
        from app import EXPLORE

        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        for i, (title, _, _) in enumerate(EXPLORE, 1):
            with self.subTest(page=title):
                app.button(key=f"page-{i}").click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)

    def test_guided_navigation_and_projection(self):
        self.assertEqual(len(outline()), 28)
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
        app.query_params.update({"mode": "soutenance", "section": "14", "projection": "1"})
        app.run()
        next(button for button in app.button if button.label == "Suivant").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.query_params["section"], "15")
        self.assertEqual(app.query_params["projection"], "1")
        next(toggle for toggle in app.toggle if toggle.label == "Annexes").set_value(True).run()
        next(select for select in app.selectbox if select.label == "Accès direct").set_value(28).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(app.query_params["section"], "28")
        app.radio[0].set_value("Exploration").run()
        app.radio[0].set_value("Soutenance").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.query_params["section"], "28")
