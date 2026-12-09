import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd

from scipy.special import expit
from streamlit.testing.v1 import AppTest

from dashboard.data_loader import display_sample, filter_filings, validation_cohort, validation_row
from dashboard.analyses import contributions, csv_bytes, delete, record, save, saved
from dashboard.batch import parse, score
from dashboard.export import report
from dashboard.features import KNOWN, NO_HISTORY, UNKNOWN, build
from dashboard.labels import categories
from dashboard.workspace import NAV
from quick_start import predictors
from dashboard.model_loader import explain, probabilities, reproduce
from quick_start import ROOT, load_release


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame, cls.models = load_release()

    def test_french_display_does_not_change_raw_precision(self):
        from dashboard.presentation import date_fr, display_frame, percentage
        raw = pd.DataFrame({"Offert (USD)": [1_234_567.89], "Date du dépôt": ["2024-01-02"], "Score L1": [.553648]})
        shown = display_frame(raw)
        self.assertEqual(shown["Offert (USD)"].iloc[0], "1 234 567,89 USD")
        self.assertEqual(shown["Date du dépôt"].iloc[0], "02/01/2024")
        self.assertEqual(raw["Score L1"].iloc[0], .553648)
        self.assertEqual(percentage(.30275804), "30,28 %")
        self.assertEqual(date_fr(None), "Non disponible")

    def test_quality_reads_fitted_model_transformers(self):
        from dashboard.model_details import quality
        row = validation_row(self.frame).copy()
        row["company_age"] = np.nan
        item = record(row, "Contrôle", row.filing_date.iloc[0], "Dataset", self.models)
        for key, (pipeline, _) in self.models.items():
            with self.subTest(model=key):
                trace = quality(item, pipeline).set_index("Code")
                self.assertEqual(trace.at["company_age", "Traitement"], "Médiane apprise")
                self.assertEqual(trace.at["company_age", "NaN natif"], "Non transmis")
                self.assertEqual(trace.at["filing_year", "Utilisée"], "Non")
                self.assertTrue(np.isfinite(pipeline[:-1].transform(predictors(row))).all())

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

    def declared(self, **overrides):
        return {"eligible": True, "filing_date": "2021-06-03", "sale_date": "2021-06-01",
                "industry": "Biotechnology", "amount_sold": 120, "investor_count": 3,
                "history_status": NO_HISTORY, **overrides}

    def test_build_manual_conventions(self):
        known = self.declared(history_status=KNOWN, sales_commission=150,
                              has_nonaccredited_investors=0, offering_unavailable=True)
        history = [{"date": "2020-06-03", "amount": amount} for amount in (30, 60)]
        row, warnings = build(known, history, categories(self.frame))
        value = row.iloc[0]
        self.assertEqual((value.filing_year, value.filing_month, value.days_from_first_sale_to_filing), (2021, 6, 2))
        self.assertEqual((value.previous_round_count, value.previous_reported_funding, value.previous_average_round_amount),
                         (2, 90, 45))
        self.assertEqual((value.average_investment, value.nonaccredited_investor_count), (40, 0))
        self.assertEqual(value.commission_share, 1.25)
        self.assertEqual(value.offering_amount_unavailable, 1)
        self.assertTrue(np.isnan(value.previous_single_round_amount))
        self.assertTrue(np.isnan(value.funding_growth_rate))
        self.assertTrue(np.isnan(value.amount_remaining))
        self.assertEqual(len(warnings), 2)
        first, _ = build(self.declared(), [], categories(self.frame))
        self.assertEqual(first.days_since_first_observed_round.iloc[0], 0)
        self.assertTrue(np.isnan(first.days_since_last_round.iloc[0]))

    def test_manual_rejects_bad_inputs(self):
        options = categories(self.frame)
        for overrides, history in (
            ({"history_status": UNKNOWN}, []),
            ({"sale_date": "2021-06-04"}, []),
            ({"nonaccredited_investor_count": 4}, []),
            ({"amount_sold": -1}, []),
            ({"history_status": KNOWN}, [{"date": "2021-06-03", "amount": 40}]),
            ({"offering_unavailable": True, "offering_amount": 200}, []),
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                build(self.declared(**overrides), history, options)

    def test_prepared_and_simplified_imports(self):
        raw = validation_row(self.frame)
        valid, errors = parse(raw.to_csv(index=False).encode(), True, categories(self.frame))
        self.assertEqual((len(valid), len(errors)), (1, 0))
        self.assertAlmostEqual(score(valid, self.models)[0]["scores"]["l1_selected"][0], 0.553648, places=6)
        csv = pd.DataFrame([self.declared(eligible=1), self.declared(eligible=1, history_status=UNKNOWN)])
        valid, errors = parse(csv.to_csv(index=False).encode(), False, categories(self.frame))
        self.assertEqual((len(valid), len(errors)), (1, 1))
        self.assertIn(b"'=1+1", csv_bytes(pd.DataFrame({"Ref": ["=1+1"]})))

    def test_pdf_and_sqlite_lifecycle(self):
        row = validation_row(self.frame)
        item = record(row, "Dépôt vérifié", row.filing_date.iloc[0], "Dataset", self.models)
        explanation = contributions(item, self.models)
        self.assertTrue(report(item, explanation, lambda value, key=None: str(value)).startswith(b"%PDF-"))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "history.sqlite"
            save([item, item], path)
            self.assertEqual(len(saved(path)), 1)
            reopened = saved(path)[0]
            self.assertEqual(reopened["versions"], item["versions"])
            self.assertEqual(reopened["scores"]["l1_selected"][0], item["scores"]["l1_selected"][0])
            self.assertEqual(reopened["features"], item["features"])
            delete(item["id"], path=path)
            self.assertEqual(saved(path), [])
            save([item], path)
            delete(path=path)
            self.assertEqual(saved(path), [])

    def test_all_six_pages_render(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertEqual(app.title[0].value, NAV[0])
        self.assertEqual([button.label for button in app.sidebar.button], list(NAV))
        for i, title in enumerate(NAV, 1):
            with self.subTest(page=title):
                app.button(key=f"page-{i}").click().run()
                self.assertEqual(app.title[0].value, title)
                self.assertFalse(app.exception)
                self.assertFalse(app.error)

    def test_submit_and_edit_manual_analysis(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        app.button(key="page-2").click().run()
        app.radio(key="manual-initial-history_status").set_value(NO_HISTORY)
        app.date_input(key="manual-initial-filing_date").set_value(date(2021, 6, 3))
        app.date_input(key="manual-initial-sale_date").set_value(date(2021, 6, 1))
        app.selectbox(key="manual-initial-industry").set_value("Biotechnology")
        app.number_input(key="manual-initial-amount_sold").set_value(120.0)
        app.checkbox(key="manual-initial-eligible").set_value(True)
        app.run()
        next(button for button in app.button if button.label == "Analyser le financement").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual({metric.label for metric in app.metric}, {"XGBoost L1", "XGBoost Top-20", "Écart L1 − Top-20"})
        next(button for button in app.button if button.label == "Modifier les informations").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(next(widget.value for widget in app.number_input if widget.label == "Montant vendu (USD)"), 120)
