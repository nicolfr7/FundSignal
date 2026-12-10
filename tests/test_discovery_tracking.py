from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from dashboard.analyses import PRIMARY, COMPARISON, database, delete, save, saved
from dashboard.discovery_ui import analyze_offer, filters, ranked, result_table, window
from dashboard.sec_client import Client, SecError
from dashboard.sec_discovery import cached_entries, catalogue, discover, examine, inventory, parse_index, pending_entries, refresh_catalogue, scan_indexes
from dashboard.sec_forms import classify
from dashboard.tracking import AMBIGUOUS, INCOMPLETE, NEGATIVE, ONGOING, POSITIVE, checks, cohort_kind, metrics, outcome, save_checks, verify
from test_sec import XML, row


HEADER = b"CIK|Company Name|Form Type|Date Filed|File Name\n"
DAY = "2024-01-02"
EMPTY = pd.DataFrame(columns=["cik", "accession_number", "file_number", "target_24m"])


def master(*entries):
    return HEADER + b"\n".join(
        f"123|Acme|{form}|20240102|edgar/data/123/0000000123-24-{number:06d}.txt".encode()
        for number, form in entries
    )


def item(anchor, identifier="test"):
    return {"id": identifier, "reference": "Acme", "source": "SEC", "filing_date": anchor["date"],
            "inputs": {"cik": anchor["cik"], "accession_number": anchor["id"]},
            "created": "2024-02-01T10:00:00+00:00", "saved_at": "2024-02-01T10:00:00+00:00",
            "scores": {PRIMARY: (.6, .3), COMPARISON: (.2, .4)}, "features": {}}


class FixtureClient:
    user_agent = "test contact"

    def __init__(self, path):
        self.path = path
        self.calls = []
        self.blocked = None

    def json(self, url, **kwargs):
        return {"directory": {"item": [{"name": "master.20240102.idx"}]}}

    def get(self, url, **kwargs):
        if url.endswith(".idx"):
            return master((1, "D"), (2, "D/A"), (3, "D"))
        sequence = int(url[-10:-4])
        self.calls.append(sequence)
        if sequence == self.blocked:
            raise SecError("HTTP 403")
        document = XML
        if sequence == 2:
            document = XML.replace(b"Type>D<", b"Type>D/A<").replace(b"Amendment>false", b"Amendment>true")
        elif sequence == 3:
            document = XML.replace(b">100</totalAmountSold>", b">0</totalAmountSold>")
        return b"\nSEC FILE NUMBER: 021-1\n<DOCUMENT><XML>" + document + b"</XML></DOCUMENT>"


class DiscoveryTests(unittest.TestCase):
    def test_ranked_navigation_keeps_search_and_opens_exact_saved_anchor(self):
        from datetime import datetime
        from zoneinfo import ZoneInfo

        from streamlit.testing.v1 import AppTest
        from dashboard.sec_forms import INITIAL
        from quick_start import ROOT, load_release, validation_sample

        frame, models = load_release()
        entries = validation_sample(frame, size=2).to_dict("records")
        rows = [{"id": entry["accession_number"].replace("-", ""), "original_accession": entry["accession_number"],
                 "name": f"Émetteur {i}", "cik": entry["cik"], "values": entry, "scope": {"ISEQUITYTYPE": 1},
                 "date": entry["filing_date"].date().isoformat(), "file": entry["file_number"], "form": "D",
                 "status": INITIAL, "reason": "", "url": "", "fetched": None} for i, entry in enumerate(entries)]
        items = [analyze_offer(row, frame, models, None, {}) for row in rows]
        today = pd.Timestamp(datetime.now(ZoneInfo("America/New_York")).date())
        bounds = window("30 derniers jours", today)
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
        app.session_state["navigation"] = "Recherche de financements"
        app.session_state["discovery-mode"] = "Financements récents"
        app.session_state["discovery-filter-mode"] = "Données locales"
        app.session_state["discovery-result"] = (("Données locales", *bounds), {"rows": rows, "new_ids": set()})
        app.session_state["discovery-batch"] = {"queue": [], "items": items, "errors": []}
        app.run()
        for expected in [items[1], items[0], items[1]]:
            app.selectbox(key="discovery-selected-analysis").set_value(expected["id"]).run()
            next(button for button in app.button if button.label == "Ouvrir cette analyse").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(app.title[0].value, "Nouvelle analyse")
            self.assertEqual(app.subheader[0].value, expected["reference"])
            self.assertTrue(any(expected["inputs"]["accession_number"] in caption.value for caption in app.caption))
            next(button for button in app.button if button.label == "Retour aux résultats de recherche").click().run()
            self.assertEqual(app.title[0].value, "Recherche de financements")
            self.assertEqual(app.radio(key="discovery-filter-mode").value, "Données locales")
            self.assertEqual(app.selectbox(key="discovery-selected-analysis").value, expected["id"])
        self.assertEqual([item["id"] for item in app.session_state["discovery-batch"]["items"]],
                         [item["id"] for item in items])
        app.checkbox(key="discovery-filter-absent").uncheck().run()
        app.selectbox(key="discovery-filter-minimum").set_value("Aucun minimum").run()
        app.multiselect(key="discovery-selected").set_value([rows[0]["id"]]).run()
        next(button for button in app.button if button.label == "Consulter la fiche de la première offre").click().run()
        self.assertEqual(app.session_state["analysis"]["id"], items[0]["id"])
        next(button for button in app.button if button.label == "Retour aux résultats de recherche").click().run()
        items[0]["versions"] = {}
        app.session_state["discovery-batch"] = {"queue": [], "items": items, "errors": []}
        app.session_state["explanation_id"] = None
        app.run()
        app.selectbox(key="discovery-selected-analysis").set_value(items[0]["id"]).run()
        next(button for button in app.button if button.label == "Ouvrir cette analyse").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Impossible d’afficher l’analyse du dépôt sélectionné" in error.value for error in app.error))

    def test_search_interface_keeps_partial_catalogue_usable_after_denial(self):
        from streamlit.testing.v1 import AppTest
        from quick_start import ROOT

        class BlockedIndex(FixtureClient):
            def json(self, url, **kwargs):
                return {"directory": {"item": [{"name": "master.20240102.idx"}, {"name": "master.20240103.idx"}]}}

            def get(self, url, **kwargs):
                if url.endswith("master.20240103.idx"):
                    raise SecError("HTTP 403")
                if url.endswith(".idx") and not url.endswith("master.20240102.idx"):
                    raise SecError("HTTP 404")
                return super().get(url, **kwargs)

        with TemporaryDirectory() as root:
            path = Path(root) / "state.sqlite"
            client = BlockedIndex(path)
            with patch("dashboard.discovery_ui.Client", return_value=client):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
                app.button(key="page-3").click().run()
                app.radio(key="discovery-mode").set_value("Financements récents").run()
                app.selectbox(key="discovery-filter-period").set_value("Période personnalisée").run()
                app.date_input(key="discovery-filter-dates").set_value((date(2024, 1, 2), date(2024, 1, 3))).run()
                button = next(b for b in app.button if b.label == "Rechercher les financements récents")
                button.click().run()
                self.assertFalse(app.exception)
                self.assertEqual(client.calls, [])
                self.assertTrue(any("Les 3 dépôts déjà recensés sont conservés" in w.value for w in app.warning))
                button = next(b for b in app.button if b.label == "Continuer avec les index déjà récupérés")
                button.click().run()
                self.assertEqual(client.calls, [])
                self.assertTrue(any("Aucun document supplémentaire exploitable" in cap.value for cap in app.caption))
                button = next(b for b in app.button if b.label == "Reprendre les téléchargements EDGAR")
                button.click().run()
                self.assertFalse(app.exception)
                self.assertEqual(sorted(client.calls), [1, 2, 3])
                self.assertTrue(any("3 documents examinés avec succès" in m.value for m in app.markdown))

    def test_december_index_denial_preserves_4204_and_resumes_from_cache(self):
        days = ["20261112", "20261113", "20261116", "20261117", "20261118", "20261119",
                "20261120", "20261123", "20261124", "20261125", "20261127", "20261130",
                "20261201", "20261202", "20261203", "20261204", "20261207", "20261208",
                "20261209", "20261210"]

        class IndexDenial(FixtureClient):
            def __init__(self, path):
                super().__init__(path)
                self.index_calls = []

            def json(self, url, **kwargs):
                return {"directory": {"item": [{"name": f"master.{day}.idx"} for day in days]}}

            def get(self, url, **kwargs):
                if url.endswith(".idx"):
                    day = url[-12:-4]
                    self.index_calls.append(day)
                    if day == "20261207":
                        raise SecError("HTTP 403")
                    index = days.index(day)
                    group = range(index * 280 + 1, min(index * 280 + 281, 4205))
                    return master(*((n, "D") for n in group)).replace(b"20240102", day.encode())
                return super().get(url, **kwargs)

        with TemporaryDirectory() as root:
            path = Path(root) / "december.sqlite"
            client = IndexDenial(path)
            lo, hi = "2026-11-11", "2026-12-10"
            denied = discover(client, lo, hi)
            self.assertEqual((denied["examined"], denied["completed"], len(denied["days"])), (4204, 0, 16))
            self.assertEqual(client.calls, [])
            self.assertEqual(client.index_calls, days[:17])
            index = catalogue(path, lo, hi)
            candidate = pending_entries(inventory(path, index))[0]
            body = b"\nSEC FILE NUMBER: 021-1\n<DOCUMENT><XML>" + XML + b"</XML></DOCUMENT>"
            with database(path) as conn:
                conn.execute("CREATE TABLE sec_http (url TEXT PRIMARY KEY, body BLOB, fetched REAL, etag TEXT, modified TEXT)")
                conn.execute("INSERT INTO sec_http VALUES (?,?,0,NULL,NULL)", ("https://www.sec.gov/Archives/" + candidate["path"], body))
            with patch("requests.Session.get", side_effect=AssertionError("cache-only mode sent a request")):
                local_only = discover(client, lo, hi)
            self.assertEqual((local_only["examined"], local_only["completed"]), (4204, 1))
            restarted = IndexDenial(path)
            state = inventory(path, catalogue(path, lo, hi))
            retrieved, attempted, stopped = examine(restarted, pending_entries(state)[:100])
            self.assertEqual((len(retrieved), attempted, stopped), (100, 100, False))
            self.assertEqual(restarted.index_calls, [])
            self.assertEqual(len(set(restarted.calls)), 100)
            reopened = inventory(path, catalogue(path, lo, hi), rows=True)
            self.assertEqual((reopened["completed"], reopened["pending"]), (101, 4103))
            self.assertEqual(len({record["id"] for record in reopened["rows"]}), 101)

    def test_persistent_catalogue_and_hundred_document_resume(self):
        class LongerSearch(FixtureClient):
            def get(self, url, **kwargs):
                if url.endswith(".idx"):
                    return master(*((n, "D/A" if n == 2 else "D") for n in range(1, 126)))
                if int(url[-10:-4]) == self.blocked:
                    raise KeyboardInterrupt
                return super().get(url, **kwargs)

        with TemporaryDirectory() as root:
            path = Path(root) / "catalogue.sqlite"
            client = LongerSearch(path)
            index = refresh_catalogue(client, DAY, DAY)
            planned = pending_entries(inventory(path, index))
            first, count, stopped = examine(client, planned[:100])
            self.assertEqual((len(first), count, stopped), (100, 100, False))
            client.blocked = 23
            with self.assertRaises(KeyboardInterrupt):
                examine(client, planned[100:])
            restarted = LongerSearch(path)
            index = catalogue(path, DAY, DAY)
            progress = inventory(path, index)
            self.assertEqual((progress["examined"], progress["completed"], progress["pending"]), (125, 102, 23))
            pending = pending_entries(progress)
            self.assertEqual(pending[0]["id"][-6:], "000023")
            examine(restarted, pending)
            self.assertEqual(inventory(path, index)["completed"], 125)
            self.assertEqual(len(restarted.calls), len(set(restarted.calls)))
            self.assertFalse(first & {entry["id"] for entry in pending})

    def test_daily_availability_distinguishes_publication_404_and_weekend(self):
        class MissingIndex(FixtureClient):
            def get(self, url, **kwargs):
                if "20240103" in url:
                    return HEADER
                if "20240104" in url:
                    raise SecError("HTTP 404")
                if "20240105" in url:
                    raise SecError("Impossible de joindre EDGAR.")
                return super().get(url, **kwargs)

        with TemporaryDirectory() as root:
            client = MissingIndex(Path(root) / "state.sqlite")
            _, days, errors, status = scan_indexes(client, pd.Timestamp(DAY), pd.Timestamp("2024-01-06"),
                                                   probe_missing=True)
            self.assertIn(DAY, days)
            self.assertIn("2024-01-03", days)
            self.assertIn("aucun Form", status["2024-01-03"])
            self.assertIn("404", status["2024-01-04"])
            self.assertIn("Impossible", status["2024-01-05"])
            self.assertIn("non ouvré", status["2024-01-06"])
            self.assertNotIn("2024-01-04", days)
            self.assertEqual(len(errors), 2)

    def test_search_page_defaults_and_offline_mode(self):
        from streamlit.testing.v1 import AppTest
        from quick_start import ROOT

        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        app.button(key="page-3").click().run()
        app.radio(key="discovery-mode").set_value("Financements récents").run()
        self.assertEqual(app.selectbox(key="discovery-filter-period").value, "30 derniers jours")
        self.assertEqual(app.selectbox(key="discovery-filter-minimum").value, "1 million USD")
        self.assertTrue(app.checkbox(key="discovery-filter-eligible").value)
        self.assertTrue(app.checkbox(key="discovery-filter-absent").value)
        app.radio(key="discovery-filter-mode").set_value("Données locales").run()
        next(button for button in app.button if button.label == "Rechercher les financements récents").click().run()
        self.assertFalse(app.exception)

    def test_index_and_windows(self):
        indexes = parse_index(master((1, "D"), (2, "D/A"), (3, "4")), DAY)
        self.assertEqual([x["form"] for x in indexes.values()], ["D", "D/A"])
        self.assertEqual([x["date"] for x in indexes.values()], [DAY, DAY])
        today = pd.Timestamp("2026-12-09")
        self.assertEqual(window("7 derniers jours", today), (date(2026, 12, 3), date(2026, 12, 9)))
        self.assertEqual(window("30 derniers jours", today), (date(2026, 11, 10), date(2026, 12, 9)))
        with self.assertRaises(SecError):
            parse_index(b"unrecognized", DAY)

    def test_partial_resume_and_persisted_deduplication(self):
        with TemporaryDirectory() as root:
            client = FixtureClient(Path(root) / "state.sqlite")
            first = discover(client, DAY, DAY, limit=1)
            self.assertEqual((first["examined"], first["downloaded"], first["pending"]), (3, 1, 2))
            client.blocked = 2
            blocked = discover(client, DAY, DAY)
            self.assertEqual((len(blocked["document_errors"]), blocked["pending"]), (1, 2))
            client.blocked = None
            last = discover(client, DAY, DAY)
            self.assertEqual((len(last["rows"]), last["pending"]), (3, 0))
            self.assertEqual(last["days"], [DAY])
            self.assertEqual(discover(client, DAY, DAY)["downloaded"], 0)
            self.assertEqual(client.calls, [3, 2, 2, 1])
            self.assertEqual(discover(client, "2024-01-03", "2024-01-05")["rows"], [])

    def test_filters_keep_unknown_distinct_and_compare_offer_identity(self):
        records = classify([row(1, DAY, file="021-1", amount=2_000_000),
                            row(2, DAY, file="021-2", amount=3_000_000),
                            row(3, DAY, file="021-3", amount="unknown")])
        original = pd.DataFrame([{"cik": "123", "accession_number": "0000000123-24-000099", "file_number": "021-1"}])
        table = result_table(records, original, {records[1]["id"]}, pd.Timestamp("2024-02-01"))
        self.assertEqual(filters(table, 1_000_000, ["Biotechnology"]).Accession.tolist(), [records[1]["id"]])
        self.assertEqual(len(filters(table, None, eligible=False, absent=False)), 3)
        self.assertEqual(len(filters(table, 0, eligible=False, absent=False)), 2)


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.anchor = row(1, DAY)
        self.sample = item(self.anchor)

    def evaluate(self, records, *, coverage="2027-01-01", today=date(2027, 1, 2), original=EMPTY):
        return outcome(self.sample, original, classify([self.anchor, *records]), coverage, None, today=today)

    def test_temporal_bounds_amendments_and_exclusions(self):
        same = row(2, DAY, file="021-same")
        amendment = row(3, "2024-06-01", "D/A")
        outside = row(4, "2026-01-03", file="021-after")
        excluded = row(5, "2025-01-02", file="021-zero", amount=0)
        self.assertEqual(self.evaluate([same, amendment, outside, excluded])["status"], NEGATIVE)
        boundary = row(6, "2026-01-02", file="021-final")
        result = self.evaluate([boundary])
        self.assertEqual((result["status"], result["event"]), (POSITIVE, "2026-01-02"))

    def test_ongoing_positive_uncertain_and_archived_value(self):
        today = date(2025, 1, 1)
        self.assertEqual(self.evaluate([], today=today)["status"], ONGOING)
        self.assertEqual(self.evaluate([], coverage="2024-03-01")["status"], INCOMPLETE)
        uncertain = row(7, "2024-06-01", file="021-unknown", amount="unknown")
        self.assertEqual(self.evaluate([uncertain])["status"], AMBIGUOUS)
        positive = row(8, "2024-06-01", file="021-next")
        original = pd.DataFrame([{"cik": "123", "accession_number": self.anchor["id"], "target_24m": 0}])
        result = self.evaluate([positive], today=today, original=original)
        self.assertEqual((result["status"], result["target"], result["archived"], result["complete"]),
                         (POSITIVE, 1, 0, False))
        self.assertEqual(original.target_24m.iloc[0], 0)

    def test_migration_persistence_immutable_scores_and_mature_cohorts(self):
        import sqlite3
        with TemporaryDirectory() as root:
            path = Path(root) / "prior.sqlite"
            with closing(sqlite3.connect(path)) as old, old:
                old.execute("CREATE TABLE analyses (id TEXT PRIMARY KEY, created TEXT NOT NULL, payload TEXT NOT NULL)")
            with patch("dashboard.analyses.datetime") as clock:
                clock.now.return_value = pd.Timestamp("2024-02-01T10:00:00Z")
                save([self.sample], path)
            edited = {**self.sample, "scores": {PRIMARY: (.1, .3), COMPARISON: (.9, .4)}}
            save([edited], path)
            reopened = saved(path)
            self.assertEqual(reopened[0]["scores"][PRIMARY], [.6, .3])
            following = row(9, "2024-06-01", file="021-next")
            partial = self.evaluate([following], today=date(2025, 1, 1))
            save_checks({"test": partial}, path)
            self.assertEqual(metrics(reopened, checks(path), PRIMARY, prospective_only=True)["n"], 0)
            final = self.evaluate([following])
            save_checks({"test": final}, path)
            self.assertEqual(metrics(reopened, checks(path), PRIMARY, prospective_only=True)["matrice TN/FP/FN/TP"], [0, 0, 0, 1])
            self.assertEqual(metrics(reopened, checks(path), PRIMARY, prospective_only=False)["n"], 0)
            delete("test", path=path)
            self.assertEqual(checks(path), {})

    def test_refresh_reuses_issuer_and_keeps_rows_independent(self):
        with TemporaryDirectory() as root:
            client = FixtureClient(Path(root) / "state.sqlite")
            with patch("dashboard.tracking.synchronize") as sync:
                refreshed = verify([self.sample, item(self.anchor, "second")], EMPTY, client)
            self.assertEqual(set(refreshed), {"test", "second"})
            sync.assert_called_once()

    def test_active_horizon_does_not_make_an_unverified_registration_prospective(self):
        self.assertEqual(cohort_kind(self.sample, None), "unverified")
        ambiguous = self.evaluate([], coverage="2024-01-03", today=date(2025, 1, 1))
        self.assertEqual(cohort_kind(self.sample, ambiguous), "unverified")
        observed = self.evaluate([row(12, "2024-01-25", file="021-next")], today=date(2025, 1, 1))
        self.assertEqual(cohort_kind(self.sample, observed), "historical")
        legacy = {key: value for key, value in self.sample.items() if key != "saved_at"}
        self.assertEqual(cohort_kind(legacy, self.evaluate([], today=date(2025, 1, 1))), "unverified")

    def test_batch_scores_prepared_anchor_and_ranking(self):
        from quick_start import load_release, validation_sample
        frame, models = load_release()
        anchor = validation_sample(frame, size=1).iloc[0]
        identity = anchor["accession_number"]
        row_info = {"cik": anchor["cik"], "name": "Validation", "date": str(anchor["filing_date"])[:10],
                    "id": identity.replace("-", ""), "original_accession": identity}
        result = analyze_offer(row_info, frame, models, None, {})
        self.assertAlmostEqual(result["scores"][PRIMARY][0], .553648, places=6)
        self.assertAlmostEqual(result["scores"][COMPARISON][0], .535372, places=6)
        ranks = ranked([result])
        self.assertTrue(ranks.Concordance.iloc[0])
        self.assertEqual(ranks["Date du dépôt"].iloc[0], row_info["date"])
