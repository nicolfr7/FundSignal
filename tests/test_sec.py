import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from dashboard.sec_analysis import provenance, reconstruct
from dashboard.sec_client import Client, SecError, accession
from dashboard.sec_codex import verified_hints
from dashboard.sec_forms import AMENDMENT, DUPLICATE, EXCLUDED, INITIAL, REVIEW, classify, xml_record
from dashboard.sec_store import local_search, rank, read, synchronize

XML = b"""<edgarSubmission><headerData><submissionType>D</submissionType></headerData>
<primaryIssuer><cik>0000000123</cik><entityName>Acme Venture, Inc.</entityName>
<yearOfInc><withinFiveYears>true</withinFiveYears><value>2023</value></yearOfInc>
</primaryIssuer><offeringData><industryGroup><industryGroupType>Biotechnology</industryGroupType></industryGroup>
<typeOfFiling><newOrAmendment><isAmendment>false</isAmendment></newOrAmendment>
<dateOfFirstSale><value>2024-01-01</value></dateOfFirstSale></typeOfFiling>
<typesOfSecuritiesOffered><isEquityType>true</isEquityType></typesOfSecuritiesOffered>
<businessCombinationTransaction><isBusinessCombinationTransaction>false</isBusinessCombinationTransaction>
</businessCombinationTransaction><offeringSalesAmounts><totalAmountSold>100</totalAmountSold></offeringSalesAmounts>
</offeringData></edgarSubmission>"""


def entry(index, date, form="D", file="021-1"):
    return {"accessionNumber": f"0000000123-24-{index:06d}", "form": form, "filingDate": date,
            "fileNumber": file, "primaryDocument": "primary_doc.xml"}


def row(index, date, form="D", file="021-1", amount=100):
    item = entry(index, date, form, file)
    document = XML.replace(b"<submissionType>D<", f"<submissionType>{form}<".encode())
    document = document.replace(b">100</totalAmountSold>", f">{amount}</totalAmountSold>".encode())
    if form == "D/A":
        document = document.replace(b"<isAmendment>false", b"<isAmendment>true")
    return xml_record(document, item, "123", "https://www.sec.gov/form.xml")


class SecTests(unittest.TestCase):
    def test_exact_cik_prefers_current_verified_legal_name(self):
        from dashboard.sec_ui import combined_search
        old = [{"cik": "123", "name": "Ancienne raison sociale", "aliases": []}]
        with patch("dashboard.sec_ui.local_search", return_value=old), patch("dashboard.sec_ui.Client") as client:
            client.return_value.search.return_value = [{"cik": "0000000123", "name": "Nom actuel", "formerNames": []}]
            results, messages = combined_search("123", False)
        self.assertEqual(messages, [])
        self.assertEqual(results[0]["name"], "Nom actuel")
        self.assertEqual(results[0]["aliases"], ["Ancienne raison sociale"])

    def test_future_and_mature_dynamic_targets_remain_unlabelled(self):
        from dashboard.sec_ui import target_status, UNCOMPUTED, UNOBSERVED
        target = pd.Series([0.0, float("nan"), float("nan")])
        status = target_status(pd.Series(["2021-01-01", "2021-01-01", "2099-01-01"]), target)
        self.assertEqual(status.tolist(), ["Connue", UNCOMPUTED, UNOBSERVED])
        self.assertTrue(pd.isna(target.iloc[1:]).all())

    def test_company_lookup_alias_typo_and_homonyms(self):
        choices = [{"cik": "123", "name": "Acme Venture, Inc.", "aliases": ["Orchid Bio Inc."]},
                   {"cik": "124", "name": "Acme Venture LLC", "aliases": []}]
        for value in ("ACME VENTURE", "Acme Ven", "Acme Ventur"):
            self.assertEqual(len(rank(value, choices)), 2)
        self.assertEqual(rank("Orchid Bio", choices)[0]["cik"], "123")
        self.assertEqual(rank("0000000124", choices)[0]["cik"], "124")
        self.assertEqual(rank("Inconnu XYZ", choices), [])

    def test_classification_separates_initial_repeats_and_amendments(self):
        items = [row(1, "2024-01-02"), row(2, "2024-02-02", "D/A", amount=300),
                 row(3, "2024-03-02"), row(4, "2024-04-02", "D/A", "021-unknown"),
                 row(5, "2024-05-02", file="021-no-sale", amount=0)]
        results = classify(items)
        self.assertEqual([x["status"] for x in results], [INITIAL, AMENDMENT, DUPLICATE, REVIEW, EXCLUDED])
        self.assertIn("Montant vendu nul", results[-1]["reason"])
        self.assertIn("rattachement", results[3]["reason"])
        self.assertIn("Même émetteur", results[2]["reason"])
        self.assertEqual(results[0]["values"]["amount_sold"], 100)
        self.assertEqual(results[0]["values"]["incorporation_age_category"], "withinFiveYears")
        self.assertEqual(results[0]["values"]["includes_debt"], 0)
        self.assertEqual(accession("0000000123-24-000001"), results[0]["id"])

    def test_explicit_indefinite_is_kept_separate_from_missing(self):
        body = XML.replace(b"<totalAmountSold>100", b"<totalOfferingAmount>Indefinite</totalOfferingAmount><totalAmountSold>100")
        observed = xml_record(body, entry(1, "2024-01-02"), "123", "https://www.sec.gov/form.xml")
        self.assertIsNone(observed["values"]["offering_amount"])
        self.assertEqual(observed["indefinite"], ["offering_amount"])

    def test_no_retroactive_use_of_amendments_or_future_filings(self):
        rows = classify([row(1, "2024-01-02"), row(2, "2024-02-02", file="021-2"),
                         row(3, "2024-03-02", "D/A", amount=500), row(4, "2024-04-02", file="021-3")])
        original = pd.DataFrame({key: [None] for key in ("industry", "entity_type", "state_or_country",
                                "incorporation_jurisdiction", "incorporation_age_category", "revenue_range")})
        fresh, _, trace = reconstruct(rows[1], rows, original, "2024-07-01", None)
        self.assertEqual(fresh.previous_reported_funding.iloc[0], 100)
        self.assertEqual(fresh.previous_round_count.iloc[0], 1)
        self.assertEqual(len(trace["history"]), 1)
        self.assertNotIn("target_24m", fresh)
        changed, _, _ = reconstruct(rows[1], rows, original, "2024-07-01", None, {"amount_sold": 120})
        self.assertEqual(changed.previous_reported_funding.iloc[0], 100)
        self.assertEqual(changed.amount_sold.iloc[0], 120)
        self.assertEqual(provenance(rows[1], changed, {"amount_sold": 120})
                         .set_index("Variable").loc["amount_sold", "Nature"], "Saisie utilisateur")
        with self.assertRaises(SecError):
            reconstruct(rows[1], rows, original, "2024-01-01", None)
        ambiguous = classify([row(1, "2024-01-02"), row(2, "2024-02-02", file="021-2"), row(3, "2024-02-02", file="021-3")])
        with self.assertRaisesRegex(SecError, "même jour"):
            reconstruct(ambiguous[1], ambiguous, original, "2024-07-01", None)

    def test_incremental_sync_and_reopening(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "state.sqlite"
            original = pd.DataFrame({"cik": ["123"], "accession_number": [entry(1, "2024-01-02")["accessionNumber"]]})

            class Transport:
                calls = []

                def company(self, identifier, **_):
                    return {"cik": identifier, "name": "Acme Venture, Inc."}

                def filings(self, company, **_):
                    entries = (entry(1, "2024-01-02"), entry(2, "2024-02-02", file="021-2"),
                               entry(3, "2024-03-02", form="D/A"))
                    return {accession(e["accessionNumber"]): e for e in entries}

                def document(self, identifier, item, **_):
                    self.calls.append(item["accessionNumber"])
                    xml = XML if item["form"] == "D" else XML.replace(b"<submissionType>D<", b"<submissionType>D/A<").replace(
                        b"<isAmendment>false", b"<isAmendment>true")
                    return xml, "https://www.sec.gov/test.xml"

            transport = Transport()
            transport.path = path
            first = synchronize(transport, "123", original)
            self.assertEqual((first["total"], first["original"], first["new"], first["new_offerings"]), (3, 1, 2, 1))
            second = synchronize(transport, "123", original)
            self.assertEqual((second["new"], second["dynamic"], len(transport.calls)), (0, 2, 3))
            self.assertEqual(len(read("000123", path)), 3)
            self.assertEqual(local_search("Acme", path)[0]["cik"], "123")
            synchronize(transport, "123", original, force=True)
            self.assertEqual(len(transport.calls), 6)

    def test_network_offline_rate_limit_and_historical_list(self):
        from unittest.mock import MagicMock
        import requests
        with TemporaryDirectory() as folder:
            session = MagicMock()
            client = Client(Path(folder) / "state.sqlite", "FundSignal QA test@example.org", session)
            session.get.side_effect = requests.Timeout
            with self.assertRaisesRegex(SecError, "joindre"):
                client.company("123")
            session.get.side_effect = None
            session.get.return_value.status_code = 403
            with self.assertRaisesRegex(SecError, "403"):
                client.company("123")
            session.get.return_value.status_code = 429
            with self.assertRaisesRegex(SecError, "Limite"):
                client.company("123")
            first = entry(1, "2024-01-02")
            following = entry(2, "2024-04-02", "D/A")
            with patch.object(client, "json", return_value={key: [value] for key, value in first.items()}):
                result = client.filings({"cik": "123", "filings": {"recent": {key: [value] for key, value in following.items()},
                                        "files": [{"name": "CIK0000000123-submissions-001.json"}]}})
            self.assertEqual(len(result), 2)
            self.assertEqual(client.filings({"filings": {"recent": {key: [] for key in first}}}), {})

    def test_codex_disabled_failure_timeout_and_verification(self):
        from unittest.mock import Mock
        verifier = Mock()
        with patch("dashboard.sec_codex.executable", return_value=None), self.assertRaises(SecError):
            verified_hints("Acme", verifier)
        run = subprocess.CompletedProcess([], 0, "Logged in using ChatGPT", "")

        def fake(command, timeout, **kwargs):
            if "login" in command:
                return run
            Path(command[command.index("-o") + 1]).write_text(json.dumps({"ciks": ["123", "124"]}), encoding="utf-8")
            return run

        with patch("dashboard.sec_codex.executable", return_value="codex"):
            with patch("dashboard.sec_codex.invoke", return_value=subprocess.CompletedProcess([], 1, "", "")), self.assertRaises(SecError):
                verified_hints("Acme", verifier)
            with patch("dashboard.sec_codex.invoke", side_effect=[run, subprocess.CompletedProcess([], 1, "", "")]), self.assertRaises(SecError):
                verified_hints("Acme", verifier)
            with patch("dashboard.sec_codex.subprocess.run", side_effect=subprocess.TimeoutExpired("codex", 1)), self.assertRaises(SecError):
                verified_hints("Acme", verifier)
            with patch("dashboard.sec_codex.invoke", side_effect=[run, run]), self.assertRaises(SecError):
                verified_hints("Acme", verifier)
            verifier.company.side_effect = [{"cik": "123"}, SecError("Introuvable")]
            with patch("dashboard.sec_codex.invoke", side_effect=fake):
                self.assertEqual(verified_hints("Acme", verifier), [{"cik": "123"}])
