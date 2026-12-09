"""Translate published Form D XML and quarterly tables to source records."""
from datetime import date
import re
import xml.etree.ElementTree as ET

import pandas as pd

from research.data_preparation.build_ml_dataset import CAT, FLAGS, NUM
from dashboard.sec_client import ARCHIVES, SecError, accession, cik, utc

INITIAL = "Nouvelle offre éligible"
AMENDMENT = "Modification d’une offre existante"
REVIEW = "Vérification requise"
EXCLUDED = "Hors périmètre"
DUPLICATE = "Dépôt initial répété pour la même offre"
ORIGINAL = "Dataset original"
DYNAMIC = "Stockage dynamique"


def flag(value):
    value = str(value).strip().lower()
    if value in ("true", "1", "y", "yes", "t"):
        return 1
    if value in ("false", "0", "n", "no", "f"):
        return 0
    return None


def amount(value):
    value = pd.to_numeric(str(value).replace(",", ""), errors="coerce")
    return float(value) if pd.notna(value) and 0 <= value < float("inf") else None


def iso(value):
    return date.fromisoformat(str(value)[:10]).isoformat()


def from_columns(raw, url, method):
    values = {output: str(raw[key]).strip() if pd.notna(raw.get(key)) and str(raw[key]).strip() else None
              for key, output in CAT.items()}
    values.update({output: amount(raw.get(key)) for key, output in NUM.items()})
    values.update({output: 0 if key.startswith("IS") and not str(raw.get(key) or "").strip() else flag(raw.get(key))
                   for key, output in FLAGS.items()})
    values["incorporation_year"] = amount(raw.get("YEAROFINC_VALUE_ENTERED"))
    values["filing_date"] = iso(raw["FILING_DATE"])
    try:
        values["sale_date"] = iso(raw.get("SALE_DATE"))
    except ValueError:
        values["sale_date"] = None
    if values["incorporation_year"] is not None and not 0 <= int(values["filing_date"][:4]) - values["incorporation_year"] <= 200:
        values["incorporation_year"] = None
    return {
        "id": accession(raw["ACCESSIONNUMBER"]), "cik": cik(raw["CIK"]), "name": str(raw["ENTITYNAME"]).strip(),
        "aliases": [str(v).strip() for v in raw.get("ALIASES", []) if v],
        "file": str(raw.get("FILE_NUM") or "").strip().upper(), "form": str(raw["SUBMISSIONTYPE"]).upper(),
        "previous": str(raw.get("PREVIOUSACCESSIONNUMBER") or "").replace("-", "").strip(),
        "date": values["filing_date"], "values": values, "url": url, "method": method, "fetched": utc(),
        "scope": {name: flag(raw.get(name)) for name in
                  ("ISAMENDMENT", "ISEQUITYTYPE", "ISPOOLEDINVESTMENTFUNDTYPE", "IS40ACT",
                   "ISBUSINESSCOMBINATIONTRANS", "YETTOOCCUR")},
        "fund_type": str(raw.get("INVESTMENTFUNDTYPE") or "").strip(),
        "indefinite": [NUM[key] for key in ("TOTALOFFERINGAMOUNT", "TOTALREMAINING")
                       if str(raw.get(key)).strip().casefold() == "indefinite"],
    }


def xml_record(content, entry, owner, url):
    if re.search(br"<!\s*(?:DOCTYPE|ENTITY)", content, re.I):
        raise SecError("Déclaration XML contenant une définition externe.")
    try:
        root = ET.fromstring(content)
    except ET.ParseError as exc:
        raise SecError("Document Form D XML illisible.") from exc
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    primary = root.find("./primaryIssuer")
    offer = root.find("./offeringData")
    if primary is None or offer is None or cik(primary.findtext("cik")) != cik(owner):
        raise SecError("Émetteur principal ou offre SEC non vérifiable.")
    form = root.findtext("./submissionType") or root.findtext("./headerData/submissionType", "")
    if form.strip().upper() != entry["form"]:
        raise SecError("Type de formulaire contradictoire.")
    raw = {"CIK": owner, "ENTITYNAME": primary.findtext("entityName", "").strip(),
           "ACCESSIONNUMBER": entry["accessionNumber"], "FILING_DATE": entry["filingDate"],
           "FILE_NUM": entry["fileNumber"], "SUBMISSIONTYPE": entry["form"]}
    mapping = {
        "STATEORCOUNTRY": "issuerAddress/stateOrCountry", "JURISDICTIONOFINC": "jurisdictionOfInc",
        "ENTITYTYPE": "entityType",
        "YEAROFINC_VALUE_ENTERED": "yearOfInc/value",
    }
    raw.update({key: primary.findtext(path) for key, path in mapping.items()})
    raw["YEAROFINC_TIMESPAN_CHOICE"] = next((name for name in ("withinFiveYears", "overFiveYears", "yetToBeFormed")
                                             if flag(primary.findtext(f"yearOfInc/{name}")) == 1), None)
    raw["ALIASES"] = [node.text for path in ("issuerPreviousNameList/previousName", "edgarPreviousNameList/previousName")
                      for node in primary.findall(path) if node.text and node.text.strip().lower() != "none"]
    fields = {
        "INDUSTRYGROUPTYPE": "industryGroup/industryGroupType", "INVESTMENTFUNDTYPE": "industryGroup/investmentFundInfo/investmentFundType",
        "IS40ACT": "industryGroup/investmentFundInfo/is40Act", "REVENUERANGE": "issuerSize/revenueRange",
        "ISAMENDMENT": "typeOfFiling/newOrAmendment/isAmendment",
        "PREVIOUSACCESSIONNUMBER": "typeOfFiling/newOrAmendment/previousAccessionNumber",
        "SALE_DATE": "typeOfFiling/dateOfFirstSale/value", "YETTOOCCUR": "typeOfFiling/dateOfFirstSale/yetToOccur",
        "MORETHANONEYEAR": "durationOfOffering/moreThanOneYear",
        "ISEQUITYTYPE": "typesOfSecuritiesOffered/isEquityType", "ISDEBTTYPE": "typesOfSecuritiesOffered/isDebtType",
        "ISOPTIONTOACQUIRETYPE": "typesOfSecuritiesOffered/isOptionToAcquireType",
        "ISSECURITYTOBEACQUIREDTYPE": "typesOfSecuritiesOffered/isSecurityToBeAcquiredType",
        "ISPOOLEDINVESTMENTFUNDTYPE": "typesOfSecuritiesOffered/isPooledInvestmentFundType",
        "ISOTHERTYPE": "typesOfSecuritiesOffered/isOtherType",
        "ISBUSINESSCOMBINATIONTRANS": "businessCombinationTransaction/isBusinessCombinationTransaction",
        "MINIMUMINVESTMENTACCEPTED": "minimumInvestmentAccepted",
        "TOTALOFFERINGAMOUNT": "offeringSalesAmounts/totalOfferingAmount",
        "TOTALAMOUNTSOLD": "offeringSalesAmounts/totalAmountSold", "TOTALREMAINING": "offeringSalesAmounts/totalRemaining",
        "HASNONACCREDITEDINVESTORS": "investors/hasNonAccreditedInvestors",
        "NUMBERNONACCREDITEDINVESTORS": "investors/numberNonAccreditedInvestors",
        "TOTALNUMBERALREADYINVESTED": "investors/totalNumberAlreadyInvested",
        "SALESCOMM_DOLLARAMOUNT": "salesCommissionsFindersFees/salesCommissions/dollarAmount",
        "FINDERSFEE_DOLLARAMOUNT": "salesCommissionsFindersFees/findersFees/dollarAmount",
        "GROSSPROCEEDSUSED_DOLLARAMOUNT": "useOfProceeds/grossProceedsUsed/dollarAmount",
    }
    raw.update({key: offer.findtext(path) for key, path in fields.items()})
    if offer.find("typesOfSecuritiesOffered") is not None and not raw["ISEQUITYTYPE"]:
        raw["ISEQUITYTYPE"] = "false"
    persons = root.findall("./relatedPersonsList/relatedPersonInfo")
    other_issuers = root.find("./otherIssuersList")
    if flag(root.findtext("./over100IssuerFlag") or root.findtext("./headerData/over100IssuerFlag")) != 1:
        raw["NUM_ISSUERS"] = 1 + (len(other_issuers) if other_issuers is not None else 0)
    if persons and flag(root.findtext("./over100PersonsFlag") or root.findtext("./headerData/over100PersonsFlag")) != 1:
        raw["NUM_RELATED_PERSONS"] = len(persons)
        for key, role in (("NUM_EXECUTIVE_OFFICERS", "executive officer"), ("NUM_DIRECTORS", "director"), ("NUM_PROMOTERS", "promoter")):
            raw[key] = sum(any((role_node.text or "").strip().lower() == role
                               for role_node in person.findall("./relatedPersonRelationshipList/relationship"))
                           for person in persons)
    return from_columns(raw, url, "XML EDGAR")


def classify(records):
    ordered = sorted(records, key=lambda row: (row["date"], row["id"]))
    initials, by_id, output = {}, {}, []
    for row in ordered:
        scope, v = row["scope"], row["values"]
        number = row["file"]
        reasons = []
        if row.get("error"):
            status = REVIEW
            reasons.append(row["error"])
        elif row["form"] == "D/A" and scope.get("ISAMENDMENT") != 0:
            parent = by_id.get(row["previous"])
            if parent and (parent["date"] >= row["date"] or (number and parent["file"] and number != parent["file"])):
                status = REVIEW
            else:
                status = AMENDMENT if ((number and number in initials) or
                                       (parent and parent["status"] in (INITIAL, AMENDMENT, DUPLICATE))) else REVIEW
            if status == REVIEW:
                reasons.append("Modification sans rattachement non ambigu à une offre initiale")
        elif row["form"] != "D" or scope.get("ISAMENDMENT") != 0:
            status = REVIEW
            reasons.append("Statut de dépôt initial non confirmé")
        else:
            exclusions = (
                (scope.get("ISEQUITYTYPE") == 0 or (scope.get("ISEQUITYTYPE") is None
                 and row["method"].startswith("Archive trimestrielle SEC") and v.get("industry")
                 and scope.get("ISBUSINESSCOMBINATIONTRANS") is not None), "Aucun titre en fonds propres déclaré"),
                (scope.get("ISPOOLEDINVESTMENTFUNDTYPE") == 1 or scope.get("IS40ACT") == 1 or row["fund_type"]
                 or re.search("pooled investment|investment fund", v.get("industry") or "", re.I), "Fonds d’investissement"),
                (scope.get("ISBUSINESSCOMBINATIONTRANS") == 1, "Regroupement d’entreprises"),
                (scope.get("YETTOOCCUR") == 1, "Première vente déclarée comme non réalisée"),
                (v.get("amount_sold") == 0, "Montant vendu nul"),
                (v.get("sale_date") and v["sale_date"] > row["date"], "Première vente postérieure au dépôt"),
            )
            reasons = [message for condition, message in exclusions if condition]
            if reasons:
                status = EXCLUDED
            else:
                missing = ((not number, "Numéro d’offre manquant"), (not v.get("industry"), "Secteur manquant"),
                           (not v.get("sale_date"), "Date de première vente manquante"),
                           (not v.get("amount_sold"), "Montant vendu manquant"),
                           (scope.get("ISBUSINESSCOMBINATIONTRANS") != 0, "Regroupement d’entreprises non renseigné"),
                           (scope.get("ISEQUITYTYPE") != 1, "Nature des titres non vérifiable"))
                reasons = [message for condition, message in missing if condition]
                if reasons:
                    status = REVIEW
                elif number in initials:
                    status = DUPLICATE
                    reasons.append("Même émetteur et même numéro que l’offre initiale déjà retenue")
                else:
                    status = INITIAL
                    initials[number] = row
        updated = {**row, "status": status, "reason": " · ".join(reasons)}
        output.append(updated)
        by_id[row["id"]] = updated
    return output


def filing_link(identifier, entry):
    key = accession(entry["accessionNumber"])
    dashed = f"{key[:10]}-{key[10:12]}-{key[12:]}"
    return f"{ARCHIVES}{cik(identifier)}/{key}/{dashed}-index.html"
