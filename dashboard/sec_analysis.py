"""Reconstruct an anchor from verified records available on its filing date."""
import pandas as pd

from dashboard.features import KNOWN, NO_HISTORY, build
from dashboard.labels import categories
from dashboard.sec_client import SecError
from dashboard.sec_forms import INITIAL, REVIEW
from research.data_preparation.preprocessing import CATEGORICAL


def reconstruct(record, records, frame, history_end, sync, changes=None):
    filing = record["date"]
    if record["status"] != INITIAL or filing < "2013-01-01":
        raise SecError("Ce dépôt est hors du périmètre des ancres éligibles depuis 2013.")
    if not (filing < history_end or (sync and sync["complete"] and filing <= sync["date"][:10])):
        raise SecError("L’historique disponible est incomplet. Synchronisez EDGAR ou indexez toutes les archives nécessaires.")
    same = [row for row in records if row["date"] == filing and row["status"] == INITIAL]
    if len(same) != 1:
        raise SecError("Plusieurs offres éligibles ont été déposées le même jour. Ce jour ne peut pas servir d’ancre.")
    if any(row["form"] == "D" and row["status"] == REVIEW and "2010-01-01" <= row["date"] <= filing for row in records):
        raise SecError("Un dépôt initial antérieur ou contemporain reste ambigu. L’historique ne peut pas être validé.")
    previous = [row for row in records if "2010-01-01" <= row["date"] < filing and row["status"] == INITIAL]
    history = [{"date": row["date"], "amount": row["values"]["amount_sold"], "reference": row["file"]} for row in previous]
    updates = changes or {}
    values = {**record["values"], **updates, "eligible": True, "filing_date": filing,
              "history_status": KNOWN if history else NO_HISTORY}
    options = categories(frame)
    for key in CATEGORICAL:
        value = values.get(key)
        if value and value not in options[key] and key not in updates:
            options[key] += (value,)
    row, warnings = build(values, history, options, official=not updates)
    if filing > "2024-09-30":
        warnings.append("Dépôt postérieur au test historique. Les performances sur ces données n’ont pas été validées.")
    observed = sync["date"] if sync and sync.get("complete") else history_end
    known = set(frame.loc[frame.cik.eq(record["cik"]), "accession_number"].str.replace("-", "", regex=False)) if "cik" in frame else set()
    inputs = {
        "accession_number": record["id"], "cik": record["cik"], "coverage": observed,
        "history": [{"accession": past["id"], "date": past["date"], "url": past["url"],
                     "amount": past["values"]["amount_sold"]} for past in previous],
        "official": record["values"], "overrides": updates, "url": record["url"],
        "retrieved": record["fetched"], "method": record["method"],
        "indefinite": record.get("indefinite", []),
        "timeline": [{"accession": past["id"], "date": past["date"], "url": past["url"], "form": past["form"],
                      "status": past["status"], "sale": past["values"].get("sale_date"),
                      "sold": past["values"].get("amount_sold"), "offered": past["values"].get("offering_amount"),
                      "indefinite": past.get("indefinite", []),
                      "origin": "Dataset original" if past["id"] in known else "Données SEC"}
                     for past in records if past["date"] <= filing],
    }
    return row, warnings, inputs


def provenance(record, frame, changes):
    rows = []
    for key, value in frame.iloc[0].items():
        if key in changes:
            source, url = "Saisie utilisateur", ""
        elif pd.isna(value):
            source, url = "Manquante / non applicable", ""
        elif key in record["values"] and record["values"][key] is not None:
            source, url = "SEC officielle", record["url"]
        else:
            source, url = "Calculée selon le constructeur", ""
        reliability = {
            "SEC officielle": "Déclaration publique de l’émetteur",
            "Saisie utilisateur": "Correction déclarée par l’utilisateur",
            "Manquante / non applicable": "Valeur indisponible avant prétraitement",
            "Calculée selon le constructeur": "Dérivation déterministe",
        }[source]
        rows.append({"Variable": key, "Valeur": "" if pd.isna(value) else str(value),
                     "Nature": source, "Source": url,
                     "Fiabilité": reliability,
                     "Publication": record["date"] if url else "",
                     "Récupération UTC": record["fetched"] if url else "",
                     "Méthode": record["method"] if url else source})
    return pd.DataFrame(rows)
