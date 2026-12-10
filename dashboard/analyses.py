"""Model results and local, versioned analysis records."""
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

import pandas as pd

from dashboard.model_loader import explain, probabilities
from research.data_preparation.preprocessing import CANDIDATES
from quick_start import ROOT

PRIMARY = "l1_selected"
COMPARISON = "top_20"
APPLICATION_VERSION = "1.0.1+discovery"
DATABASE = Path(os.environ["FUNDSIGNAL_STATE_FILE"]) if "FUNDSIGNAL_STATE_FILE" in os.environ else ROOT / ".fundsignal" / "history.sqlite"
LOGO = ROOT / "dashboard/assets/fundsignal_logo.png"


def versions():
    manifest = json.loads((ROOT / "configs/frozen_decisions.json").read_text(encoding="utf-8"))
    return {name: item["sha256"] for name, item in manifest["candidates"].items() if name in (PRIMARY, COMPARISON)}


def record(row, reference, filing_date, source, models, *, scores=None, inputs=None, warnings=()):
    values = probabilities(models, row) if scores is None else scores
    end = (pd.Timestamp(filing_date) + pd.DateOffset(months=24)).date().isoformat()
    return {
        "id": uuid4().hex, "reference": reference.strip() or "Financement sans référence",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "filing_date": str(filing_date)[:10], "source": source,
        "features": row[list(CANDIDATES)].astype(object).where(row.notna(), None).iloc[0].to_dict(),
        "scores": values, "decisions": {key: bool(score >= cut) for key, (score, cut) in values.items()},
        "horizon_end": end,
        "versions": versions(), "inputs": inputs, "warnings": list(warnings),
        "application_version": APPLICATION_VERSION,
    }


def contributions(item, models, model=PRIMARY):
    if item["versions"] != versions():
        raise ValueError("La version du modèle enregistré diffère de la version locale.")
    base, margin, value, groups, blocks = explain(models[model][0], pd.DataFrame([item["features"]]))
    if abs(value - item["scores"][model][0]) > 2e-6:
        raise ValueError("La probabilité reconstruite diffère du score enregistré.")
    return base, margin, groups, blocks


@contextmanager
def database(path=DATABASE):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("CREATE TABLE IF NOT EXISTS analyses (id TEXT PRIMARY KEY, created TEXT NOT NULL, payload TEXT NOT NULL)")
        connection.execute("""CREATE TABLE IF NOT EXISTS prediction_checks
            (id TEXT PRIMARY KEY REFERENCES analyses(id) ON DELETE CASCADE, payload TEXT NOT NULL)""")
        yield connection


def save(items, path=DATABASE):
    saved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with database(path) as connection:
        connection.executemany("INSERT OR IGNORE INTO analyses VALUES (?, ?, ?)",
                               [(item["id"], item["created"],
                                 json.dumps({**item, "saved_at": saved_at}, ensure_ascii=False, allow_nan=False))
                                for item in items])


def saved(path=DATABASE):
    with database(path) as connection:
        return [json.loads(payload) for payload, in connection.execute(
            "SELECT payload FROM analyses ORDER BY created DESC, id DESC")]


def delete(identifier=None, *, path=DATABASE):
    with database(path) as connection:
        if identifier is None:
            connection.execute("DELETE FROM analyses")
        else:
            connection.execute("DELETE FROM analyses WHERE id = ?", (identifier,))


def summary(items):
    rows = []
    for item in items:
        scores = item["scores"]
        rows.append({
            "Référence": item["reference"], "Date d’analyse (UTC)": item["created"],
            "Dépôt": item["filing_date"], "Source": item["source"],
            "Secteur": item["features"]["industry"], "Vendu (USD)": item["features"]["amount_sold"],
            "Score L1": scores[PRIMARY][0], "Score Top-20": scores[COMPARISON][0],
            "Décision L1": "Positive" if scores[PRIMARY][0] >= scores[PRIMARY][1] else "Négative",
            "Décision Top-20": "Positive" if scores[COMPARISON][0] >= scores[COMPARISON][1] else "Négative",
        })
    return pd.DataFrame(rows)


def csv_bytes(frame):
    # Keep exported user text inert in spreadsheet applications.
    safe = frame.copy()
    for key in safe.select_dtypes(include=["object", "string"]).columns:
        safe[key] = safe[key].map(lambda value: "'" + value if isinstance(value, str)
                                  and value.lstrip().startswith(("=", "+", "-", "@")) else value)
    return safe.to_csv(index=False).encode("utf-8-sig")
