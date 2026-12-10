"""Verify filing-anchored outcomes without changing saved model scores."""
from datetime import datetime
import json
from zoneinfo import ZoneInfo

import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from dashboard.analyses import DATABASE, database
from dashboard.sec_client import SecError, accession, cik, utc
from dashboard.sec_forms import INITIAL, REVIEW
from dashboard.sec_store import history_coverage, last_sync, read, synchronize

POSITIVE = "Cible positive observée"
NEGATIVE = "Cible négative observée"
ONGOING = "Horizon en cours"
INCOMPLETE = "Couverture insuffisante"
AMBIGUOUS = "Dépôt ambigu"


def deadline(filing):
    return (pd.Timestamp(filing) + pd.DateOffset(months=24)).date()


def edgar_date(value):
    stamp = pd.Timestamp(value)
    if stamp.tz is not None:
        stamp = stamp.tz_convert("America/New_York")
    return stamp.date()


def identity(item):
    fields = item.get("inputs") or {}
    if not fields.get("cik") or not fields.get("accession_number"):
        return None
    try:
        return cik(fields["cik"]), accession(fields["accession_number"])
    except SecError:
        return None


def outcome(item, frame, rows, archive_end, sync, *, today=None):
    today = today or datetime.now(ZoneInfo("America/New_York")).date()
    start = item["filing_date"]
    end = deadline(start)
    key = identity(item)
    base = {"checked": utc(), "end": end.isoformat(), "target": None, "archived": None,
            "event": None, "url": None, "complete": False, "status": INCOMPLETE}
    if key is None:
        return base
    code, identifier = key
    base["issuer_source"] = f"https://www.sec.gov/edgar/browse/?CIK={code}&owner=exclude"
    original = frame.loc[frame.cik.eq(code) &
                         frame.accession_number.str.replace("-", "", regex=False).eq(identifier)]
    if not original.empty:
        base["archived"] = int(original.iloc[0]["target_24m"])
    anchor = next((row for row in rows if row["id"] == identifier and row["date"] == start), None)
    if anchor is None and original.empty:
        return base
    if anchor is not None and anchor["status"] != INITIAL:
        return {**base, "status": AMBIGUOUS}
    window = sorted((row for row in rows if start < row["date"] <= min(today, end).isoformat()),
                    key=lambda row: (row["date"], row["id"]))
    synchronized_day = edgar_date(sync["date"]).isoformat() if sync and sync["complete"] else ""
    covered = max(archive_end, synchronized_day)
    uncertain = any(row["form"] == "D" and row["status"] == REVIEW for row in window)
    complete = today >= end and covered > end.isoformat() and not uncertain
    base["complete"] = complete
    base["coverage_end_exclusive"] = covered
    candidates = [row for row in window if row["status"] == INITIAL
                  and (row["date"] < archive_end or row["date"] <= synchronized_day)]
    if candidates and not any(row["form"] == "D" and row["status"] == REVIEW
                              and row["date"] <= candidates[0]["date"] for row in window):
        first = candidates[0]
        return {**base, "status": POSITIVE, "target": 1, "event": first["date"], "url": first["url"],
                "event_accession": first["id"]}
    if uncertain:
        return {**base, "status": AMBIGUOUS}
    if complete:
        return {**base, "status": NEGATIVE, "target": 0}
    return {**base, "status": ONGOING if today < end and covered >= today.isoformat() else INCOMPLETE}


def verify(items, frame, client, *, synchronize_issuers=True, progress=lambda *_: None):
    path = client.path
    issuers = {}
    results = {}
    coverage = history_coverage(path)
    for index, item in enumerate(items, 1):
        key = identity(item)
        if key and key[0] not in issuers:
            code = key[0]
            error = None
            if synchronize_issuers and client.user_agent:
                try:
                    synchronize(client, code, frame)
                except SecError as failure:
                    error = str(failure)
            issuers[code] = (read(code, path), last_sync(code, path), error)
        rows, synced, error = issuers[key[0]] if key else ([], None, None)
        results[item["id"]] = {**outcome(item, frame, rows, coverage, synced), "error": error}
        progress(index, len(items))
    return results


def save_checks(results, path=DATABASE):
    with database(path) as conn:
        conn.executemany("""INSERT INTO prediction_checks (id, payload) VALUES (?, ?)
            ON CONFLICT(id) DO UPDATE SET payload=excluded.payload""",
                         [(key, json.dumps(value, ensure_ascii=False)) for key, value in results.items()
                          if conn.execute("SELECT 1 FROM analyses WHERE id=?", (key,)).fetchone()])


def checks(path=DATABASE):
    with database(path) as conn:
        return {key: json.loads(value) for key, value in conn.execute("SELECT id,payload FROM prediction_checks")}


def cohort_kind(item, result):
    registration = edgar_date(item.get("saved_at", item["created"]))
    if registration >= deadline(item["filing_date"]):
        return "historical"
    if result and result["event"] and result["event"] <= registration.isoformat():
        # A same-day filing does not establish that the prediction preceded the event.
        return "historical"
    if (identity(item) and item.get("saved_at") and result
            and result.get("coverage_end_exclusive", "") > registration.isoformat()
            and result["status"] in {POSITIVE, NEGATIVE, ONGOING}):
        return "prospective"
    return "unverified"


def metrics(items, results, model, *, prospective_only):
    cohort = []
    seen = set()
    requested = "prospective" if prospective_only else "historical"
    for item in sorted(items, key=lambda row: row.get("saved_at", row["created"])):
        result = results.get(item["id"])
        key = identity(item)
        if (not result or not result["complete"] or result["target"] is None or key in seen
                or cohort_kind(item, result) != requested):
            continue
        seen.add(key)
        cohort.append((result["target"], *item["scores"][model]))
    if not cohort:
        return {"n": 0}
    truth, scores, thresholds = zip(*cohort)
    decisions = [score >= threshold for score, threshold in zip(scores, thresholds)]
    both = len(set(truth)) == 2
    return {"n": len(cohort), "matrice TN/FP/FN/TP": confusion_matrix(truth, decisions, labels=[0, 1]).ravel().tolist(),
            "accuracy": accuracy_score(truth, decisions), "precision": precision_score(truth, decisions, zero_division=0),
            "recall": recall_score(truth, decisions, zero_division=0), "F1": f1_score(truth, decisions, zero_division=0),
            "ROC-AUC": roc_auc_score(truth, scores) if both else None,
            "AP": average_precision_score(truth, scores) if both else None}
