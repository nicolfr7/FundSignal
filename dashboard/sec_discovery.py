"""Discover Form D filings across issuers using EDGAR's daily indexes."""
from datetime import date, datetime
from itertools import groupby
import json
import re
from threading import Lock
from zoneinfo import ZoneInfo

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from dashboard.analyses import database
from dashboard.sec_client import ARCHIVES, CacheMiss, Client, SecError, accession, cik, utc
from dashboard.sec_forms import classify, xml_record
from dashboard.sec_store import schema, store

INDEX = "https://www.sec.gov/Archives/edgar/daily-index/"
DISCOVERY_LOCK = Lock()


def parse_index(content, day):
    rows = {}
    lines = content.decode("latin-1").splitlines()
    header = next((index for index, value in enumerate(lines)
                   if value.strip().casefold().replace(" ", "") == "cik|companyname|formtype|datefiled|filename"), None)
    if header is None:
        raise SecError("Index maître EDGAR non reconnu.")
    for line in lines[header + 1:]:
        fields = line.split("|")
        if len(fields) != 5 or fields[2] not in ("D", "D/A"):
            continue
        code, name, form, filed, path = fields
        match = re.fullmatch(r"edgar/data/(\d+)/(\d{10}-\d{2}-\d{6})\.txt", path)
        if not match or cik(match[1]) != cik(code):
            raise SecError("Chemin de dépôt invalide dans l’index EDGAR.")
        # The index date can differ from the filing date.
        filed = date.fromisoformat(filed).isoformat()
        key = accession(match[2])
        rows[key] = {"id": key, "cik": cik(code), "name": name, "form": form,
                     "date": filed, "index": day, "accessionNumber": match[2],
                     "filingDate": filed, "path": path}
    return rows


def scan_indexes(client, start, end, *, probe_missing=False, refresh=False):
    entries, covered, failures = {}, [], []
    statuses = {}
    today = pd.Timestamp(datetime.now(ZoneInfo("America/New_York")).date())
    overlap_end = min(end + pd.Timedelta(days=3), max(today, end))
    holidays = set(USFederalHolidayCalendar().holidays(start, overlap_end).date)
    for quarter in pd.period_range(start, overlap_end, freq="Q"):
        base = f"{INDEX}{quarter.year}/QTR{quarter.quarter}/"
        requested = pd.date_range(max(start, quarter.start_time), min(overlap_end, quarter.end_time))
        try:
            options = {"force": True} if refresh else {}
            listing = client.json(base + "index.json", ttl=900, **options)
            listed = {item["name"] for item in listing["directory"]["item"]}
            for timestamp in requested:
                day = timestamp.date()
                name = f"master.{day:%Y%m%d}.idx"
                key = day.isoformat()
                if name not in listed and (day.weekday() >= 5 or day in holidays):
                    statuses[key] = "Jour non ouvré · index non listé"
                    continue
                if name not in listed and (not probe_missing or day >= today.date()):
                    statuses[key] = ("Publication à confirmer · index non listé" if day >= today.date()
                                     else "Index absent du répertoire")
                    continue
                try:
                    ttl = 900 if day >= (today - pd.Timedelta(days=7)).date() else 30 * 86400
                    file_options = options if ttl == 900 or name not in listed else {}
                    indexed = parse_index(client.get(base + name, ttl=ttl, **file_options), key)
                    entries.update({key: row for key, row in indexed.items()
                                    if start.date().isoformat() <= row["date"] <= end.date().isoformat()})
                    covered.append(key)
                    statuses[key] = "Consulté" if indexed else "Consulté · aucun Form D/D/A"
                except (SecError, ValueError) as error:
                    statuses[key] = ("Index indisponible · HTTP 404" if "HTTP 404" in str(error)
                                     else f"Index non examiné · {error}")
                    failures.append(f"{day} · {error}")
                    if blocked(error):
                        break
        except (SecError, KeyError, TypeError) as error:
            failures.append(f"{quarter} · {error}")
            for timestamp in requested:
                statuses[timestamp.date().isoformat()] = f"Répertoire indisponible · {error}"
        if failures and blocked(failures[-1]):
            break
    for timestamp in pd.date_range(start, overlap_end):
        day = timestamp.date()
        statuses.setdefault(day.isoformat(), "Jour non ouvré · index non consulté"
                            if day.weekday() >= 5 or day in holidays else "Index non consulté")
    return entries, covered, failures, statuses


def daily_candidates(client, start, end):
    entries, covered, failures, _ = scan_indexes(client, start, end)
    return entries, covered, failures


def blocked(error):
    return any(indicator in str(error) for indicator in ("HTTP 403", "HTTP 429", "Limite de requêtes", "Impossible de joindre EDGAR"))


def fetch_record(client, entry):
    url = "https://www.sec.gov/Archives/" + entry["path"]
    try:
        submission = client.get(url, ttl=3650 * 86400)
    except CacheMiss:
        submission = b""
    header = submission.split(b"<DOCUMENT>", 1)[0]
    number = re.search(rb"(?im)^\s*SEC FILE NUMBER:\s*(\d+-\d+)\s*$", header)
    document = re.search(rb"(?is)<XML>\s*(.*?)\s*</XML>", submission)
    if number is not None and document is not None:
        return xml_record(document[1], {**entry, "fileNumber": number[1].decode("ascii")}, entry["cik"], url)
    listing = client.filings(client.company(entry["cik"]))
    detail = listing.get(entry["id"])
    if detail is None:
        raise SecError("Déclaration absente de l’historique de l’émetteur.")
    body, xml_url = client.document(entry["cik"], detail)
    return xml_record(body, detail, entry["cik"], xml_url)


def local_rows(path, start, end):
    with database(path) as conn:
        schema(conn)
        # Classify each issuer with its earlier filings in order to recognize prior offers.
        values = conn.execute("""SELECT payload FROM sec_filings WHERE cik IN
            (SELECT DISTINCT cik FROM sec_filings WHERE date BETWEEN ? AND ?) ORDER BY cik,date,accession""",
                              (start, end)).fetchall()
    return [row for _, rows in groupby((json.loads(payload) for payload, in values), lambda row: row["cik"])
            for row in classify(list(rows)) if start <= row["date"] <= end]


def period_key(start, end):
    start, end = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    if start > end:
        raise ValueError("La date de début doit précéder la date de fin.")
    return start.isoformat(), end.isoformat()


def discovery_schema(conn):
    schema(conn)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS sec_discovery_ranges (
            start TEXT NOT NULL, end TEXT NOT NULL, checked TEXT NOT NULL,
            payload TEXT NOT NULL, PRIMARY KEY(start, end)
        );
        CREATE TABLE IF NOT EXISTS sec_discovery_errors (
            accession TEXT PRIMARY KEY, message TEXT NOT NULL, checked TEXT NOT NULL
        );
    """)


def last_range(path):
    with database(path) as conn:
        discovery_schema(conn)
        return conn.execute("SELECT start,end FROM sec_discovery_ranges ORDER BY checked DESC,rowid DESC LIMIT 1").fetchone()


def catalogue(path, start, end):
    with database(path) as conn:
        discovery_schema(conn)
        row = conn.execute("SELECT payload FROM sec_discovery_ranges WHERE start=? AND end=?",
                           period_key(start, end)).fetchone()
    return json.loads(row[0]) if row else None


def refresh_catalogue(client, start, end, *, probe_missing=False, refresh=False):
    lo, hi = period_key(start, end)
    entries, days, failures, statuses = scan_indexes(client, pd.Timestamp(lo), pd.Timestamp(hi),
                                                    probe_missing=probe_missing, refresh=refresh)
    previous = catalogue(client.path, start, end) or {"entries": {}, "days": []}
    checked = utc()
    updated_days = set(days)
    retained = {key: entry for key, entry in previous["entries"].items()
                if entry["index"] not in updated_days}
    result = {"entries": {**retained, **entries}, "days": sorted(updated_days | set(previous["days"])),
              "index_errors": failures, "index_statuses": statuses, "checked": checked}
    with database(client.path) as conn:
        discovery_schema(conn)
        conn.execute("""INSERT INTO sec_discovery_ranges VALUES (?, ?, ?, ?)
            ON CONFLICT(start,end) DO UPDATE SET checked=excluded.checked,payload=excluded.payload""",
                     (lo, hi, checked, json.dumps(result, ensure_ascii=False)))
    return result


def inventory(path, index, *, rows=False):
    entries = index["entries"]
    dates = [entry["date"] for entry in entries.values()]
    successful, failed = set(), {}
    if entries:
        bounds = min(dates), max(dates)
        with database(path) as conn:
            discovery_schema(conn)
            successful = {key for key, in conn.execute("""SELECT accession FROM sec_filings
                WHERE date BETWEEN ? AND ? AND json_extract(payload,'$.error') IS NULL""", bounds)} & entries.keys()
            failed = {key: message for key, message in conn.execute("SELECT accession,message FROM sec_discovery_errors")
                      if key in entries and key not in successful}
    result = {**index, "examined": len(entries), "issuers": len({entry["cik"] for entry in entries.values()}),
              "completed": len(successful), "pending": len(entries) - len(successful),
              "document_errors": [f"{entries[key]['accessionNumber']} · {value}" for key, value in failed.items()],
              "successful": successful, "failed": set(failed)}
    if rows:
        result["rows"] = [row for row in local_rows(path, min(dates), max(dates)) if row["id"] in successful] if dates else []
    return result


def examine(client, candidates, *, progress=lambda *_: None):
    downloaded = set()
    attempted = 0
    stopped = False
    for entry in candidates:
        attempted += 1
        try:
            with DISCOVERY_LOCK:
                with database(client.path) as conn:
                    already = conn.execute("""SELECT 1 FROM sec_filings WHERE accession=?
                        AND json_extract(payload,'$.error') IS NULL""", (entry["id"],)).fetchone()
                if not already:
                    row = fetch_record(client, entry)
                    with database(client.path) as conn:
                        store(conn, [row])
                        conn.execute("DELETE FROM sec_discovery_errors WHERE accession=?", (entry["id"],))
                    downloaded.add(entry["id"])
        except CacheMiss:
            pass
        except (SecError, ValueError) as error:
            with database(client.path) as conn:
                conn.execute("INSERT OR REPLACE INTO sec_discovery_errors VALUES (?, ?, ?)",
                             (entry["id"], str(error), utc()))
            if blocked(error):
                stopped = str(error)
                break
        progress(attempted, len(candidates))
        if stopped:
            break
    return downloaded, attempted, stopped


def pending_entries(state, *, retry_only=False):
    return sorted((entry for key, entry in state["entries"].items()
                   if key not in state["successful"] and (not retry_only or key in state["failed"])),
                  key=lambda row: (row["date"], row["id"]), reverse=True)


def cached_entries(path, candidates):
    """Select locally available raw submissions or XML before starting a batch."""
    with database(path) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='sec_http'").fetchone():
            return []
        urls = {url for url, in conn.execute("SELECT url FROM sec_http WHERE url LIKE ?", (ARCHIVES + "%",))}
    xml_dirs = {url.rsplit("/", 1)[0] for url in urls if url.casefold().endswith(".xml")}
    return [entry for entry in candidates if ("https://www.sec.gov/Archives/" + entry["path"]) in urls
            or f"{ARCHIVES}{entry['cik']}/{entry['id']}" in xml_dirs]


def discover(client, start, end, *, limit=100, progress=lambda *_: None):
    index = refresh_catalogue(client, start, end)
    state = inventory(client.path, index)
    candidates = pending_entries(state)
    cache_only = any(blocked(e) for e in index["index_errors"])
    if cache_only:
        candidates = cached_entries(client.path, candidates)
        client = Client(client.path, offline=True)
    downloaded, _, _ = examine(client, candidates[:limit], progress=progress)
    return {**inventory(client.path, index, rows=True), "downloaded": len(downloaded), "new_ids": downloaded}
