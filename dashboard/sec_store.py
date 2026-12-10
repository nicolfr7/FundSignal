"""Local operational EDGAR index, separate from the scientific dataset."""
from difflib import SequenceMatcher
import json
import re
import unicodedata
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from dashboard.analyses import database, DATABASE
from dashboard.sec_client import SecError, accession, cik, utc
from dashboard.sec_forms import INITIAL, classify, filing_link, from_columns, xml_record


def schema(conn):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS sec_filings
            (accession TEXT PRIMARY KEY, cik TEXT NOT NULL, date TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS sec_filings_cik ON sec_filings(cik, date);
        CREATE INDEX IF NOT EXISTS sec_filings_date ON sec_filings(date);
        CREATE TABLE IF NOT EXISTS sec_names
            (cik TEXT NOT NULL, name TEXT NOT NULL, PRIMARY KEY(cik, name));
        CREATE TABLE IF NOT EXISTS sec_quarters (quarter TEXT PRIMARY KEY, signature TEXT NOT NULL, fetched TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sec_sync (cik TEXT NOT NULL, fetched TEXT NOT NULL, result TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS sec_sync_cik ON sec_sync(cik, fetched);
    """)


def store(conn, rows, *, overwrite=True):
    import_mode = "REPLACE" if overwrite else "IGNORE"
    conn.executemany(f"INSERT OR {import_mode} INTO sec_filings VALUES (?, ?, ?, ?)",
                     [(row["id"], row["cik"], row["date"], json.dumps(row, ensure_ascii=False, allow_nan=False)) for row in rows])
    conn.executemany("INSERT OR IGNORE INTO sec_names VALUES (?, ?)",
                     [(row["cik"], name) for row in rows for name in [row["name"], *row["aliases"]] if name])


def read(identifier, path=DATABASE):
    with database(path) as conn:
        schema(conn)
        data = conn.execute("SELECT payload FROM sec_filings WHERE cik=? ORDER BY date, accession",
                            (cik(identifier),)).fetchall()
    return classify([json.loads(payload) for payload, in data])


def history_coverage(path=DATABASE):
    with database(path) as conn:
        schema(conn)
        quarters = {value for value, in conn.execute("SELECT quarter FROM sec_quarters")}
    current = pd.Period("2010Q1", freq="Q")
    while str(current).lower() in quarters:
        current += 1
    return current.start_time.date().isoformat()


def last_sync(identifier, path=DATABASE):
    with database(path) as conn:
        schema(conn)
        row = conn.execute("SELECT result FROM sec_sync WHERE cik=? ORDER BY rowid DESC LIMIT 1", (cik(identifier),)).fetchone()
    return json.loads(row[0]) if row else None


def normalize(name):
    text = unicodedata.normalize("NFKD", name.casefold())
    return " ".join(re.findall(r"[a-z0-9]+", "".join(c for c in text if not unicodedata.combining(c))))


def core(name):
    return re.sub(r"(?: (?:inc|incorporated|llc|ltd|limited|corp|corporation|plc|sa|sas|lp|llp))+$", "", name)


def rank(query, companies, limit=20):
    q = normalize(query)
    if not q:
        return []
    numeric = query.strip().isdecimal()
    essential = core(q)
    trigrams = tuple({essential[i:i+3] for i in range(len(essential)-2)})
    scores = []
    for company in companies:
        identifier = cik(company["cik"])
        if numeric:
            similarity = 1.0 if identifier == cik(query) else 0.0
        else:
            similarity = 0.0
            for name in [company["name"], *company.get("aliases", [])]:
                n = normalize(name)
                if q == n:
                    value = 1.0
                elif essential == core(n):
                    value = .98
                elif len(q) >= 3 and q in n:
                    value = .90
                elif (len(q) >= 5 and abs(len(essential) - len(n)) <= max(10, len(q)//3)
                      and (len(essential) <= 6 or any(segment in n for segment in trigrams))):
                    value = .88 * SequenceMatcher(None, essential, core(n)).ratio()
                else:
                    value = 0.0
                similarity = max(similarity, value)
        if similarity >= .70:
            scores.append((similarity, company))
    return [item for _, item in sorted(scores, key=lambda pair: (-pair[0], pair[1]["name"].casefold(), pair[1]["cik"]))[:limit]]


def companies(path=DATABASE, identifier=None):
    with database(path) as conn:
        schema(conn)
        entries = conn.execute("SELECT cik, name FROM sec_names" + (" WHERE cik=?" if identifier else ""),
                               (cik(identifier),) if identifier else ())
        entities = {}
        for code, alias in entries:
            entity = entities.setdefault(code, {"cik": code, "name": alias, "aliases": []})
            if alias != entity["name"]:
                entity["aliases"].append(alias)
    return list(entities.values())


def local_search(query, path=DATABASE, limit=20):
    if query.strip().isdecimal():
        cik(query)
    matches = rank(query, companies(path, query if query.strip().isdecimal() else None), limit)
    with database(path) as conn:
        for entity in matches:
            latest = conn.execute("""SELECT json_extract(payload,'$.name') FROM sec_filings
                                   WHERE cik=? ORDER BY date DESC, accession DESC LIMIT 1""", (entity["cik"],)).fetchone()
            if not latest and conn.execute("SELECT 1 FROM sqlite_master WHERE name='sec_archive_names'").fetchone():
                latest = conn.execute("SELECT name FROM sec_archive_names WHERE cik=? ORDER BY quarter DESC, accession DESC LIMIT 1",
                                      (entity["cik"],)).fetchone()
            if latest and latest[0] and latest[0] != entity["name"]:
                entity["aliases"].append(entity["name"])
                entity["name"] = latest[0]
                entity["aliases"] = [alias for alias in entity["aliases"] if alias != latest[0]]
    return matches


def import_archives(folder, path=DATABASE, progress=lambda *_: None):
    from research.data_preparation.prepare_sec_form_d import merge_quarter

    files = sorted(file for file in Path(folder).glob("*.zip") if re.fullmatch(r"\d{4}q[1-4]", file.stem))
    if not files:
        raise SecError("Aucune archive Form D trimestrielle disponible dans sec_form_d/raw.")
    count = 0
    for index, file in enumerate(files, 1):
        quarter = file.stem
        stat = file.stat()
        signature = f"{stat.st_size}:{stat.st_mtime_ns}"
        with database(path) as conn:
            schema(conn)
            if conn.execute("SELECT signature FROM sec_quarters WHERE quarter=?", (quarter,)).fetchone() == (signature,):
                progress(index, len(files))
                continue
        merged = merge_quarter(file, quarter)
        merged = merged.loc[merged.CIK.notna() & merged.FILING_DATE.notna() & merged.SUBMISSIONTYPE.isin(["D", "D/A"])]
        aliases = {}
        with ZipFile(file) as archive:
            issuer_name = next(name for name in archive.namelist() if name.lower().endswith("issuers.tsv"))
            with archive.open(issuer_name) as stream:
                issuer_info = pd.read_csv(stream, sep="\t", dtype=str, encoding="utf-8-sig",
                                          usecols=lambda key: key in {"ACCESSIONNUMBER", "IS_PRIMARYISSUER_FLAG"}
                                          or "PREVIOUSNAME" in key)
            issuer_info = issuer_info.loc[issuer_info.IS_PRIMARYISSUER_FLAG.str.lower().isin(["true", "1", "y", "yes"])]
            for item in issuer_info.itertuples(index=False):
                aliases[item.ACCESSIONNUMBER] = [value for key, value in item._asdict().items()
                                                 if "PREVIOUSNAME" in key and pd.notna(value)
                                                 and value.strip().casefold() not in ("none", "n/a")]
            offering_name = next(name for name in archive.namelist() if name.lower().endswith("offering.tsv"))
            amount_fields = {"TOTALOFFERINGAMOUNT", "TOTALREMAINING"}
            with archive.open(offering_name) as stream:
                offering = pd.read_csv(stream, sep="\t", dtype=str, encoding="utf-8-sig",
                                       usecols=lambda key: key in amount_fields | {"ACCESSIONNUMBER"})
            indefinite = {
                key: set(offering.loc[offering[key].str.strip().str.casefold().eq("indefinite"), "ACCESSIONNUMBER"])
                for key in amount_fields & set(offering)
            }
        rows = []
        for raw in merged.astype(object).where(merged.notna(), None).to_dict("records"):
            raw["ALIASES"] = aliases.get(raw["ACCESSIONNUMBER"], [])
            raw.update({key: "Indefinite" for key, ids in indefinite.items() if raw["ACCESSIONNUMBER"] in ids})
            link = filing_link(raw["CIK"], {"accessionNumber": raw["ACCESSIONNUMBER"]})
            rows.append(from_columns(raw, link, f"Archive trimestrielle SEC {quarter}"))
        with database(path) as conn:
            schema(conn)
            store(conn, rows, overwrite=False)
            conn.execute("INSERT OR REPLACE INTO sec_quarters VALUES (?, ?, ?)", (quarter, signature, utc()))
        count += len(rows)
        progress(index, len(files))
    return count


def synchronize(client, identifier, original, *, force=False, progress=lambda *_: None):
    company = client.company(identifier, force=True)
    entries = client.filings(company, force=force)
    existing = {row["id"]: row for row in read(identifier, client.path)}
    original_ids = {accession(value) for value in original.loc[original.cik.eq(cik(identifier)), "accession_number"]}
    fetched = []
    failures = 0
    for index, (key, entry) in enumerate(entries.items(), 1):
        if force or key not in existing or existing[key].get("error") or "indefinite" not in existing[key]:
            try:
                content, url = client.document(identifier, entry, force=force)
                row = xml_record(content, entry, identifier, url)
            except SecError as error:
                if "HTTP 403" in str(error) or "Limite de requêtes" in str(error) or "joindre EDGAR" in str(error):
                    # Preserve verified discoveries before stopping a throttled or inaccessible run.
                    with database(client.path) as conn:
                        schema(conn)
                        store(conn, fetched)
                    raise
                failures += 1
                if key in existing and not existing[key].get("error"):
                    progress(index, len(entries))
                    continue
                row = {"id": key, "cik": cik(identifier), "name": company["name"], "aliases": [],
                       "file": entry["fileNumber"], "date": entry["filingDate"], "form": entry["form"],
                       "previous": "", "url": filing_link(identifier, entry), "method": "Index EDGAR",
                       "values": {}, "scope": {}, "fund_type": "", "fetched": utc(), "error": str(error)}
            fetched.append(row)
        progress(index, len(entries))
    with database(client.path) as conn:
        schema(conn)
        store(conn, fetched)
        conn.executemany("INSERT OR IGNORE INTO sec_names VALUES (?, ?)",
                         [(cik(identifier), name) for name in [company["name"], *(v["name"] for v in company.get("formerNames", []) if v.get("name"))]])
    rows = read(identifier, client.path)
    refreshed = set(entries) - original_ids - set(existing)
    summary = {"total": len(entries), "original": len(set(entries) & original_ids), "dynamic": len((set(entries) & set(existing)) - original_ids),
               "new": len(refreshed), "new_offerings": sum(row["id"] in refreshed and row["status"] == INITIAL for row in rows),
               "failures": failures, "complete": failures == 0 and original_ids.issubset(entries),
               "missing_original": len(original_ids - set(entries)), "new_accessions": sorted(refreshed),
               "name": company["name"], "date": utc()}
    with database(client.path) as conn:
        schema(conn)
        conn.execute("INSERT INTO sec_sync VALUES (?, ?, ?)", (cik(identifier), summary["date"], json.dumps(summary)))
    return summary
