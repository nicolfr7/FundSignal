"""Bounded public EDGAR client with a persistent HTTP cache."""
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import os
import re
import threading
import time
from urllib.parse import urlparse

import requests

from dashboard.analyses import database, DATABASE
from quick_start import ROOT

DATA = "https://data.sec.gov/submissions/"
ARCHIVES = "https://www.sec.gov/Archives/edgar/data/"
SEARCH = "https://efts.sec.gov/LATEST/search-index"
HOSTS = {"data.sec.gov", "www.sec.gov", "efts.sec.gov"}
FORMS = {"D", "D/A"}
LOCK = threading.Lock()
LAST_REQUEST = 0.0
PAUSE_UNTIL = 0.0
MAX_BYTES = 16 * 1024 * 1024


class SecError(ValueError):
    pass


class CacheMiss(SecError):
    """A cache-only lookup requires a resource that is unavailable locally."""


def cik(value):
    code = str(value).strip()
    if not re.fullmatch(r"[0-9]{1,10}", code) or int(code) == 0:
        raise SecError("CIK SEC invalide.")
    return str(int(code))


def accession(value):
    compact = str(value).strip().replace("-", "")
    if not re.fullmatch(r"[0-9]{18}", compact):
        raise SecError("Numéro d’accession SEC invalide.")
    return compact


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def configured_agent():
    if "FUNDSIGNAL_SEC_USER_AGENT" in os.environ:
        return os.environ["FUNDSIGNAL_SEC_USER_AGENT"]
    try:
        lines = (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError):
        return ""
    for line in lines:
        key, separator, value = line.partition("=")
        if separator and key.strip() == "FUNDSIGNAL_SEC_USER_AGENT":
            return value.strip().strip(chr(34) + chr(39))
    return ""


class Client:
    def __init__(self, path=DATABASE, user_agent=None, session=None, *, offline=False):
        self.path = path
        self.user_agent = (user_agent if user_agent is not None else configured_agent()).strip()
        self.session = session if session is not None else requests.Session()
        self.offline = offline

    def get(self, url, *, params=None, ttl=3600, force=False):
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.netloc not in HOSTS:
            raise SecError("Adresse SEC hors périmètre.")
        key = requests.Request("GET", url, params=params).prepare().url
        with database(self.path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS sec_http (url TEXT PRIMARY KEY, body BLOB, fetched REAL, etag TEXT, modified TEXT)")
            cached = conn.execute("SELECT body, fetched, etag, modified FROM sec_http WHERE url=?", (key,)).fetchone()
        if self.offline:
            if cached:
                return cached[0]
            raise CacheMiss("Document absent du cache SEC.")
        if cached and not force and time.time() - cached[1] < ttl:
            return cached[0]
        if not re.search(r"[^\s@]+@[^\s@]+\.[^\s@]+", self.user_agent) or "\n" in self.user_agent or "\r" in self.user_agent:
            raise SecError("Configurez FUNDSIGNAL_SEC_USER_AGENT avec un nom d’organisation et une adresse de contact.")
        headers = {"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"}
        if cached and not force:
            if cached[2]:
                headers["If-None-Match"] = cached[2]
            if cached[3]:
                headers["If-Modified-Since"] = cached[3]
        global LAST_REQUEST, PAUSE_UNTIL
        try:
            with LOCK:
                if time.monotonic() < PAUSE_UNTIL:
                    raise SecError("Limite de requêtes SEC atteinte (HTTP 429). Réessayez ultérieurement.")
                time.sleep(max(0, .50 - (time.monotonic() - LAST_REQUEST)))
                LAST_REQUEST = time.monotonic()
                response = self.session.get(key, headers=headers, timeout=(5, 15), stream=True, allow_redirects=False)
                if response.status_code == 429:
                    retry = str(response.headers.get("Retry-After", "")).strip()
                    try:
                        delay = int(retry) if retry.isdecimal() else parsedate_to_datetime(retry).timestamp() - time.time()
                    except (ValueError, TypeError, OverflowError):
                        delay = 60
                    PAUSE_UNTIL = time.monotonic() + max(1, delay)
            with response:
                if response.status_code == 304 and cached:
                    body, etag, modified = cached[0], cached[2], cached[3]
                elif response.status_code == 200:
                    parts, length = [], 0
                    for chunk in response.iter_content(chunk_size=65536):
                        length += len(chunk)
                        if length > MAX_BYTES:
                            raise SecError("Réponse SEC trop volumineuse.")
                        parts.append(chunk)
                    body = b"".join(parts)
                    etag, modified = response.headers.get("ETag"), response.headers.get("Last-Modified")
                elif response.status_code == 429:
                    raise SecError("Limite de requêtes SEC atteinte (HTTP 429). Réessayez ultérieurement.")
                else:
                    raise SecError(f"EDGAR indisponible pour cette requête (HTTP {response.status_code}).")
        except requests.RequestException as exc:
            raise SecError("Impossible de joindre EDGAR. Réessayez ou utilisez les données locales.") from exc
        with database(self.path) as conn:
            conn.execute("INSERT OR REPLACE INTO sec_http VALUES (?, ?, ?, ?, ?)", (key, body, time.time(), etag, modified))
        return body

    def json(self, url, **kwargs):
        import json
        try:
            payload = json.loads(self.get(url, **kwargs))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise SecError("Réponse JSON EDGAR invalide.") from exc
        if not isinstance(payload, dict):
            raise SecError("Réponse JSON EDGAR inattendue.")
        return payload

    def company(self, identifier, **kwargs):
        identifier = cik(identifier)
        data = self.json(f"{DATA}CIK{int(identifier):010d}.json", **kwargs)
        if cik(data.get("cik")) != identifier or not data.get("name"):
            raise SecError("Identité SEC non confirmée.")
        return data

    def search(self, query):
        if query.strip().isdecimal():
            return [self.company(query)]
        suggestions = {}
        # EDGAR full-text search covers private issuers that file Form D.
        cleaned = " ".join(re.findall(r"[^\W_]+", query))[:120]
        if not cleaned:
            return []
        for term, forms in ((f'"{cleaned}"', True), (cleaned, True), (f'"{cleaned}"', False)):
            params = {"q": term, "from": 0, "size": 45}
            if forms:
                params["forms"] = "D,D/A"
            data = self.json(SEARCH, params=params)
            for hit in data.get("hits", {}).get("hits", []):
                source = hit.get("_source", {})
                for code, name in zip(source.get("ciks", []), source.get("display_names", [])):
                    name = re.sub(r"\s*\(CIK\s+\d+\)\s*$", "", name, flags=re.I)
                    suggestions[cik(code)] = {"cik": cik(code), "name": name, "formerNames": []}
            if suggestions:
                break
        return list(suggestions.values())

    def filings(self, company, *, force=False):
        metadata = company.get("filings", {})
        recent = metadata.get("recent")
        if not isinstance(recent, dict) or "form" not in recent:
            raise SecError("Historique EDGAR incomplet.")
        packages = [recent]
        for entry in metadata.get("files", []):
            name = entry.get("name", "")
            if not re.fullmatch(r"CIK[0-9]{10}-submissions-[0-9]+\.json", name):
                raise SecError("Nom d’archive EDGAR invalide.")
            if name.split("-")[0] != f"CIK{int(cik(company['cik'])):010d}":
                raise SecError("Archive EDGAR rattachée à un autre CIK.")
            packages.append(self.json(DATA + name, ttl=7 * 86400, force=force))
        result = {}
        keys = ("accessionNumber", "filingDate", "primaryDocument", "fileNumber")
        for package in reversed(packages):
            forms = package.get("form")
            if not isinstance(forms, list) or not all(isinstance(package.get(k), list) and len(package[k]) == len(forms) for k in keys):
                raise SecError("Colonnes des archives EDGAR incomplètes.")
            for index, form in enumerate(forms):
                if form in FORMS:
                    item = {key: package[key][index] for key in keys}
                    item["form"] = form
                    result[accession(item["accessionNumber"])] = item
        return result

    def document(self, identifier, entry, *, force=False):
        path = str(entry["primaryDocument"])
        if not re.fullmatch(r"(?:[\w.-]+/)*[\w.-]+\.xml", path, re.I) or ".." in path:
            raise SecError("Document XML d’origine non identifiable.")
        url = f"{ARCHIVES}{cik(identifier)}/{accession(entry['accessionNumber'])}/{path.rsplit('/',1)[-1]}"
        return self.get(url, ttl=3650 * 86400, force=force), url
