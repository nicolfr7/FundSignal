"""Index public legal names without importing an issuer's financial data."""
from pathlib import Path
import re
from zipfile import ZipFile

import pandas as pd

from dashboard.analyses import DATABASE, database
from dashboard.sec_store import schema


def names_schema(connection):
    connection.execute("""CREATE TABLE IF NOT EXISTS sec_archive_names
        (accession TEXT PRIMARY KEY, cik TEXT NOT NULL, name TEXT NOT NULL, quarter TEXT NOT NULL)""")
    connection.execute("""CREATE TABLE IF NOT EXISTS sec_name_quarters
        (quarter TEXT PRIMARY KEY, signature TEXT NOT NULL)""")
    connection.execute("CREATE INDEX IF NOT EXISTS sec_archive_names_cik ON sec_archive_names(cik, quarter DESC)")


def index_names(folder, original, path=DATABASE, progress=lambda *_: None):
    files = sorted(file for file in Path(folder).glob("*.zip") if re.fullmatch(r"\d{4}q[1-4]", file.stem))
    if not files:
        raise ValueError("Aucune archive trimestrielle SEC locale.")
    desired = set(original.cik)
    for index, file in enumerate(files, 1):
        quarter = file.stem
        stat = file.stat()
        signature = f"{stat.st_size}:{stat.st_mtime_ns}"
        with database(path) as connection:
            schema(connection)
            names_schema(connection)
            if connection.execute("SELECT signature FROM sec_name_quarters WHERE quarter=?", (quarter,)).fetchone() == (signature,):
                progress(index, len(files))
                continue
        with ZipFile(file) as archive:
            name = next((name for name in archive.namelist() if name.lower().endswith("issuers.tsv")), None)
            if not name:
                raise ValueError(f"Table des émetteurs absente dans {file.name}.")
            with archive.open(name) as stream:
                data = pd.read_csv(stream, sep="\t", dtype=str, encoding="utf-8-sig",
                                   usecols=lambda key: key in {"ACCESSIONNUMBER", "IS_PRIMARYISSUER_FLAG", "CIK", "ENTITYNAME"}
                                   or "PREVIOUSNAME" in key)
        data = data.loc[data.IS_PRIMARYISSUER_FLAG.str.strip().str.lower().isin(["true", "1", "y", "yes"])]
        data = data.assign(CIK=data.CIK.str.strip().str.lstrip("0"),
                           ACCESSIONNUMBER=data.ACCESSIONNUMBER.str.replace("-", "", regex=False))
        data = data.loc[data.CIK.isin(desired) & data.ENTITYNAME.notna() & data.ACCESSIONNUMBER.str.fullmatch(r"[0-9]{18}", na=False)]
        legal, aliases = [], []
        for item in data.itertuples(index=False):
            entity = item.ENTITYNAME.strip()
            if not entity:
                continue
            legal.append((item.ACCESSIONNUMBER, item.CIK, entity, quarter))
            aliases.extend((item.CIK, value.strip()) for key, value in item._asdict().items()
                           if (key == "ENTITYNAME" or "PREVIOUSNAME" in key) and pd.notna(value)
                           and value.strip().casefold() not in ("", "none", "n/a"))
        with database(path) as connection:
            schema(connection)
            names_schema(connection)
            connection.execute("DELETE FROM sec_archive_names WHERE quarter=?", (quarter,))
            connection.executemany("INSERT OR REPLACE INTO sec_archive_names VALUES (?, ?, ?, ?)", legal)
            connection.executemany("INSERT OR IGNORE INTO sec_names VALUES (?, ?)", aliases)
            connection.execute("INSERT OR REPLACE INTO sec_name_quarters VALUES (?, ?)", (quarter, signature))
        progress(index, len(files))


def name_coverage(original, path=DATABASE):
    with database(path) as connection:
        names_schema(connection)
        names = {code for code, in connection.execute("SELECT DISTINCT cik FROM sec_archive_names")}
    count = set(original.cik)
    return len(count), len(count & names)
