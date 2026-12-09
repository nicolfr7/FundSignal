"""French display transformations. Export and model inputs stay numeric."""
import pandas as pd

from dashboard.components import fr, measure

MISSING = "Donnée manquante"
UNAVAILABLE = "Non disponible"
NOT_APPLICABLE = "Non applicable"
INDEFINITE = "Montant indéterminé"
UNOBSERVED = "Cible non observable"
THRESHOLD = "Seuil de classification du modèle"


def date_fr(value):
    return pd.Timestamp(value).strftime("%d/%m/%Y") if pd.notna(value) and value != "" else UNAVAILABLE


def time_fr(value):
    return pd.to_datetime(value, utc=True).strftime("%d/%m/%Y à %H:%M:%S UTC") if pd.notna(value) and value != "" else UNAVAILABLE


def money(value, *, compact=False, missing=MISSING):
    if pd.isna(value):
        return missing
    if compact and abs(value) >= 1e9:
        return f"{fr(value/1e9, 2)} Md USD"
    if compact and abs(value) >= 1e6:
        return f"{fr(value/1e6, 2)} M USD"
    return f"{fr(value, 2)} USD"


def percentage(value):
    return measure(value, True, 2) if pd.notna(value) else MISSING


def cell(value):
    if pd.isna(value):
        return MISSING
    if isinstance(value, float):
        return fr(value, 0 if value.is_integer() else 4)
    return str(value)


def display_frame(frame):
    result = frame.copy()
    for col in result:
        name = str(col).lower()
        if "(usd)" in name:
            result[col] = result[col].map(money)
        elif name in {"score l1", "score top-20"}:
            result[col] = result[col].map(percentage)
        elif "(utc)" in name or name == "récupération utc":
            result[col] = result[col].map(time_fr)
        elif name in {"date", "date du dépôt", "dépôt", "première vente", "publication"}:
            result[col] = result[col].map(date_fr)
        elif pd.api.types.is_string_dtype(result[col]) or result[col].dtype == object:
            result[col] = result[col].map(lambda value: value if pd.notna(value) else UNAVAILABLE)
        elif result[col].isna().any():
            result[col] = result[col].map(cell)
    return result
