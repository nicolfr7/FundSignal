"""CSV contracts and vectorized inference on eligible rows."""
from io import BytesIO

import pandas as pd

from dashboard.analyses import record
from dashboard.features import MANUAL_FIELDS, NO_HISTORY, build, validate_prepared
from research.data_preparation.preprocessing import CANDIDATES
from quick_start import predictors

LIMIT = 5000
PREPARED = ("filing_date", *CANDIDATES)
SIMPLE = ("filing_date", "sale_date", "eligible", "history_status", "incorporation_year",
          "offering_unavailable", *MANUAL_FIELDS)
SIMPLE_REQUIRED = ("filing_date", "sale_date", "eligible", "history_status", "industry", "amount_sold")


def parse(content, prepared, categories):
    if len(content) > 10 * 1024 * 1024:
        raise ValueError("Le fichier dépasse la limite de 10 Mio.")
    try:
        data = pd.read_csv(BytesIO(content), dtype=str, keep_default_na=False, nrows=LIMIT + 1)
    except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError("Le CSV doit être encodé en UTF-8 et séparé par des virgules.") from error
    if len(data) > LIMIT:
        raise ValueError(f"Le fichier dépasse la limite de {LIMIT} lignes.")
    if data.empty:
        raise ValueError("Le fichier ne contient aucune déclaration.")
    missing = set(PREPARED if prepared else SIMPLE_REQUIRED) - set(data)
    if missing:
        raise ValueError("Colonnes requises absentes : " + ", ".join(sorted(missing)))
    valid, errors = [], []
    for index, values in enumerate(data.to_dict("records"), 2):
        reference = values.get("reference") or values.get("accession_number") or f"Ligne {index}"
        try:
            if prepared:
                row, warnings = validate_prepared(values, categories), []
            else:
                if values["history_status"] != NO_HISTORY:
                    raise ValueError("Le format simplifié accepte uniquement l’absence d’antécédents observés.")
                row, warnings = build(values, [], categories)
            valid.append((row, reference, values["filing_date"], warnings))
        except ValueError as error:
            errors.append({"Ligne": index, "Référence": reference, "Statut de validation": str(error)})
    return valid, errors


def score(valid, models):
    if not valid:
        return []
    frame = pd.concat([entry[0] for entry in valid], ignore_index=True)
    predictions = {key: (pipeline.predict_proba(predictors(frame))[:, 1], threshold)
                   for key, (pipeline, threshold) in models.items()}
    return [record(row, reference, filing_date, "CSV", models,
                   scores={key: (float(values[index]), threshold) for key, (values, threshold) in predictions.items()},
                   warnings=warnings)
            for index, (row, reference, filing_date, warnings) in enumerate(valid)]
