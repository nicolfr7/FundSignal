"""Describe fitted transformations and computed attributions without refitting."""
import pandas as pd

from dashboard.labels import display, field
from dashboard.presentation import INDEFINITE, MISSING, NOT_APPLICABLE, cell, money
from research.explainability.explainability_methods import encoded_mapping
from research.feature_selection.feature_selection_methods import ALIASES
from research.data_preparation.preprocessing import CANDIDATES, CATEGORICAL
from quick_start import predictors

AMOUNTS = {"offering_amount", "amount_sold", "amount_remaining", "minimum_investment",
           "sales_commission", "finders_fee", "proceeds_for_related_persons", "average_investment",
           "previous_reported_funding", "previous_average_round_amount", "previous_single_round_amount"}


def describe_value(item, key, value):
    inputs = item.get("inputs") or {}
    if pd.isna(value):
        if key in inputs.get("indefinite", []) and key not in inputs.get("overrides", {}):
            return INDEFINITE
        if key in {"previous_average_round_amount", "previous_single_round_amount", "days_since_last_round",
                   "funding_growth_rate"} and item["features"].get("previous_round_count") == 0:
            return NOT_APPLICABLE
        return MISSING
    if key in AMOUNTS:
        return money(value)
    if key in CATEGORICAL:
        return display(value, key)
    return cell(value)


def quality(item, pipeline):
    row = predictors(pd.DataFrame([item["features"]]))
    steps = pipeline.named_steps
    mask = steps["source_mask"]
    prep = steps["preprocessor"]
    cleaner = prep.named_steps["features"]
    prepared = cleaner.transform(mask.transform(row))
    fitted = prep.named_steps["encode"].named_transformers_
    mapping = encoded_mapping(pipeline, mask.groups)
    enc = fitted["category"]
    levels = enc._encode_levels(prepared.loc[:, list(enc.feature_names_in_)])
    numbers = fitted["numeric"].named_steps["impute"]
    flags = fitted["indicator"]
    medians = dict(zip(numbers.feature_names_in_, numbers.statistics_, strict=True))
    codes = dict(zip(flags.feature_names_in_, flags.statistics_, strict=True))
    dependencies = set()
    for fields in mapping.dependencies:
        dependencies.update(fields.split("|"))
    inputs = item.get("inputs") or {}
    provenance = {value["Variable"]: value["Nature"] for value in inputs.get("provenance", [])}
    out = []
    for key in CANDIDATES:
        raw = row[key].iloc[0]
        name = next((name for name, source in cleaner.plan_.items() if source == key), None)
        used = name is not None and (key in dependencies or ALIASES.get(key, key) in mask.groups)
        transformed = "—"
        detail = describe_value(item, key, raw)
        if used and name in levels:
            level = levels[name].iloc[0]
            translated = {"__MISSING__": "Catégorie manquante", "__RARE__": "Catégorie rare", "__UNKNOWN__": "Catégorie inconnue"}
            transformed, handling = translated.get(level, str(level)), "Encodage indicateur de la catégorie"
        elif used and name is not None:
            result = prepared[name].iloc[0]
            if pd.isna(result) and name in medians:
                result, handling = medians[name], "Médiane apprise" if medians[name] != 0 else "Valeur apprise par l’imputeur médian (0)"
            elif pd.isna(result) and name in codes:
                result, handling = codes[name], "Code d’absence −1"
            else:
                handling = "Règles de nettoyage du pipeline"
            transformed = describe_value(item, key, result)
        elif used:
            handling = "Dépendance d’une variable calculée"
        if not used:
            handling = "Exclue du modèle"
        out.append({"Code": key, "Variable": field(key), "Valeur brute": detail,
                    "Après prétraitement": transformed, "Disponibilité": "Disponible" if pd.notna(raw) else detail,
                    "Origine": provenance.get(key, item["source"]), "Traitement": handling,
                    "Utilisée": "Oui" if used else "Non",
                    "NaN natif": "Non transmis" if used else "Sans objet"})
    return pd.DataFrame(out)


def factors(item, groups, pipeline):
    clean = pipeline.named_steps["preprocessor"].named_steps["features"].transform(
        pipeline.named_steps["source_mask"].transform(predictors(pd.DataFrame([item["features"]])))).iloc[0]
    return pd.DataFrame([{
        "Facteur": field(key), "Valeur": describe_value(item, key, item["features"].get(key, clean.get(key))),
        "Contribution (log-odds)": float(value), "Sens": "Hausse" if value > 0 else "Baisse" if value < 0 else "Neutre",
    } for key, value in groups.reindex(groups.abs().sort_values(ascending=False).index).items()])
