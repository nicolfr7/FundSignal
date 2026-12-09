"""Adapt declared inputs to the frozen point-in-time schema."""
from datetime import date
import re

import numpy as np
import pandas as pd

from research.data_preparation.build_ml_dataset import FLAGS, NUM, ratio
from research.data_preparation.preprocessing import BINARY, CANDIDATES, CATEGORICAL, HISTORY

NO_HISTORY = "Aucun financement antérieur observé"
KNOWN = "Financements antérieurs connus"
UNKNOWN = "Historique inconnu ou incomplet"
COUNTS = {name for name in NUM.values() if name.endswith("_count")}
MANUAL_FIELDS = (*CATEGORICAL, *NUM.values(), *FLAGS.values())


def supplied(value):
    return pd.notna(value) and str(value).strip() != ""


def day(value, label):
    if not supplied(value) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(value)):
        raise ValueError(f"{label} : date requise au format AAAA-MM-JJ.")
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise ValueError(f"{label} : date invalide.") from exc


def number(value, label, *, integer=False, minimum=0):
    if not supplied(value):
        return np.nan
    try:
        result = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label} : nombre invalide.") from exc
    if not np.isfinite(result) or result < minimum or (integer and not result.is_integer()):
        raise ValueError(f"{label} : valeur hors du domaine autorisé.")
    return result


def check_current(values, *, official=False):
    if not values["industry"]:
        raise ValueError("Le secteur déclaré est requis pour vérifier le périmètre des offres éligibles.")
    sold = values["amount_sold"]
    if not sold > 0:
        raise ValueError("Le montant vendu doit être strictement positif.")
    total, non = values["investor_count"], values["nonaccredited_investor_count"]
    if not official and (non > total or (non > 0 and values["has_nonaccredited_investors"] == 0)):
        raise ValueError("Les déclarations d’investisseurs non accrédités sont incohérentes.")
    if any(pd.notna(values[k]) and values[k] not in (0, 1) for k in BINARY):
        raise ValueError("Les indicateurs binaires acceptent 0, 1 ou une valeur inconnue.")


def build(values, history, categories, *, official=False):
    if values.get("eligible") not in (True, 1, "1"):
        raise ValueError("Confirmez que le dépôt initial en fonds propres remplit les conditions d’éligibilité.")
    anchor = day(values.get("filing_date"), "Dépôt")
    sale = day(values.get("sale_date"), "Première vente")
    if sale > anchor:
        raise ValueError("La première vente doit précéder le dépôt ou avoir lieu le même jour.")
    status = values.get("history_status")
    if status not in (NO_HISTORY, KNOWN):
        raise ValueError("Précisez l’absence d’antécédents observés ou fournissez l’historique complet des dépôts éligibles.")
    if bool(history) != (status == KNOWN):
        raise ValueError("Le tableau des dépôts antérieurs doit correspondre au statut d’historique.")
    row = {key: values.get(key) if supplied(values.get(key)) else None for key in CATEGORICAL}
    for key, value in row.items():
        if value is not None and value not in categories[key]:
            raise ValueError(f"Modalité hors du référentiel : {key}.")
    row.update({key: number(values.get(key), key, integer=key in COUNTS) for key in NUM.values()})
    row.update({key: number(values.get(key), key, integer=True) for key in FLAGS.values()})
    if values.get("offering_unavailable") in (True, 1, "1") and pd.notna(row["offering_amount"]):
        raise ValueError("Retirez le montant offert ou décochez son indisponibilité.")
    row["offering_amount_unavailable"] = int(pd.isna(row["offering_amount"]))
    check_current(row, official=official)
    if row["has_nonaccredited_investors"] == 0 and pd.isna(row["nonaccredited_investor_count"]):
        row["nonaccredited_investor_count"] = 0
    year = number(values.get("incorporation_year"), "Année de création", integer=True)
    age = anchor.year - year
    if pd.notna(age) and not 0 <= age <= 200:
        raise ValueError("L’année de création doit correspondre à un âge compris entre 0 et 200 ans.")
    row.update(filing_year=anchor.year, filing_month=anchor.month, company_age=age,
               days_from_first_sale_to_filing=(anchor - sale).days)
    dated = []
    references = set()
    for entry in history:
        previous = day(entry.get("date"), "Dépôt antérieur")
        amount = number(entry.get("amount"), "Montant vendu antérieur")
        reference = str(entry.get("reference") or "").strip() if supplied(entry.get("reference")) else ""
        if previous >= anchor or not amount > 0:
            raise ValueError("Chaque dépôt antérieur exige une date strictement antérieure et un montant vendu positif.")
        if reference and reference in references:
            raise ValueError("Une référence de financement antérieur est en double.")
        references.add(reference)
        dated.append((previous, amount))
    dated.sort()
    row.update({key: np.nan for key in HISTORY})
    row["previous_round_count"] = len(dated)
    row["previous_reported_funding"] = sum(amount for _, amount in dated)
    row["days_since_first_observed_round"] = 0
    warnings = []
    if official and (row["nonaccredited_investor_count"] > row["investor_count"]
                     or (row["nonaccredited_investor_count"] > 0 and row["has_nonaccredited_investors"] == 0)):
        warnings.append("Effectifs d’investisseurs contradictoires dans le dépôt. Le pipeline applique les règles d’origine.")
    if dated:
        first, last = dated[0][0], dated[-1][0]
        row.update(days_since_first_observed_round=(anchor-first).days, days_since_last_round=(anchor-last).days)
        if len(dated) == 1 or dated[-2][0] != last:
            row["previous_single_round_amount"] = dated[-1][1]
        else:
            warnings.append("Plusieurs offres lors du dernier jour observé : montant du dernier dépôt et croissance indisponibles.")
    offered, sold, remaining = (row[k] for k in ("offering_amount", "amount_sold", "amount_remaining"))
    if sold > offered or abs(offered - sold - remaining) > 1:
        warnings.append("Montants de l’offre incohérents : le pipeline applique ses règles de nettoyage.")
    if row["sales_commission"] > sold:
        warnings.append("Les commissions dépassent le montant vendu déclaré.")
    if row["investor_count"] == 0:
        warnings.append("Le montant vendu est positif avec zéro investisseur déclaré.")
    frame = pd.DataFrame([row])
    for output, numerator, denominator in (
        ("funding_completion_rate", "amount_sold", "offering_amount"),
        ("average_investment", "amount_sold", "investor_count"),
        ("nonaccredited_investor_share", "nonaccredited_investor_count", "investor_count"),
        ("commission_share", "sales_commission", "amount_sold"),
        ("previous_average_round_amount", "previous_reported_funding", "previous_round_count"),
        ("funding_growth_rate", "amount_sold", "previous_single_round_amount"),
    ):
        frame[output] = ratio(frame[numerator], frame[denominator])
    frame["funding_growth_rate"] -= 1
    frame["log_amount_sold"] = np.log1p(frame.amount_sold)
    frame["log_offering_amount"] = np.log1p(frame.offering_amount)
    if np.isinf(frame.select_dtypes("number")).any().any():
        raise ValueError("Un montant agrégé dépasse le domaine numérique.")
    return frame.loc[:, list(CANDIDATES)], warnings


def validate_prepared(values, categories):
    anchor = day(values.get("filing_date"), "Dépôt")
    row = {}
    for key in CANDIDATES:
        value = values.get(key)
        if key in CATEGORICAL:
            row[key] = value if supplied(value) else None
            if row[key] is not None and row[key] not in categories[key]:
                raise ValueError(f"Modalité hors du référentiel : {key}.")
        else:
            row[key] = number(value, key, integer=key in COUNTS, minimum=-1 if key == "funding_growth_rate" else 0)
    check_current(row)
    if (row["filing_year"], row["filing_month"]) != (anchor.year, anchor.month):
        raise ValueError("Année et mois incompatibles avec la date de dépôt.")
    if not 0 <= row["days_from_first_sale_to_filing"] or row["company_age"] > 200:
        raise ValueError("Délai de première vente ou âge incompatible avec le périmètre.")
    count = row["previous_round_count"]
    total = row["previous_reported_funding"]
    recent, first = row["days_since_last_round"], row["days_since_first_observed_round"]
    last = row["previous_single_round_amount"]
    absent = ("previous_average_round_amount", "days_since_last_round", "previous_single_round_amount", "funding_growth_rate")
    if (count == 0 and (total != 0 or first != 0 or any(pd.notna(row[k]) for k in absent))) or (
        count > 0 and not (total > 0 and 0 < recent <= first and (pd.isna(last) or 0 < last <= total))
    ) or not count >= 0:
        raise ValueError("Historique incomplet ou incompatible avec les conventions du dataset.")
    expected = {
        "offering_amount_unavailable": int(pd.isna(row["offering_amount"])),
        "log_amount_sold": np.log1p(row["amount_sold"]),
        "log_offering_amount": np.log1p(row["offering_amount"]),
    }
    for output, numerator, denominator in (
        ("funding_completion_rate", "amount_sold", "offering_amount"),
        ("average_investment", "amount_sold", "investor_count"),
        ("nonaccredited_investor_share", "nonaccredited_investor_count", "investor_count"),
        ("commission_share", "sales_commission", "amount_sold"),
        ("previous_average_round_amount", "previous_reported_funding", "previous_round_count"),
        ("funding_growth_rate", "amount_sold", "previous_single_round_amount"),
    ):
        expected[output] = row[numerator] / row[denominator] if row[denominator] > 0 else np.nan
    expected["funding_growth_rate"] -= 1
    if any(not np.isclose(row[key], value, equal_nan=True) for key, value in expected.items()):
        raise ValueError("Une variable dérivée ne correspond pas aux valeurs déclarées.")
    return pd.DataFrame([row])
