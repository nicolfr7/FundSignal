"""French rendering of SEC categories and published variable descriptions."""
from functools import lru_cache

import pandas as pd

from dashboard.data_loader import table
from research.data_preparation.preprocessing import CATEGORICAL

INDUSTRIES = {
    "Other": "Autre", "Other Technology": "Autres technologies", "Biotechnology": "Biotechnologies",
    "Commercial": "Immobilier commercial", "Residential": "Immobilier résidentiel",
    "Other Real Estate": "Autres activités immobilières", "Other Health Care": "Autres activités de santé",
    "Manufacturing": "Industrie manufacturière", "Investing": "Investissement",
    "REITS and Finance": "Sociétés foncières et finance", "Oil and Gas": "Pétrole et gaz",
    "Retailing": "Commerce de détail", "Business Services": "Services aux entreprises",
    "Other Banking and Financial Services": "Autres services bancaires et financiers",
    "Other Energy": "Autres activités énergétiques", "Agriculture": "Agriculture",
    "Computers": "Informatique", "Pharmaceuticals": "Industrie pharmaceutique",
    "Telecommunications": "Télécommunications", "Restaurants": "Restauration",
    "Insurance": "Assurance", "Hospitals and Physicians": "Hôpitaux et médecins",
    "Medical Equipment": "Équipement médical", "Health Insurance": "Assurance santé",
    "Airlines and Airports": "Transport aérien et aéroports", "Travel": "Voyages",
    "Tourism": "Tourisme", "Environmental Services": "Services environnementaux",
    "Electric Utilities": "Services électriques", "Energy Conservation": "Économies d’énergie",
    "Coal Mining": "Extraction de charbon", "Other Travel": "Autres activités de voyage",
    "Other Health": "Autres activités de santé",
}
ENTITIES = {
    "Corporation": "Société", "Limited Liability Company": "Société à responsabilité limitée",
    "Limited Partnership": "Société en commandite", "General Partnership": "Société en nom collectif",
    "Business Trust": "Fiducie commerciale", "Other": "Autre",
}


INDUSTRIES.update({
    "Commercial Banking": "Banque commerciale", "Construction": "Construction",
    "Investment Banking": "Banque d’investissement", "Lodging and Conventions": "Hébergement et congrès",
    "Tourism and Travel Services": "Tourisme et services de voyage",
})
REGIONS = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "Californie",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "District de Columbia",
    "FL": "Floride", "GA": "Géorgie (États-Unis)", "HI": "Hawaï", "ID": "Idaho",
    "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky",
    "LA": "Louisiane", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
    "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri",
    "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire",
    "NJ": "New Jersey", "NM": "Nouveau-Mexique", "NY": "New York", "NC": "Caroline du Nord",
    "ND": "Dakota du Nord", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon",
    "PA": "Pennsylvanie", "RI": "Rhode Island", "SC": "Caroline du Sud", "SD": "Dakota du Sud",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginie",
    "WA": "Washington", "WV": "Virginie-Occidentale", "WI": "Wisconsin", "WY": "Wyoming",
    "A0": "Alberta, Canada", "A1": "Colombie-Britannique, Canada", "A2": "Manitoba, Canada",
    "A3": "Nouveau-Brunswick, Canada", "A4": "Terre-Neuve, Canada", "A5": "Nouvelle-Écosse, Canada",
    "A6": "Ontario, Canada", "A7": "Île-du-Prince-Édouard, Canada", "A8": "Québec, Canada",
    "A9": "Saskatchewan, Canada", "B0": "Yukon, Canada", "Z4": "Canada (fédéral)",
    "X0": "Royaume-Uni", "X1": "États-Unis", "PR": "Porto Rico",
    "C3": "Australie", "D0": "Bermudes", "D5": "Brésil", "E9": "Îles Caïmans",
    "I0": "France", "2M": "Allemagne", "L2": "Irlande", "L3": "Israël", "2Q": "Géorgie",
    "O5": "Mexique", "U0": "Singapour", "V8": "Suisse", "D8": "Îles Vierges britanniques",
}
JURISDICTIONS = {
    "CALIFORNIA": "Californie", "FLORIDA": "Floride", "GEORGIA": "Géorgie (États-Unis)",
    "NORTH CAROLINA": "Caroline du Nord", "SOUTH CAROLINA": "Caroline du Sud",
    "VIRGINIA": "Virginie", "WEST VIRGINIA": "Virginie-Occidentale", "PENNSYLVANIA": "Pennsylvanie",
    "BRITISH COLUMBIA, CANADA": "Colombie-Britannique, Canada", "CANADA (FEDERAL LEVEL)": "Canada (fédéral)",
    "CAYMAN ISLANDS": "Îles Caïmans", "UNITED KINGDOM": "Royaume-Uni", "GERMANY": "Allemagne",
    "SWITZERLAND": "Suisse", "NETHERLANDS": "Pays-Bas", "IRELAND": "Irlande", "FRANCE": "France",
    "SPAIN": "Espagne", "PORTUGAL": "Portugal", "BELGIUM": "Belgique", "JAPAN": "Japon",
    "CHINA": "Chine", "AUSTRALIA": "Australie", "ISRAEL": "Israël", "INDIA": "Inde",
}
VALUES = {
    "industry": INDUSTRIES, "entity_type": ENTITIES,
    "incorporation_jurisdiction": JURISDICTIONS,
    "incorporation_age_category": {"withinFiveYears": "Cinq ans ou moins",
                                   "overFiveYears": "Plus de cinq ans", "yetToBeFormed": "En cours de constitution"},
    "revenue_range": {
        "$1 - $1,000,000": "1 à 1 000 000 USD", "$1,000,001 - $5,000,000": "1 000 001 à 5 000 000 USD",
        "$5,000,001 - $25,000,000": "5 000 001 à 25 000 000 USD",
        "$25,000,001 - $100,000,000": "25 000 001 à 100 000 000 USD",
        "No Revenues": "Aucun chiffre d’affaires", "Not Applicable": "Sans objet",
        "Decline to Disclose": "Non communiqué", "Over $100,000,000": "Plus de 100 000 000 USD",
    },
}


def field(key):
    glossary = dictionary()
    if key.endswith("_unknown"):
        return "Information manquante · " + field(key.removesuffix("_unknown"))
    return glossary.get(key, {
        "has_previous_funding": "Antécédent observé", "previous_day_ambiguous": "Dernier jour avec plusieurs offres",
        "invalid_history_value": "Historique incohérent", "invalid_current_value": "Valeur du dépôt invalide",
        "amounts_inconsistent": "Montants incohérents", "investor_counts_inconsistent": "Effectifs incohérents",
        "positive_sales_zero_investors": "Ventes avec zéro investisseur",
        "commission_share_above_one": "Commissions supérieures aux ventes",
    }.get(key, key))


@lru_cache(maxsize=1)
def dictionary():
    return table("eda", "data_dictionary").set_index("feature").definition.to_dict()


def display(value, key):
    if pd.isna(value):
        return "Non renseigné"
    if key == "state_or_country":
        return f"{REGIONS[value]} ({value})" if value in REGIONS else f"Code SEC {value}"
    if key == "incorporation_jurisdiction":
        return JURISDICTIONS.get(value, value.title())
    return VALUES.get(key, {}).get(value, value)


def categories(frame):
    return {key: tuple(sorted(frame[key].dropna().unique())) for key in CATEGORICAL}
