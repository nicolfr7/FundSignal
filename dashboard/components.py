"""Shared projection layout and display formatting."""
from html import escape

import streamlit as st

from dashboard.data_loader import REPORTS
from dashboard.model_loader import NAMES

LABELS = {
    "average_precision": "AP", "roc_auc": "ROC-AUC", "brier": "Brier", "f1": "F1",
    "recall": "Rappel", "precision": "Précision", "log_loss": "Perte logarithmique",
    "target_24m": "Cible à 24 mois", "filing_year": "Année", "industry": "Secteur",
    "entity_type": "Type d’entité", "offering_amount": "Montant offert (USD)",
    "amount_sold": "Montant vendu (USD)", "investor_count": "Investisseurs",
    "previous_round_count": "Financements antérieurs", "model": "Modèle", "label": "Modèle",
    "threshold": "Seuil", "tp": "VP", "tn": "VN", "fp": "FP", "fn": "FN",
    "feature": "Variable", "definition": "Définition", "role": "Rôle",
    "mean_abs": "Importance absolue", "normalized_share": "Part de l’importance",
    "recipe": "Recette", "trial": "Essai", "leaves": "Feuilles", "group": "Groupe",
    "mean_probability": "Probabilité moyenne", "observed_rate": "Fréquence observée",
    "budget": "Capacité de revue", "false_alerts": "Fausses alertes",
    "precision_at_k": "Précision", "recall_at_k": "Rappel", "lift": "Lift",
    "n": "Effectif", "ci_lower": "Borne basse", "ci_upper": "Borne haute",
    "replicates": "Réplications", "status": "Statut", "reason": "Justification",
    "first_date": "Début", "last_date": "Fin", "last_deadline": "Dernier label mûr",
    "rows": "Dépôts", "split": "Partition", "group_count": "Groupes sources",
    "filings": "Dépôts", "detected": "Positifs retrouvés", "unique_issuers": "Émetteurs distincts",
    "method": "Méthode", "period": "Période", "selected": "Retenue",
    "encoded_column": "Colonne encodée", "coefficient": "Coefficient",
    "fold": "Pli", "difference": "Écart", "reference": "Référence",
    "metric": "Métrique", "block": "Bloc", "rule": "Règle", "ap_gap": "Écart d’AP",
    "mean_abs_shap": "Contribution SHAP absolue moyenne",
    "fanova_importance": "Importance fANOVA",
    "l1_selection_frequency": "Fréquence de sélection L1",
    "previous_reported_funding": "Financements antérieurs déclarés (USD)",
    "days_since_last_round": "Jours depuis le dernier financement",
    "company_age": "Âge de l’émetteur", "n_estimators": "Arbres",
    "max_depth": "Profondeur maximale", "learning_rate": "Taux d’apprentissage",
    "min_child_weight": "Poids minimal d’un nœud enfant",
    "subsample": "Fraction de dépôts", "colsample_bytree": "Fraction de variables par arbre",
    "gamma": "Gamma", "reg_alpha": "Régularisation L1", "reg_lambda": "Régularisation L2",
}

CSS = """
<style>
.block-container {max-width: 1440px; padding: 2rem 3.2rem 3rem}
[data-testid="stSidebar"] {background: #101f30; border-right: 1px solid #26384e}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong {color:#81c7ff}
[data-testid="stSkillsNudge"], [data-testid="stSkillsNudgeAnchor"] {display:none!important}
h1,h2,h3 {letter-spacing:-.025em}
.hero {padding: 25px 30px 21px; border: 1px solid #304762;
  border-radius: 16px; background: linear-gradient(118deg,#142c48,#132235 68%);
  margin: 0 0 18px}
.hero .section {color:#8acbff; font-size:.8rem; letter-spacing:.13em; font-weight:700}
.hero h1 {font-size:clamp(2rem,4vw,3.8rem); margin:.28rem 0 .45rem; line-height:1.04}
.hero p {color:#becde0; max-width:76ch; font-size:1.05rem; margin:.5em 0}
[data-testid="stMetric"] {background:#132438; border:1px solid #2a4057;
  border-radius:13px; padding:13px 15px; min-height:82px}
[data-testid="stMetricValue"] {color:#eaf5ff; font-weight:700; font-size:1.85rem}
[data-testid="stMetricLabel"] {color:#b4c6da}
[data-testid="stCaptionContainer"] {color:#b4c6da}
.pipeline {display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:7px;margin:12px 0}
.pipeline span {border:1px solid #304962;border-radius:8px;padding:12px;background:#142639;text-align:center}
@media (max-width:710px) {.block-container {padding:1.25rem 1rem}}
</style>
"""


def hero(title, section, description=""):
    st.markdown(f'<section class="hero"><div class="section">{escape(section)}</div>'
                f'<h1>{escape(title)}</h1><p>{escape(description)}</p></section>',
                unsafe_allow_html=True)


def pipeline(*steps):
    st.markdown('<div class="pipeline">' + ''.join(f'<span>{escape(s)}</span>' for s in steps)
                + '</div>', unsafe_allow_html=True)


def fr(value, digits=0):
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def measure(value, percent=False, digits=5):
    return fr(value * (100 if percent else 1), digits) + (" %" if percent else "")


def name(code):
    return NAMES.get(code, code)


def data_grid(frame, **kwargs):
    st.dataframe(frame.rename(columns=LABELS), hide_index=True, width="stretch", **kwargs)


def image(stage, filename, caption=None):
    st.image(str(REPORTS / stage / "figures" / f"{filename}.png"), caption=caption,
             width="stretch")

