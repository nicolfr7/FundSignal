"""Shared formatting for FundSignal."""
import streamlit as st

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

def fr(value, digits=0):
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def measure(value, percent=False, digits=5):
    return fr(value * (100 if percent else 1), digits) + (" %" if percent else "")


def data_grid(frame, **kwargs):
    from dashboard.presentation import display_frame

    st.dataframe(display_frame(frame.rename(columns=LABELS)), hide_index=True, width="stretch", **kwargs)
