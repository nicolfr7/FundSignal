"""Use the published pipelines for inference and exact additive contributions."""
import numpy as np
from scipy.special import expit
from xgboost import DMatrix

from research.explainability.explainability_methods import encoded_mapping
from quick_start import evaluate_holdout, predictors

NAMES = {
    "l1_selected": "XGBoost L1", "top_20": "XGBoost Top-20",
    "full_standard": "Régression logistique Full", "dummy_prior": "Dummy Prior",
    "xgboost_full_standard_no_year": "XGBoost Full sans année",
    "xgboost_full_standard": "XGBoost Full avec année",
    "decision_tree_full_balanced": "Arbre Full équilibré",
    "random_forest_full_balanced": "Forêt Full équilibrée",
    "l1_selected_tuned": "L1 réglé", "top_20_tuned": "Top-20 réglé",
    "xgboost_l1_selected": "L1 avant réglage", "xgboost_top_20": "Top-20 avant réglage",
    "l1_selected_rebalanced": "L1 sous-échantillonné", "top_20_rebalanced": "Top-20 pondéré",
}
BLOCK_LABELS = {
    "Historical funding": "Historique financier", "Current financing": "Financement actuel",
    "Investors": "Investisseurs", "Company and sector": "Entreprise et secteur",
    "Geography": "Géographie", "Governance": "Gouvernance", "Timing": "Calendrier",
    "Data quality": "Qualité des données", "Offering structure and costs": "Structure et coûts de l’offre",
}


def probabilities(models, row):
    return {name: (float(pipeline.predict_proba(predictors(row))[0, 1]), cutoff)
            for name, (pipeline, cutoff) in models.items()}


def explain(pipeline, row):
    matrix = pipeline[:-1].transform(predictors(row))
    classifier = pipeline[-1]
    result = classifier.get_booster().predict(DMatrix(matrix), pred_contribs=True)[0]
    mapping = encoded_mapping(pipeline, pipeline.named_steps["source_mask"].groups)
    signed = mapping.assign(contribution=result[:-1].astype(float))
    groups = signed.groupby("group").contribution.sum()
    blocks = signed.groupby("block").contribution.sum()
    base = float(result[-1])
    margin = base + float(groups.sum())
    score = float(classifier.predict_proba(matrix)[0, 1])
    np.testing.assert_allclose(expit(margin), score, rtol=0, atol=2e-6)
    return base, margin, score, groups, blocks


def reproduce(frame, models):
    result = evaluate_holdout(frame, models)
    if not result[-1]:
        raise FileNotFoundError("Le tableau de comparaison final est absent.")
    return result

