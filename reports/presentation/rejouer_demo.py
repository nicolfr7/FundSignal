"""Présenter un dépôt de validation avec le modèle figé, hors ligne."""
import argparse
from pathlib import Path
import math
import sys

import joblib
import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))



def archived_demo():
    from research.baseline.baseline_models import raw_development, split_contract
    from research.explainability.model_explainability import FROZEN, PREP, SOURCE, read_frozen

    recipe = "l1_selected"
    manifest = read_frozen()
    entry = manifest["candidates"][recipe]
    artifact = joblib.load(FROZEN / entry["artifact"])
    pipe = artifact["pipeline"]
    cut = entry["thresholds"]["f1"]
    local = ROOT / "artifacts/explainability"
    archived = joblib.load(local / f"{recipe}_private_cases.joblib")[0]
    case = archived["identified_accession"]
    cfg, meta, _, _ = split_contract(PREP)
    validation = meta["validation"]
    idx = np.flatnonzero(validation.accession_number.eq(case))
    if len(idx) != 1:
        raise ValueError("Le dossier archivé doit apparaître une seule fois en validation.")
    raw = raw_development(meta,cfg,SOURCE)["validation"].iloc[idx]
    matrix = pipe[:-1].transform(raw)
    with np.load(local / f"{recipe}_aligned_arrays.npz") as saved:
        np.testing.assert_array_equal(matrix,saved["encoded"][idx])
    prob = float(pipe[-1].predict_proba(matrix)[0,1])
    np.testing.assert_allclose(prob,archived["probability"],rtol=0,atol=1e-8)
    base = float(archived["expected_margin"])
    parts = archived["contributions"]
    rebuilt = base + sum(parts.values()) + archived["other_group_sum"]
    np.testing.assert_allclose(rebuilt,archived["margin"],rtol=0,atol=2e-5)
    np.testing.assert_allclose(expit(rebuilt),prob,rtol=0,atol=2e-6)
    decision=int(prob>=cut)
    assert decision==archived["predicted"]
    print("CAS DE VALIDATION DÉJÀ EXPLIQUÉ — aperçu sans identifiant ni date")
    print(f"Financements antérieurs observés : {int(raw.previous_round_count.iloc[0])}")
    print(f"Délai depuis le dernier dépôt disponible : {'non' if math.isnan(raw.days_since_last_round.iloc[0]) else 'oui'}")
    print(f"Format du pipeline figé : {matrix.shape[1]} colonnes, {matrix.dtype}")
    print(f"Score L1 : {prob:.6f} | seuil F1 : {cut:.6f} | classe : {decision}")
    print(f"Marge de référence SHAP : {base:+.5f}")
    labels = {"entity_type":"Type d'entité","previous_reported_funding":"Fonds historiquement déclarés",
              "company_age":"Ancienneté","funding_completion_rate":"Part de l'offre vendue",
              "amount_sold":"Montant vendu","previous_average_round_amount":"Montant moyen historique",
              "previous_round_count":"Nombre de financements antérieurs",
              "days_since_first_observed_round":"Délai depuis le premier financement observé"}
    for key,value in parts.items():
        print(f"  {labels.get(key,key)} : {value:+.5f} log-odds")
    print(f"  Somme des autres groupes : {archived['other_group_sum']:+.5f}")
    print(f"Marge reconstruite : {rebuilt:+.5f} (sigmoïde ≈ {expit(rebuilt):.6f})")
    print("Usage : examiner le dossier. Le score ne certifie pas une nouvelle levée.")


def portable_demo():
    from xgboost import DMatrix

    from research.explainability.explainability_methods import encoded_mapping
    from quick_start import load_release, predictors, validation_sample

    frame, models = load_release(ROOT)
    pipeline, cut = models["l1_selected"]
    row = predictors(validation_sample(frame, size=1))
    matrix = pipeline[:-1].transform(row)
    model = pipeline[-1]
    score = float(model.predict_proba(matrix)[0, 1])
    contributions = model.get_booster().predict(DMatrix(matrix), pred_contribs=True)[0]
    margin = contributions.sum(dtype=float)
    np.testing.assert_allclose(expit(margin), score, rtol=0, atol=2e-6)
    mapping = encoded_mapping(pipeline, pipeline.named_steps["source_mask"].groups)
    group_contributions = mapping.assign(contribution=contributions[:-1]).groupby("group").contribution.sum()
    top_groups = group_contributions.abs().nlargest(4).index
    print("CAS DE VALIDATION REPRODUCTIBLE — graine 42, sans identifiant ni date")
    print(f"Financements antérieurs observés : {int(row.previous_round_count.iloc[0])}")
    print(f"Format du pipeline figé : {matrix.shape[1]} colonnes, {matrix.dtype}")
    print(f"Score L1 : {score:.6f} | seuil F1 : {cut!r} | classe : {int(score >= cut)}")
    print(f"Marge de référence SHAP : {contributions[-1]:+.5f}")
    labels = {
        "previous_reported_funding": "Fonds historiquement déclarés",
        "days_since_last_round": "Délai depuis le dernier financement",
        "entity_type": "Type d’entité",
        "previous_average_round_amount": "Montant moyen historique",
    }
    for group in top_groups:
        print(f"  {labels.get(group, group)} : {group_contributions[group]:+.5f} log-odds")
    print(f"Marge reconstruite, tous groupes : {margin:+.5f}")
    print("Usage : prioriser la revue. Les contributions expliquent le score du modèle.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived", action="store_true", help="Rejouer le cas original avec les artefacts privés.")
    args = parser.parse_args()
    (archived_demo if args.archived else portable_demo)()


if __name__ == "__main__":
    main()
