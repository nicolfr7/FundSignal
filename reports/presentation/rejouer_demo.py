"""Rejouer hors ligne une prédiction déjà expliquée sur la validation 2020–2021."""
from pathlib import Path
import math
import sys

import joblib
import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

from baseline_models import raw_development, split_contract
from model_explainability import FROZEN, PREP, SOURCE, read_frozen


def main():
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


if __name__ == "__main__":
    main()

