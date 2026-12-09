"""Run offline inference with the published, hash-verified model bundles."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from research.advanced_models.advanced_models import sha256
from research.evaluation.model_evaluation import metrics
from research.data_preparation.preprocessing import CANDIDATES, CATEGORICAL, ID, TARGET

ROOT = Path(__file__).resolve().parent
DATA = Path("sec_form_d/ml/funding_ml_dataset.csv.gz")
MODELS = Path("artifacts/calibration")
RECIPES = ("l1_selected", "top_20")
WINDOWS = (
    ("2013-01-01", "2018-01-01", 47935),
    ("2018-01-01", "2020-01-01", 21325),
    ("2020-01-01", "2022-01-01", 22811),
    ("2022-01-01", "2024-01-01", 22225),
    ("2024-01-01", "2024-10-01", 7006),
)


def verify(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"Fichier requis absent : {path}")
    if sha256(path) != expected:
        raise ValueError(f"Empreinte SHA-256 différente : {path}")


def load_release(root=ROOT):
    """Check all published binary inputs before loading any serialized model."""
    manifest = json.loads((root / "configs/frozen_decisions.json").read_text(encoding="utf-8"))
    data_pin = next(pin for name, pin in manifest["fingerprints"].items()
                    if Path(name.replace("\\", "/")) == DATA)
    verify(root / DATA, data_pin)
    for recipe in RECIPES:
        decision = manifest["candidates"][recipe]
        verify(root / MODELS / decision["artifact"], decision["sha256"])
    models = {}
    for recipe in RECIPES:
        decision = manifest["candidates"][recipe]
        bundle = joblib.load(root / MODELS / decision["artifact"])
        pipeline = bundle["pipeline"]
        mask = pipeline.named_steps["source_mask"]
        params = pipeline[-1].get_params()
        if (bundle["method"] != "original" or decision["method"] != "original"
                or bundle["calibrator"] is not None or bundle["thresholds"] != decision["thresholds"]
                or list(bundle["groups"]) != decision["groups"] or list(mask.groups) != decision["groups"]
                or mask.include_year or params["scale_pos_weight"] != 1
                or any(params.get(k) != v for k, v in decision["parameters"].items())):
            raise ValueError(f"Décision figée incohérente : {recipe}")
        models[recipe] = (pipeline, decision["thresholds"]["f1"])
    frame = pd.read_csv(root / DATA, dtype={k: str for k in (*ID[:3], *CATEGORICAL)},
                        parse_dates=["filing_date"])
    if (set(frame.columns) != {*ID, *CANDIDATES, TARGET}
            or frame.shape != (121302, 49) or frame.cik.nunique() != 86137
            or frame[ID].isna().any().any() or frame.accession_number.duplicated().any()
            or not frame.filing_date.is_monotonic_increasing or frame[TARGET].isna().any()
            or set(frame[TARGET]) != {0, 1} or int(frame[TARGET].sum()) != 28213):
        raise ValueError("Le schéma ou les effectifs du jeu de données sont inattendus.")
    for start, stop, count in WINDOWS:
        if frame.filing_date.between(start, stop, inclusive="left").sum() != count:
            raise ValueError(f"Partition temporelle inattendue : {start} à {stop}")
    return frame, models


def predictors(frame):
    return frame.loc[:, list(CANDIDATES)]


def validation_sample(frame, size=5):
    cohort = frame.loc[frame.filing_date.between("2020-01-01", "2022-01-01", inclusive="left")]
    return cohort.sample(n=size, random_state=42)


def evaluate_holdout(frame, models, root=ROOT):
    cohort = frame.loc[frame.filing_date.between("2024-01-01", "2024-10-01", inclusive="left")]
    X = predictors(cohort)
    reference_path = root / "reports/final_evaluation/tables/model_comparison.csv"
    reference = pd.read_csv(reference_path) if reference_path.is_file() else None
    if reference is not None:
        reference = reference.loc[reference.period.eq("test") & reference.rule.eq("f1")].set_index("model")
    keys = ("average_precision", "roc_auc", "brier", "f1", "recall", "precision")
    rows = []
    for recipe, (pipeline, cut) in models.items():
        scores = pipeline.predict_proba(X)[:, 1].astype(float)
        result = metrics(cohort[TARGET].to_numpy(), scores, cut)
        if reference is not None:
            np.testing.assert_allclose([result[k] for k in keys], reference.loc[recipe, list(keys)].astype(float),
                                       rtol=0, atol=1e-8, err_msg=f"La métrique diffère de la référence archivée : {recipe}")
            np.testing.assert_array_equal([result[k] for k in ("tp", "tn", "fp", "fn")],
                                          reference.loc[recipe, ["tp", "tn", "fp", "fn"]].astype(int))
        rows.append({"model": recipe, "threshold": cut, **{k: result[k] for k in keys}})
    return len(cohort), int(cohort[TARGET].sum()), pd.DataFrame(rows), reference is not None


def main():
    parser = argparse.ArgumentParser(description="Exécuter hors ligne les modèles figés dont les empreintes ont été vérifiées.")
    parser.add_argument("--evaluate", action="store_true", help="Recalculer les métriques des deux modèles figés sur la cohorte 2024.")
    args = parser.parse_args()
    frame, models = load_release()
    print(f"Empreintes SHA-256 vérifiées. {len(frame):,} dépôts, {frame.cik.nunique():,} émetteurs, {frame.shape[1]} colonnes.")
    print(f"Dépôts positifs : {frame[TARGET].sum():,} ({frame[TARGET].mean():.2%}).")
    sample = predictors(validation_sample(frame))
    print("Échantillon reproductible de validation (graine 42, identifiants omis).")
    for recipe, (pipeline, cut) in models.items():
        p = pipeline.predict_proba(sample)[:, 1]
        print(f"  {recipe}, seuil F1 figé {cut!r}")
        for i, value in enumerate(p, 1):
            print(f"    observation {i} : score={value:.6f}, classe prédite={int(value >= cut)}")
    if args.evaluate:
        n, positives, results, verified = evaluate_holdout(frame, models)
        print(f"\nJanvier à septembre 2024 : {n:,} dépôts, {positives:,} positifs.")
        print(results.rename(columns={"model":"Modèle", "threshold":"Seuil", "average_precision":"AP", "roc_auc":"ROC-AUC", "brier":"Brier", "f1":"F1", "recall":"Rappel", "precision":"Précision"}).to_string(index=False, float_format=lambda x: f"{x:.8f}"))
        print("Les métriques correspondent aux résultats archivés." if verified else "La référence agrégée archivée est absente.")


if __name__ == "__main__":
    main()

