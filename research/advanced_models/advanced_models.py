"""Fit, resume and evaluate tree baselines on the sealed temporal protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from research.baseline.baseline_models import (
    ARTIFACTS as BASELINE_ARTIFACTS, CONFIG as BASELINE_CONFIG,
    REPORTS as BASELINE_REPORTS, SPLITS, raw_development, split_contract, validate_design,
)
from research.evaluation.model_evaluation import metrics
from research.data_preparation.prepare_training_data import ARTIFACTS as PREP, ROOT, SEC, load_config
from research.data_preparation.preprocessing import CATEGORICAL, ID, TARGET, make_preprocessor

CONFIG = ROOT / "configs" / "advanced_models_config.json"
REPORTS = ROOT / "reports" / "advanced_models"
ARTIFACTS = ROOT / "artifacts" / "advanced_models"
SOURCE = SEC / "ml" / "funding_ml_dataset.csv.gz"
FAMILIES = ("decision_tree", "random_forest", "xgboost")
REFERENCE = "full_standard"


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dense_float32(X):
    """Preserve real zeros for the XGBoost tree booster."""
    X = X.astype(np.float32, copy=False)
    return X.toarray() if sparse.issparse(X) else X


def experiment_plan(widths):
    for include_year in (True, False):
        for features in widths if include_year else ("full",):
            for family in FAMILIES:
                for weighting in ("standard", "balanced"):
                    name = f"{family}_{features}_{weighting}" + ("" if include_year else "_no_year")
                    yield name, family, features, weighting, include_year


def make_classifier(family, weighting, y, config):
    seed = config["seed"]
    balanced = weighting == "balanced"
    if family == "dummy":
        return DummyClassifier(strategy="prior", random_state=seed)
    params = {**config[family], "random_state": seed}
    if family == "xgboost":
        counts = np.bincount(y, minlength=2)
        return XGBClassifier(**params, device="cpu", n_jobs=config["n_jobs"], importance_type="gain",
                             scale_pos_weight=float(counts[0]/counts[1]) if balanced else 1.)
    params["class_weight"] = "balanced" if balanced else None
    if family == "random_forest":
        return RandomForestClassifier(**params, n_jobs=config["n_jobs"])
    return DecisionTreeClassifier(**params)


def atomic_joblib(payload, path):
    temporary = path.with_suffix(".tmp")
    joblib.dump(payload, temporary, compress=3)
    temporary.replace(path)


def baseline_predictions(metadata, y):
    val = pd.read_csv(BASELINE_ARTIFACTS / "validation_predictions.csv.gz",
                      dtype={name: str for name in ID[:3]}, parse_dates=["filing_date"])
    pd.testing.assert_frame_equal(val[ID], metadata["validation"])
    np.testing.assert_array_equal(val[TARGET], y["validation"])
    tables = {name: pd.read_csv(BASELINE_REPORTS / "tables" / f"{name}_metrics.csv") for name in SPLITS}
    probabilities = {name: val[name].to_numpy() for name in tables["validation"].model}
    for row in tables["validation"].itertuples():
        recomputed = metrics(y["validation"], probabilities[row.model])
        np.testing.assert_allclose([recomputed[k] for k in ("roc_auc", "average_precision", "brier")],
                                   [row.roc_auc, row.average_precision, row.brier])
    return tables, probabilities


def feature_groups(names):
    groups = {}
    for i, name in enumerate(names):
        kind, field = name.split("__", 1)
        if kind == "category":
            field = next(category for category in CATEGORICAL if field.startswith(category + "_"))
        groups.setdefault(field, []).append(i)
    return groups


def process(config_path, report_dir, artifact_dir, *, fit_only=False, force=False):
    config = load_config(config_path)
    baseline_cfg = load_config(BASELINE_CONFIG)
    widths = baseline_cfg["expected_widths"]
    prep_cfg, metadata, y, overview = split_contract(PREP)
    raw = raw_development(metadata, prep_cfg, SOURCE)
    sources = [SOURCE, PREP / "run_config.json",
               *(PREP / f"{split}_{suffix}.csv" for split in SPLITS for suffix in ("metadata", "labels")),
               *(PREP / f"{cfg}_tree.joblib" for cfg in widths),
               *(PREP / f"{cfg}_tree_{split}.npz" for cfg in widths for split in SPLITS)]
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in sources}
    versions = {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "joblib")}
    signature = hashlib.sha256(json.dumps([1, config, baseline_cfg, versions, hashes], sort_keys=True).encode()).hexdigest()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    validation_p, rows, benchmark, native, mapping = {}, {s: [] for s in SPLITS}, [], [], []
    plan = [("dummy_prior", "dummy", "full", "prior", True), *experiment_plan(widths)]
    designs = None
    current_design = None
    for name, family, features, weighting, include_year in plan:
        key = features, include_year
        if key != current_design:
            current_design = key
            if include_year:
                pre = joblib.load(PREP / f"{features}_tree.joblib")
                designs = {s: sparse.load_npz(PREP / f"{features}_tree_{s}.npz").tocsr() for s in SPLITS}
                for s in SPLITS:
                    np.testing.assert_allclose(pre.transform(raw[s].head(10)).toarray(), designs[s][:10].toarray())
            else:
                pre = make_preprocessor(features, "tree", min_count=prep_cfg["rare_min_count"],
                                        include_filing_year=False).fit(raw["train"])
                designs = {s: pre.transform(raw[s]).tocsr() for s in SPLITS}
            names = validate_design(pre, features, widths, include_year, designs, metadata)
        is_xgb = family == "xgboost"
        X = {s: dense_float32(designs[s]) for s in SPLITS} if is_xgb else designs
        target = artifact_dir / f"{name}.joblib"
        saved = joblib.load(target) if target.exists() and not force else None
        if saved is not None and saved["signature"] != signature:
            raise ValueError(f"Incompatible checkpoint {target.name}. Use --force or a new artifact directory.")
        if saved is None:
            model = make_classifier(family, weighting, y["train"], config)
            start = perf_counter()
            model.fit(X["train"], y["train"])
            train_seconds = perf_counter() - start
            pipeline_steps = [("preprocessor", pre)]
            if is_xgb:
                pipeline_steps.append(("dense_float32", FunctionTransformer(dense_float32)))
            pipeline_steps.append(("classifier", model))
            pipeline = Pipeline(pipeline_steps)
            model.predict_proba(X["validation"][:32])
            times = []
            for _ in range(3):
                start = perf_counter()
                model.predict_proba(X["validation"])
                times.append(perf_counter() - start)
            saved = {"signature": signature, "pipeline": pipeline, "model": name,
                     "family": family, "configuration": features, "weighting": weighting,
                     "filing_year": include_year, "train_seconds": train_seconds,
                     "prediction_seconds": float(np.median(times))}
            atomic_joblib(saved, target)
            print(f"Saved {name} ({train_seconds:.2f}s)", flush=True)
        else:
            print(f"Resumed {name}", flush=True)
        pipeline = saved["pipeline"]
        model = pipeline.named_steps["classifier"]
        np.testing.assert_allclose(pipeline.predict_proba(raw["validation"].head(10))[:, 1],
                                   model.predict_proba(X["validation"][:10])[:, 1], rtol=1e-6)
        info = {"model": name, "family": family, "configuration": features, "weighting": weighting,
                "filing_year": include_year, "features": len(names)}
        for s in SPLITS:
            p = model.predict_proba(X[s])[:, 1].astype(float, copy=False)
            rows[s].append({**info, **metrics(y[s], p)})
            if s == "validation":
                validation_p[name] = p
        depth, leaves, trees = np.nan, np.nan, 0
        if family == "decision_tree":
            depth, leaves, trees = model.get_depth(), model.get_n_leaves(), 1
        elif family == "random_forest":
            depth = max(t.get_depth() for t in model.estimators_)
            leaves = sum(t.get_n_leaves() for t in model.estimators_)
            trees = len(model.estimators_)
        elif is_xgb:
            booster = model.get_booster()
            trees = booster.num_boosted_rounds()
            tree_data = booster.trees_to_dataframe()
            leaves = int(tree_data.Feature.eq("Leaf").sum())
            scores = booster.get_score(importance_type="gain")
        benchmark.append({**info, "fit_seconds": saved["train_seconds"],
                          "validation_predict_seconds": saved["prediction_seconds"],
                          "artifact_bytes": target.stat().st_size, "depth": depth, "leaves": leaves,
                          "trees": trees, "parameters": json.dumps(model.get_params(), default=str, sort_keys=True)})
        if family != "dummy":
            values = np.array([scores.get(f"f{i}", 0.) for i in range(len(names))]) if is_xgb else model.feature_importances_
            total = values.sum()
            for group, columns in feature_groups(names).items():
                for i in columns:
                    mapping.append((name, i, names[i], group))
                    native.append((name, family, "mean_split_gain" if is_xgb else "impurity_decrease", names[i],
                                   group, values[i], values[i]/total if total else 0.))
        del X, model, saved, pipeline

    verified = all(sha256(ROOT / name) == digest for name, digest in hashes.items())
    if not verified:
        raise RuntimeError("An input changed during the run.")
    details = {"signature": signature, "source_unchanged": verified, "sha256": hashes,
               "config": config, "versions": versions, "development_splits": list(SPLITS)}
    (artifact_dir / "run_metadata.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    if fit_only:
        return artifact_dir
    from research.advanced_models.advanced_model_report import analyze
    reference_tables, reference_p = baseline_predictions(metadata, y)
    return analyze(report_dir, artifact_dir, config, baseline_cfg, metadata, y, overview, raw, validation_p,
                   reference_tables, reference_p, rows, benchmark, native, mapping)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(process(args.config, args.reports, args.artifacts, fit_only=args.fit_only, force=args.force))


if __name__ == "__main__":
    from research.advanced_models.advanced_models import main as stable_entry_point

    stable_entry_point()
