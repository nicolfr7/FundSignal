"""Run purged hyperparameter optimization and freeze both candidates before comparison."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from research.advanced_models.advanced_models import ARTIFACTS as ADVANCED_ARTIFACTS, CONFIG as ADVANCED_CONFIG, PREP, SOURCE
from research.advanced_models.advanced_models import atomic_joblib, dense_float32, sha256
from research.baseline.baseline_models import ARTIFACTS as BASELINE_ARTIFACTS, CONFIG as BASELINE_CONFIG
from research.baseline.baseline_models import raw_development, split_contract
from research.feature_selection.feature_selection import ARTIFACTS as SELECTION_ARTIFACTS, CONFIG as SELECTION_CONFIG
from research.feature_selection.feature_selection import REPORTS as SELECTION_REPORTS, cached, metadata_for_fold, prepare
from research.feature_selection.feature_selection_methods import fold_windows
from research.data_preparation.prepare_training_data import ROOT, load_config
from research.hyperparameter_tuning.tuning_methods import RECIPES, choose_trial, design_fold, evaluate, fitted_classifier, run_study, train_only_groups, trial_table

CONFIG = ROOT/"configs"/"tuning_config.json"
ARTIFACTS = ROOT/"artifacts"/"tuning"
REPORTS = ROOT/"reports"/"tuning"


def run(config_path=CONFIG, output=REPORTS, artifacts=ARTIFACTS, *, search_only=False):
    cfg = load_config(config_path)
    setup = {"advanced": load_config(ADVANCED_CONFIG), "baseline": load_config(BASELINE_CONFIG),
             "selection": load_config(SELECTION_CONFIG)}
    prep, ids, y, overview = split_contract(PREP)
    raw = raw_development(ids, prep, SOURCE)
    source_hash = sha256(SOURCE)
    fingerprint = {name: sha256(PREP/name) for name in ("train_metadata.csv", "train_labels.csv",
                                                        "validation_metadata.csv", "validation_labels.csv")}
    versions = {name: version(name) for name in ("optuna","xgboost","scikit-learn","pandas","numpy","shap")}
    signature = hashlib.sha256(json.dumps([1, cfg, setup, prep, source_hash, fingerprint, versions],
                                         sort_keys=True).encode()).hexdigest()
    artifacts, output = Path(artifacts), Path(output)
    tables_dir = output/"tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    X = raw["train"]
    yy = y["train"]
    dates = ids["train"].filing_date
    previous = pd.read_csv(SELECTION_REPORTS/"tables"/"internal_cv_results.csv")
    designs = {name: [] for name in RECIPES}
    windows, groups_audit, zero_audit = [], [], []
    for year, train, purge, validation in fold_windows(dates, cfg["fold_years"]):
        windows.extend(metadata_for_fold(year, (train, purge, validation), dates, yy))
        groups = cached(artifacts, f"groups_{year}", signature,
                        lambda: train_only_groups(X.iloc[train], yy[train], prep, setup))
        for name in RECIPES:
            previous_fit = previous.query("fold == @year and configuration == @name").iloc[0]
            groups_audit.append((name, year, "|".join(groups[name]), previous_fit.groups == "|".join(groups[name])))
            design = design_fold(year, X.iloc[train], yy[train], X.iloc[validation], yy[validation], groups[name], prep)
            designs[name].append(design)
            zero_audit.append((name, year, design.X_train.size, design.zero_count,
                               int(np.isnan(design.X_train).sum()), design.X_train.shape[1]))
    windows = pd.DataFrame(windows)
    windows.to_csv(tables_dir/"fold_windows.csv", index=False)
    groups_audit = pd.DataFrame(groups_audit, columns=["recipe","fold","groups","matches_prior_recipe"])
    groups_audit.to_csv(tables_dir/"fold_feature_audit.csv", index=False)
    pd.DataFrame(zero_audit, columns=["recipe","fold","cells","explicit_zeros","nans","encoded_columns"]).to_csv(
        tables_dir/"zero_audit.csv", index=False)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    studies, trial_frames, fold_records, selections = {}, [], [], {}
    for name in RECIPES:
        study = run_study(artifacts/"studies.sqlite", name, designs[name], cfg, setup["advanced"], signature)
        studies[name] = study
        frame = trial_table(study)
        trial_frames.append(frame)
        pd.concat(trial_frames).to_csv(tables_dir/"optuna_trials.csv", index=False)
        selected = choose_trial(frame, cfg["near_tie_ap"])
        selections[name] = int(selected.trial)
        for trial in study.trials:
            for values in trial.user_attrs.get("folds", []) if trial.state.name == "COMPLETE" else []:
                fold_records.append({"recipe":name, "trial":trial.number, "selected":trial.number==selected.trial,
                                     "reference":trial.user_attrs["is_reference"], **values})
    trials = pd.concat(trial_frames, ignore_index=True)
    internal = pd.DataFrame(fold_records)
    internal.to_csv(tables_dir/"internal_cv_results.csv", index=False)
    chosen = trials.loc[[int(trials.index[(trials.recipe==name)&(trials.trial==number)][0])
                         for name,number in selections.items()]]
    chosen.to_csv(tables_dir/"best_hyperparameters.csv", index=False)
    manifest = {"signature":signature, "source_sha256":source_hash, "selected":selections,
                "parameters":{n:dict(studies[n].trials[t].params) for n,t in selections.items()},
                "versions":versions,"config":cfg,"advanced_config":setup["advanced"],"fingerprint":fingerprint,
                "near_tie_rule":"AP within tolerance, then AP standard deviation, Brier, leaves, time, and trial number"}
    (artifacts/"frozen_candidates.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if search_only:
        return output
    groups = cached(artifacts, "full_train_groups", signature, lambda: train_only_groups(X, yy, prep, setup))
    results, predictions = [], {}
    for name in RECIPES:
        def fit():
            pre, design, mapping = prepare(X, "tree", groups[name], prep["rare_min_count"])
            train = dense_float32(design)
            validation = dense_float32(pre.transform(raw["validation"]))
            model, seconds = fitted_classifier(train, yy, setup["advanced"], manifest["parameters"][name])
            scores, p = evaluate(model, train, yy, validation, y["validation"])
            pipeline = Pipeline([*pre.steps, ("dense", FunctionTransformer(dense_float32)), ("classifier",model)])
            np.testing.assert_allclose(p[:12], pipeline.predict_proba(raw["validation"].head(12))[:,1])
            return {"pipeline":pipeline,"mapping":mapping,"groups":groups[name],"predictions":p,
                    "metrics":{**scores,"fit_seconds":seconds,"encoded_count":len(mapping),"group_count":len(groups[name])},
                    "parameters":manifest["parameters"][name]}
        result = cached(artifacts,name+"_tuned",signature,fit)
        path = artifacts/(name+"_tuned.joblib")
        predictions[name+"_tuned"] = result["predictions"]
        results.append({"model":name+"_tuned", **result["metrics"],"artifact_bytes":path.stat().st_size})
    if source_hash != sha256(SOURCE):
        raise ValueError("Source dataset changed.")
    from research.hyperparameter_tuning.tuning_report import summarize
    return summarize(output, artifacts, cfg, ids, y, raw, studies, trials, internal, chosen, results,
                     predictions, groups_audit, windows, signature)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--search-only", action="store_true")
    args = parser.parse_args()
    print(run(args.config,args.reports,args.artifacts,search_only=args.search_only))


if __name__=="__main__":
    main()
