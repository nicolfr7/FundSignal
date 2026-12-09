"""Prepare and evaluate the frozen 2024 holdout in separate commands."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from research.baseline.baseline_models import raw_development, split_contract
from research.explainability.explainability_methods import encoded_mapping, verify_hashes
from research.evaluation.final_evaluation_methods import audit_history, expect_alignment, read_tail, NAMES, PRIMARY, COMPACT, FULL, LOGISTIC, DUMMY
from research.explainability.model_explainability import FROZEN, PREP, ROOT, SOURCE, read_frozen, sha256
from research.data_preparation.preprocessing import CANDIDATES, ID, TARGET
from research.hyperparameter_tuning.tuning_report import get_reference

CONFIG = ROOT / "configs/final_evaluation_config.json"
REPORT = ROOT / "reports/final_evaluation"
PRIVATE = ROOT / "artifacts/final_evaluation"
LOCK = PRIVATE / "evaluation_lock.json"
SCORES = PRIVATE / "scores.csv.gz"
SEC = ROOT / "sec_form_d"
CHECKLIST = ROOT / "reports/explainability/final_evaluation_checklist.md"
EVALUATION_DIR = Path(__file__).resolve().parent
LOCKED_SOURCE_PATHS = {
    **{path.name: path for path in EVALUATION_DIR.glob("final_evaluation*.py")},
    "model_evaluation.py": EVALUATION_DIR / "model_evaluation.py",
    "threshold_methods.py": ROOT / "research/calibration/threshold_methods.py",
    "explainability_methods.py": ROOT / "research/explainability/explainability_methods.py",
    "calibration_methods.py": ROOT / "research/calibration/calibration_methods.py",
    "build_ml_dataset.py": ROOT / "research/data_preparation/build_ml_dataset.py",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def development():
    prep, meta, y, split = split_contract(PREP)
    raw = raw_development(meta, prep, SOURCE)
    meta["test"] = pd.read_csv(PREP / "test_metadata.csv", dtype={c:str for c in ID[:3]}, parse_dates=["filing_date"])
    n = len(meta["test"])
    preceding = int(split.rows.sum()) - n
    frames = read_tail(SOURCE, preceding, n, [*ID, *CANDIDATES])
    expect_alignment(frames, meta["test"])
    raw["test"] = frames.loc[:, list(CANDIDATES)]
    return meta, y, raw, split, preceding


def model_paths(manifest):
    return {**{k:FROZEN / v["artifact"] for k,v in manifest["candidates"].items()},
            FULL:ROOT / f"artifacts/advanced_models/{FULL}.joblib",
            DUMMY:ROOT / f"artifacts/advanced_models/{DUMMY}.joblib",
            LOGISTIC:ROOT / f"artifacts/baseline/{LOGISTIC}.joblib"}


def validation_reference(meta, y):
    names = {k:f"{k}_original" if k in (PRIMARY,COMPACT) else k for k in NAMES}
    scores = get_reference(FROZEN / "validation_predictions.csv.gz", list(names.values()), meta, y)
    return {k:scores[v] for k,v in names.items()}


def load_pipelines(manifest):
    advanced_path = ROOT / "artifacts/advanced_models/run_metadata.json"
    advanced = read_json(advanced_path)
    verify_hashes(ROOT, advanced["sha256"])
    fixed = read_json(ROOT / "artifacts/tuning/frozen_candidates.json")["advanced_config"]["xgboost"]
    pipelines, thresholds = {}, {}
    for name,path in model_paths(manifest).items():
        saved = joblib.load(path)
        pipe = saved if name == LOGISTIC else saved["pipeline"]
        check_is_fitted(pipe[-1])
        if name in (PRIMARY,COMPACT):
            entry = manifest["candidates"][name]
            mask = pipe.named_steps["source_mask"]
            params = pipe[-1].get_params()
            if (saved["method"] != "original" or entry["method"] != "original" or saved["calibrator"] is not None
                or saved["thresholds"] != entry["thresholds"] or list(saved["groups"]) != entry["groups"]
                or list(mask.groups) != entry["groups"] or mask.include_year or params["scale_pos_weight"] != 1
                or any(params.get(k) != v for k,v in {**fixed, **entry["parameters"]}.items())):
                raise ValueError(f"Frozen pipeline, probability method or parameters differ for {name}.")
            thresholds[name] = entry["thresholds"]
        else:
            if name in (FULL,DUMMY) and saved["signature"] != advanced["signature"]:
                raise ValueError(f"Training signature differs for {name}.")
            thresholds[name] = {"default":.5}
        pipelines[name] = pipe
    return pipelines, {k:thresholds[k] for k in NAMES}


def prepare():
    if LOCK.exists():
        raise FileExistsError("An existing evaluation lock must be reused.")
    cfg = read_json(CONFIG)
    manifest = read_frozen()
    checklist = CHECKLIST.read_text(encoding="utf-8")
    if len([line for line in checklist.splitlines() if line.startswith("- ")]) != 9:
        raise ValueError("Unexpected final-evaluation checklist.")
    head = git("rev-parse","HEAD")
    if not head.startswith(cfg["reference_commit"]):
        raise ValueError("Unexpected evaluation reference commit.")
    meta,y,raw,split,_ = development()
    last_decision = str(split.set_index("split").loc["validation","last_deadline"].date())
    if last_decision != manifest["decision_latest_maturity"] or pd.Timestamp(last_decision) >= meta["test"].filing_date.min():
        raise ValueError("Development labels were not mature before test.")
    audit,coverage = audit_history(SEC,meta["test"],raw["test"])
    if any(set(X.columns) & set([*ID,TARGET]) for X in raw.values()):
        raise ValueError("Identifiers or target in predictors.")
    pipes,cuts = load_pipelines(manifest)
    prior = validation_reference(meta["validation"],y["validation"])
    predictions = {period: meta[period].copy() for period in meta}
    checks = []
    for name in NAMES:
        pipe = pipes[name]
        pv = pipe.predict_proba(raw["validation"])[:,1].astype(float)
        np.testing.assert_allclose(pv,prior[name],rtol=0,atol=1e-8)
        predictions["validation"][name] = pv
        predictions["train"][name] = pipe.predict_proba(raw["train"])[:,1]
        start = perf_counter()
        matrix = pipe[:-1].transform(raw["test"])
        transformed = perf_counter()
        predictions["test"][name] = pipe[-1].predict_proba(matrix)[:,1].astype(float)
        end = perf_counter()
        groups = manifest["candidates"].get(name,{}).get("groups")
        if groups is not None:
            width,trees = (246,179) if name==PRIMARY else (205,160)
            mapping = encoded_mapping(pipe,groups)
            if (matrix.shape != (7006,width) or matrix.dtype != np.float32 or not np.isfinite(matrix).all()
                or len(mapping) != width or mapping.encoded_column.duplicated().any()
                or pipe[-1].get_booster().num_boosted_rounds() != trees):
                raise ValueError(f"Incorrect test design or tree count for {name}.")
            leaves = int(pipe[-1].get_booster().trees_to_dataframe().Feature.eq("Leaf").sum())
        else:
            trees = pipe[-1].get_booster().num_boosted_rounds() if name==FULL else None
            leaves = None
        checks.append({"model":name,"source_groups":len(groups) if groups is not None else None,
                       "encoded":matrix.shape[1],"trees":trees,"leaves":leaves,
                       "bytes":model_paths(manifest)[name].stat().st_size,"transform_seconds":transformed-start,
                       "inference_seconds":end-transformed,"validation_max_error":float(max(abs(pv-prior[name])))})
    np.testing.assert_allclose(predictions["test"][DUMMY],y["train"].mean(),atol=1e-12,rtol=0)
    PRIVATE.mkdir(parents=True,exist_ok=True)
    pd.concat([frame.assign(period=period) for period,frame in predictions.items()],ignore_index=True).to_csv(
        SCORES,index=False,compression={"method":"gzip","mtime":0})
    files = [CONFIG,CHECKLIST,SOURCE,FROZEN/"validation_predictions.csv.gz",FROZEN/"frozen_decisions.json",
             ROOT/"configs/frozen_decisions.json", ROOT/"artifacts/advanced_models/run_metadata.json",
             *model_paths(manifest).values(), *PREP.glob("*_metadata.csv"),
             PREP/"run_config.json",PREP/"train_labels.csv",PREP/"validation_labels.csv",
             SEC/"output/archive_manifest.csv",SEC/"output/sec_filings_merged.csv.gz",
             ROOT/"reports/explainability/tables/grouped_shap_importance.csv",
             ROOT/"reports/explainability/tables/financial_block_importance.csv",
             ROOT/"configs/explainability_config.json", *LOCKED_SOURCE_PATHS.values()]
    manifest_time = git("log","-1","--format=%cI","--","configs/frozen_decisions.json")
    payload = {"config":cfg,"git_commit":head,"decision_commit_timestamp":manifest_time,
               "decision_latest_maturity":last_decision,"decisions_documented_before_test":False,
               "locked_utc":datetime.now(timezone.utc).isoformat(),"sha256":{str(p.relative_to(ROOT)):sha256(p) for p in files},
               "scores_sha256":sha256(SCORES),"thresholds":cuts,"model_audit":checks,"coverage":coverage,
               "history_audit":audit.to_dict("records"),"split":json.loads(split.to_json(orient="records",date_format="iso"))}
    write_json(LOCK,payload)
    print(f"Locked label-free predictions: {payload['scores_sha256']}")


def checked_lock():
    payload = read_json(LOCK)
    for relative, digest in payload["sha256"].items():
        path = LOCKED_SOURCE_PATHS.get(relative)
        verify_hashes(ROOT, {str(path.relative_to(ROOT)) if path is not None else relative: digest})
    if sha256(SCORES) != payload["scores_sha256"]:
        raise ValueError("Locked scores digest mismatch.")
    manifest = read_frozen()
    for k,v in payload["thresholds"].items():
        expected = manifest["candidates"][k]["thresholds"] if k in (PRIMARY,COMPACT) else {"default":.5}
        if v != expected:
            raise ValueError(f"Locked thresholds differ for {k}.")
    return payload,manifest


def evaluate():
    from research.evaluation.final_evaluation_report import analyze
    lock,manifest = checked_lock()
    meta,y,raw,_,preceding = development()
    saved = pd.read_csv(SCORES, dtype={c:str for c in ID[:3]},parse_dates=["filing_date"],float_precision="round_trip")
    scores = {}
    for period in meta:
        frame = saved.loc[saved.period.eq(period)]
        expect_alignment(frame,meta[period])
        scores[period] = {k:frame[k].to_numpy() for k in NAMES}
        if any(not (np.isfinite(p).all() and ((0<=p)&(p<=1)).all()) for p in scores[period].values()):
            raise ValueError("Invalid locked probabilities.")
    outcomes = read_tail(SOURCE,preceding,len(meta["test"]),[*ID,TARGET])
    expect_alignment(outcomes,meta["test"])
    if set(outcomes[TARGET]) != {0,1}:
        raise ValueError("Invalid test outcomes.")
    y["test"] = outcomes[TARGET].to_numpy()
    analyze(REPORT,PRIVATE,lock,manifest,meta,y,raw,scores)
    checked_lock()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["prepare","evaluate"])
    args = parser.parse_args()
    {"prepare":prepare,"evaluate":evaluate}[args.phase]()

