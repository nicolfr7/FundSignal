"""Compare imbalance interventions with frozen hyperparameters and purged folds."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from research.advanced_models.advanced_models import PREP, SOURCE, dense_float32, sha256
from research.baseline.baseline_models import raw_development, split_contract
from research.feature_selection.feature_selection import cached, metadata_for_fold, prepare, ROOT
from research.feature_selection.feature_selection_methods import fold_windows
from research.hyperparameter_tuning.hyperparameter_tuning import ARTIFACTS as TUNING, REPORTS as TUNING_REPORTS
from research.class_imbalance.imbalance_methods import choose, class_ratio, fit_intervention, match_point, operating_curve, plan
from research.data_preparation.prepare_training_data import load_config
from research.hyperparameter_tuning.tuning_methods import RECIPES, design_fold
from research.hyperparameter_tuning.tuning_report import get_reference

CONFIG=ROOT/"configs"/"imbalance_config.json"
REPORTS=ROOT/"reports"/"imbalance"
ARTIFACTS=ROOT/"artifacts"/"imbalance"


def group_coverage(raw, meta, y, idx):
    rows=[]
    kept=np.unique(idx)
    population=np.arange(len(y))
    for scope,index in (("all",population),("majority",population[y==0])):
        included=np.intersect1d(index,kept)
        sector=raw.industry.fillna("[missing]")
        for name in sorted(sector.iloc[index].unique()):
            original=index[sector.iloc[index].eq(name).to_numpy()]
            retained=np.intersect1d(original,included)
            rows.append((scope,name,len(original),len(retained),meta.cik.iloc[original].nunique(),
                         meta.cik.iloc[retained].nunique()))
    return rows


def run(config_path=CONFIG, output=REPORTS, artifacts=ARTIFACTS):
    cfg=load_config(config_path)
    frozen=load_config(TUNING/"frozen_candidates.json")
    advanced=frozen["advanced_config"]
    prep,metadata,y,overview=split_contract(PREP)
    raw=raw_development(metadata,prep,SOURCE)
    original_hash=sha256(SOURCE)
    if original_hash!=frozen["source_sha256"]:
        raise ValueError("Source differs from the tuned model inputs.")
    fingerprints={key:sha256(PREP/key) for key in frozen["fingerprint"]}
    if fingerprints!=frozen["fingerprint"]:
        raise ValueError("Development alignment differs from tuning.")
    signature=hashlib.sha256(json.dumps([1,cfg,frozen,version("imbalanced-learn"),
                                       sha256(TUNING/"validation_predictions.csv.gz")],sort_keys=True).encode()).hexdigest()
    artifacts,output=Path(artifacts),Path(output)
    for path in [artifacts,artifacts/"checkpoints",output/"tables"]:
        path.mkdir(parents=True,exist_ok=True)
    checkpoints=artifacts/"checkpoints"
    dates=metadata["train"].filing_date
    rows,coverage,windows,fold_points=[],[],[],[]
    folds={}
    candidates=plan(cfg)
    for year,ti,pi,vi in fold_windows(dates,cfg["fold_years"]):
        windows.extend(metadata_for_fold(year,(ti,pi,vi),dates,y["train"]))
        groups=joblib.load(TUNING/f"groups_{year}.joblib")
        if groups["signature"]!=frozen["signature"]:
            raise ValueError("Invalid tuning fold recipe provenance.")
        for recipe in RECIPES:
            design=design_fold(year,raw["train"].iloc[ti],y["train"][ti],
                               raw["train"].iloc[vi],y["train"][vi],groups["payload"][recipe],prep)
            folds[recipe,year]=(design,ti)
    def fold_experiment(recipe,year,exp,method,setting,seed,phase):
        design,ti=folds[recipe,year]
        def compute():
            model,metric,p,idx,sampling=fit_intervention(design,advanced,frozen["parameters"][recipe],method,setting,seed)
            sectors=group_coverage(raw["train"].iloc[ti].reset_index(drop=True),
                                   metadata["train"].iloc[ti].reset_index(drop=True),design.y_train,idx) if method=="under" else []
            return metric,p,sampling,sectors
        metric,p,sampling,sectors=cached(checkpoints,f"{recipe}_{year}_{exp}_{seed}",signature,compute)
        if len(p)!=len(design.y_validation) or metric["positives"]!=int(design.y_validation.sum()):
            raise ValueError("Validation distribution changed.")
        rows.append({"recipe":recipe,"fold":year,"experiment":exp,"method":method,"setting":setting,"seed":seed,
                     "phase":phase,**metric,**sampling})
        coverage.extend((recipe,year,exp,seed,*sector) for sector in sectors)
        if phase=="primary":
            curve=operating_curve(design.y_validation,p)
            for mode in ("recall","precision"):
                for target in cfg[f"{mode}_targets"]:
                    fold_points.append({"recipe":recipe,"fold":year,"experiment":exp,"match":mode,
                                        "target":target,**match_point(curve,mode,target)})
    for recipe in RECIPES:
        for year in cfg["fold_years"]:
            actual_weights=set()
            for exp,method,setting in candidates:
                if method in ("standard","weight"):
                    weight=class_ratio(folds[recipe,year][0].y_train) if setting=="train_ratio" else setting
                    if weight in actual_weights:
                        continue
                    actual_weights.add(weight)
                fold_experiment(recipe,year,exp,method,setting,cfg["seed"],"primary")
    pd.DataFrame(fold_points).to_csv(output/"tables"/"internal_matched_points.csv",index=False)
    internal=pd.DataFrame(rows)
    old=pd.read_csv(TUNING_REPORTS/"tables"/"internal_cv_results.csv")
    audit=[]
    for recipe in RECIPES:
        for year in cfg["fold_years"]:
            now=internal.query("recipe==@recipe and fold==@year and experiment=='standard'").average_precision.item()
            before=old.query("recipe==@recipe and fold==@year and selected").average_precision.item()
            np.testing.assert_allclose(now,before,rtol=1e-8,atol=1e-10)
            audit.append((recipe,year,now,before,folds[recipe,year][0].zero_count))
    summary=internal.groupby(["recipe","method","experiment"],as_index=False).agg(
        average_precision=("average_precision","mean"),ap_std=("average_precision",lambda s:s.std(ddof=0)),
        brier=("brier","mean"),roc_auc=("roc_auc","mean"),log_loss=("log_loss","mean"),
        f1=("f1","mean"),f2=("f2","mean"),recall=("recall","mean"),precision=("precision","mean"),
        fpr=("fpr","mean"),leaves=("leaves","mean"),fit_seconds=("fit_seconds","mean"),ap_gap=("ap_gap","mean"),
        folds=("fold","nunique"))
    summary=summary.loc[summary.folds.eq(len(cfg["fold_years"]))]
    choices,method_leaders={},[]
    for recipe,group in summary.groupby("recipe"):
        choices[recipe]=choose(group.query("method!='standard'"),cfg["near_tie_ap"]).experiment
        for method,data in group.query("method!='standard'").groupby("method"):
            selected=data.sort_values(["average_precision","brier"],ascending=[False,True]).iloc[0]
            method_leaders.append(selected.to_dict())
            if method in ("over","under"):
                exp,kind,setting=next(r for r in candidates if r[0]==selected.experiment)
                for year in cfg["fold_years"]:
                    for seed in cfg["repeat_seeds"]:
                        fold_experiment(recipe,year,exp,kind,setting,seed,"seed_sensitivity")
    manifest={"signature":signature,"source_sha256":original_hash,"selected":choices,"config":cfg,
              "tuning_signature":frozen["signature"],"parameters":frozen["parameters"]}
    (artifacts/"frozen_candidates.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(f"Frozen interventions: {choices}",flush=True)
    from research.hyperparameter_tuning.tuning_report import FULL, LOGISTIC, DUMMY
    standard_names=[FULL,LOGISTIC,DUMMY,*(n+"_tuned" for n in RECIPES)]
    probabilities=get_reference(TUNING/"validation_predictions.csv.gz",standard_names,metadata["validation"],y["validation"])
    results=[]
    final_groups=joblib.load(TUNING/"full_train_groups.joblib")
    if final_groups["signature"]!=frozen["signature"]:
        raise ValueError("Full-train feature recipe provenance mismatch.")
    for recipe,exp in choices.items():
        _,method,setting=next(item for item in candidates if item[0]==exp)
        def refit():
            groups=final_groups["payload"][recipe]
            design=design_fold(2021,raw["train"],y["train"],raw["validation"],y["validation"],groups,prep)
            pre,_,mapping=prepare(raw["train"],"tree",groups,prep["rare_min_count"])
            reference=joblib.load(TUNING/f"{recipe}_tuned.joblib")["payload"]["pipeline"]
            np.testing.assert_allclose(reference.predict_proba(raw["validation"])[:,1],probabilities[recipe+"_tuned"],atol=1e-7)
            model,m,p,idx,sampling=fit_intervention(design,advanced,frozen["parameters"][recipe],method,setting,cfg["seed"])
            pipeline=Pipeline([*pre.steps,("dense",FunctionTransformer(dense_float32)),("classifier",model)])
            sectors=group_coverage(raw["train"],metadata["train"],y["train"],idx) if method=="under" else []
            return {"pipeline":pipeline,"prediction":p,"metrics":m,"sampling":sampling,"groups":groups,
                    "mapping":mapping,"sectors":sectors}
        bundle=cached(artifacts,recipe+"_rebalanced",signature,refit)
        probabilities[recipe+"_rebalanced"]=bundle["prediction"]
        results.append({"model":recipe+"_rebalanced","recipe":recipe,"experiment":exp,"method":method,
                        "setting":setting,**bundle["metrics"],**bundle["sampling"]})
        coverage.extend((recipe,"full_train",exp,cfg["seed"],*sector) for sector in bundle["sectors"])
    if original_hash!=sha256(SOURCE):
        raise ValueError("Source dataset was modified.")
    from research.class_imbalance.imbalance_report import summarize
    return summarize(output,artifacts,cfg,metadata,y,raw,probabilities,results,pd.DataFrame(rows),summary,
                     pd.DataFrame(method_leaders),pd.DataFrame(windows),coverage,audit,overview,signature)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--reports",type=Path,default=REPORTS)
    parser.add_argument("--artifacts",type=Path,default=ARTIFACTS)
    args=parser.parse_args()
    print(run(args.config,args.reports,args.artifacts))


if __name__=="__main__":
    main()
