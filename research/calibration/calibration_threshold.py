"""Freeze calibration and decision rules while keeping the final reserve sealed."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from research.advanced_models.advanced_models import PREP,SOURCE,atomic_joblib,sha256
from research.baseline.baseline_models import raw_development,split_contract,subgroup_metrics,CONFIG as BASELINE_CONFIG
from research.calibration.calibration_methods import apply_mapping,bins,calibration_coefficients,fit_mapping,select_method
from research.class_imbalance.class_imbalance import ARTIFACTS as IMBALANCE
from research.feature_selection.feature_selection import ROOT,cached,metadata_for_fold
from research.feature_selection.feature_selection_methods import fold_windows
from research.hyperparameter_tuning.hyperparameter_tuning import ARTIFACTS as TUNING,REPORTS as TUNING_REPORTS
from research.class_imbalance.imbalance_methods import augmented,operating_curve
from research.evaluation.model_evaluation import metrics
from research.data_preparation.prepare_training_data import load_config
from research.data_preparation.preprocessing import ID,TARGET
from research.calibration.threshold_methods import at_threshold,cost_rules,enrich,lift,policies
from research.hyperparameter_tuning.tuning_methods import RECIPES,design_fold,fitted_classifier
from research.hyperparameter_tuning.tuning_report import get_reference,FULL,LOGISTIC,DUMMY

CONFIG=ROOT/"configs"/"calibration_config.json"
REPORTS=ROOT/"reports"/"calibration"
ARTIFACTS=ROOT/"artifacts"/"calibration"
METHODS=("original","platt","isotonic")


def assert_mature(dates,boundary):
    if (dates+pd.DateOffset(months=24)).max()>=pd.Timestamp(boundary):
        raise ValueError("Labels are not mature before evaluation.")


def paired(y,probs,cik,specs,cfg):
    codes,issuers=pd.factorize(cik)
    rng=np.random.default_rng(cfg["seed"])
    keys=["brier","log_loss","average_precision","roc_auc","f1","precision","recall",
          *[f"cost_ratio_{r}" for r in cfg["cost_ratios"]]]
    values={label:[] for label,*_ in specs}
    for _ in range(cfg["bootstrap_replicates"]):
        weights=np.bincount(rng.integers(len(issuers),size=len(issuers)),minlength=len(issuers))[codes]
        scores={}
        for label,a,ta,b,tb in specs:
            for n,cut in ((a,ta),(b,tb)):
                if (n,cut) not in scores:
                    d=metrics(y,probs[n],cut,weights)
                    d.update({f"cost_ratio_{r}":(d["fp"]+r*d["fn"])/d["n"] for r in cfg["cost_ratios"]})
                    scores[n,cut]=d
            values[label].append([scores[a,ta][k]-scores[b,tb][k] for k in keys])
    return pd.DataFrame([(label,k,len(issuers),len(v),*np.quantile(np.asarray(v)[:,i],[.025,.975]))
                         for label,v in values.items() for i,k in enumerate(keys)],
                         columns=["contrast","metric","issuers","replicates","ci_lower","ci_upper"])


def run(config_path=CONFIG,output=REPORTS,artifacts=ARTIFACTS):
    cfg=load_config(config_path)
    output,artifacts=Path(output),Path(artifacts)
    tables_dir=output/"tables"
    tables_dir.mkdir(parents=True,exist_ok=True)
    artifacts.mkdir(parents=True,exist_ok=True)
    prep,ids,y,overview=split_contract(PREP)
    raw=raw_development(ids,prep,SOURCE)
    previous=load_config(TUNING/"frozen_candidates.json")
    imbalance=load_config(IMBALANCE/"frozen_candidates.json")
    fingerprints={str(p.relative_to(ROOT)):sha256(p) for p in [SOURCE,TUNING/"frozen_candidates.json",
        IMBALANCE/"frozen_candidates.json",IMBALANCE/"validation_predictions.csv.gz",
        BASELINE_CONFIG,*[PREP/n for n in previous["fingerprint"]],
        *[TUNING/f"groups_{yr}.joblib" for yr in (2016,2017)],
        *[TUNING/f"{n}_tuned.joblib" for n in RECIPES],
        *[IMBALANCE/"checkpoints"/f"{n}_{yr}_standard_{imbalance['config']['seed']}.joblib"
          for n in RECIPES for yr in (2016,2017)]]}
    if fingerprints[str(SOURCE.relative_to(ROOT))]!=previous["source_sha256"] or any(
        fingerprints[str((PREP/name).relative_to(ROOT))]!=value for name,value in previous["fingerprint"].items()):
        raise ValueError("Development provenance differs from tuning.")
    signature=hashlib.sha256(json.dumps([cfg,fingerprints],sort_keys=True).encode()).hexdigest()
    oof_parts,windows=[],[]
    date=ids["train"].filing_date
    tuning_cv=pd.read_csv(TUNING_REPORTS/"tables"/"internal_cv_results.csv")
    for year,ti,pi,vi in fold_windows(date,[2016,2017]):
        assert_mature(date.iloc[ti],date.iloc[vi].min())
        assert_mature(date.iloc[vi],"2020-01-01")
        windows.extend(metadata_for_fold(year,(ti,pi,vi),date,y["train"]))
        groups=joblib.load(TUNING/f"groups_{year}.joblib")
        if groups["signature"]!=previous["signature"]:
            raise ValueError("Fold recipe mismatch.")
        part=ids["train"].iloc[vi].assign(fold=year,target_24m=y["train"][vi]).copy()
        for recipe in RECIPES:
            def rebuild():
                fold=design_fold(year,raw["train"].iloc[ti],y["train"][ti],raw["train"].iloc[vi],
                                 y["train"][vi],groups["payload"][recipe],prep)
                estimator,_=fitted_classifier(fold.X_train,fold.y_train,previous["advanced_config"],previous["parameters"][recipe])
                return estimator.predict_proba(fold.X_validation)[:,1].astype(float)
            p=cached(artifacts,f"oof_{recipe}_{year}",signature,rebuild)
            prior=joblib.load(IMBALANCE/"checkpoints"/f"{recipe}_{year}_standard_{imbalance['config']['seed']}.joblib")
            if prior["signature"]!=imbalance["signature"] or len(p)!=len(vi) or not np.isfinite(p).all() or not np.all((0<=p)&(p<=1)):
                raise ValueError("Invalid OOF provenance or scores.")
            np.testing.assert_allclose(p,prior["payload"][1],rtol=0,atol=1e-8)
            old=tuning_cv.query("recipe==@recipe and fold==@year and selected").average_precision.item()
            np.testing.assert_allclose(metrics(part[TARGET].to_numpy(),p)["average_precision"],old)
            part[recipe]=p
        oof_parts.append(part)
    oof=pd.concat(oof_parts,ignore_index=True)
    if oof.accession_number.duplicated().any():
        raise ValueError("Duplicate OOF accession.")
    oof.to_csv(artifacts/"oof_predictions.csv.gz",index=False)
    assert_mature(ids["validation"].filing_date,"2024-01-01")
    meta=ids["validation"]
    labels=y["validation"]
    raw_scores=get_reference(IMBALANCE/"validation_predictions.csv.gz",[FULL,LOGISTIC,DUMMY,*(r+"_tuned" for r in RECIPES)],meta,labels)
    scores={name:raw_scores[name] for name in (FULL,LOGISTIC,DUMMY)}
    all_bins,cal_rows,errors,maps=[],[],[],{}
    def record(name,method,p):
        for period in ("all","2020","2021"):
            mask=np.ones(len(labels),dtype=bool) if period=="all" else meta.filing_date.dt.year.eq(int(period)).to_numpy()
            v,z=p[mask],labels[mask]
            intercept,slope=calibration_coefficients(v,z)
            m=metrics(z,v)
            cal_rows.append({"recipe":name,"method":method,"period":period,**m,
                             "calibration_intercept":intercept,"calibration_slope":slope,
                             "unique_scores":len(np.unique(v)),"tied_observation_fraction":1-len(np.unique(v))/len(v)})
            for kind in ("fixed","quantile"):
                for n in cfg["bins"]:
                    table=bins(v,z,n,kind,meta.cik.to_numpy()[mask])
                    err=(table.mean_probability-table.observed_rate).abs()
                    all_bins.append(table.assign(recipe=name,method=method,period=period,kind=kind,requested_bins=n))
                    errors.append({"recipe":name,"method":method,"period":period,"kind":kind,"requested_bins":n,
                                   "occupied_bins":len(table),"ece":np.average(err,weights=table.n),"mce":err.max()})
    for name in (FULL,LOGISTIC,DUMMY):
        record(name,"original",scores[name])
    for recipe in RECIPES:
        base=joblib.load(TUNING/f"{recipe}_tuned.joblib")["payload"]["pipeline"]
        np.testing.assert_allclose(base.predict_proba(raw["validation"])[:,1],raw_scores[recipe+"_tuned"],atol=1e-8)
        for method in METHODS:
            mapping=fit_mapping(method,oof[recipe].to_numpy(),oof[TARGET].to_numpy())
            maps[recipe,method]=mapping
            p=apply_mapping(method,mapping,raw_scores[recipe+"_tuned"])
            order=np.argsort(raw_scores[recipe+"_tuned"])
            if not np.isfinite(p).all() or not np.all((p>=0)&(p<=1)) or (np.diff(p[order])<0).any():
                raise ValueError("Invalid calibration mapping.")
            scores[f"{recipe}_{method}"]=p
            record(recipe,method,p)
    cal=pd.DataFrame(cal_rows)
    err=pd.DataFrame(errors)
    selected={r:select_method(cal.query("recipe==@r"),cfg) for r in RECIPES}
    atomic_joblib(maps,artifacts/"calibrators.joblib")
    policies_rows,grid,cost,lifts,subgroups,comparison,specs,manifest=[],[],[],[],[],[],[],{}
    for name,p in scores.items():
        curve=enrich(operating_curve(labels,p))
        cost.append(cost_rules(curve,cfg["cost_ratios"]).assign(model=name))
        lifts.append(lift(p,labels,meta,cfg["budgets"]).assign(model=name))
        opt=policies(curve,cfg).assign(model=name,period="all")
        policies_rows.append(opt)
        for yr in (2020,2021):
            v=meta.filing_date.dt.year.eq(yr).to_numpy()
            policies_rows.append(policies(enrich(operating_curve(labels[v],p[v])),cfg).assign(model=name,period=str(yr)))
        grid.extend({"model":name,**at_threshold(curve,k)} for k in np.arange(1,100)/100)
        comparison.append({"model":name,"strategy":"default",**metrics(labels,p)})
        if name not in {f"{r}_{m}" for r,m in selected.items()}:
            continue
        r=next(r for r,m in selected.items() if name==f"{r}_{m}")
        cuts={k:float(opt.set_index("strategy").at[k,"threshold"]) for k in
              ["default","f1",f"recall_{cfg['secondary_recall']:g}"]}
        for policy,cut in cuts.items():
            if policy!="default":
                comparison.append({"model":name,"strategy":policy,**metrics(labels,p,cut)})
                specs.append((f"{name} {policy} minus original default",name,cut,r+"_original",.5))
            subgroup=subgroup_metrics(labels,{name:p},ids,raw,{**load_config(BASELINE_CONFIG),"threshold":cut})
            subgroups.append(subgroup.assign(strategy=policy,threshold=cut))
        path=artifacts/f"{r}_frozen.joblib"
        payload=joblib.load(TUNING/f"{r}_tuned.joblib")["payload"]
        atomic_joblib({"pipeline":payload["pipeline"],"calibrator":maps[r,selected[r]],"method":selected[r],
                       "thresholds":cuts,"groups":payload["groups"],"parameters":payload["parameters"]},path)
        manifest[r]={"role":"primary" if r=="l1_selected" else "compact","method":selected[r],"thresholds":cuts,
                     "artifact":path.name,"sha256":sha256(path),"groups":list(payload["groups"]),"parameters":payload["parameters"]}
    for r in RECIPES:
        for method in ("platt","isotonic"):
            specs.append((f"{r}_{method} minus original at 0.5",f"{r}_{method}",.5,r+"_original",.5))
    (artifacts/"frozen_decisions.json").write_text(json.dumps({"signature":signature,"fingerprints":fingerprints,
        "config":cfg,"calibration_latest_maturity":str((oof.filing_date+pd.DateOffset(months=24)).max().date()),
        "decision_latest_maturity":str((meta.filing_date+pd.DateOffset(months=24)).max().date()),
        "candidates":manifest},indent=2),encoding="utf-8")
    meta.assign(target_24m=labels,**scores).to_csv(artifacts/"validation_predictions.csv.gz",index=False)
    tables={"calibration_comparison":cal,"calibration_bins":pd.concat(all_bins,ignore_index=True),
        "calibration_errors":err,"threshold_analysis":pd.DataFrame(grid),"optimal_thresholds":pd.concat(policies_rows),
        "cost_scenarios":pd.concat(cost),"lift_analysis":pd.concat(lifts),"subgroup_performance":pd.concat(subgroups),
        "model_comparison":pd.DataFrame(comparison),"fold_windows":pd.DataFrame(windows),"temporal_split":overview}
    for n,table in tables.items():
        table.to_csv(tables_dir/f"{n}.csv",index=False)
    ci=cached(artifacts,"paired_uncertainty",signature,lambda:paired(labels,scores,meta.cik,specs,cfg))
    tables["confidence_intervals"]=ci
    ci.to_csv(tables_dir/"confidence_intervals.csv",index=False)
    if sha256(SOURCE)!=fingerprints[str(SOURCE.relative_to(ROOT))]:
        raise ValueError("Source changed during execution.")
    from research.calibration.calibration_report import publish
    publish(output,tables,selected,manifest,scores,labels,cfg)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--reports",type=Path,default=REPORTS)
    parser.add_argument("--artifacts",type=Path,default=ARTIFACTS)
    args=parser.parse_args()
    print(run(args.config,args.reports,args.artifacts))


if __name__=="__main__":
    main()
