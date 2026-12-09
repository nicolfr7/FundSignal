"""Explain the read-only frozen models on development validation filings."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost
from scipy.special import expit,logit
from scipy.stats import spearmanr

from research.advanced_models.advanced_models import PREP,SOURCE,sha256
from research.baseline.baseline_models import raw_development,split_contract
from research.calibration.calibration_threshold import ARTIFACTS as FROZEN
from research.explainability.explainability_methods import aggregate,clustered_intervals,draw,encoded_mapping,importance,select_cases,verify_hashes
from research.feature_selection.feature_selection import ROOT,REPORTS as FS,cached
from research.data_preparation.preprocessing import ID,TARGET
from research.data_preparation.prepare_training_data import load_config
from research.hyperparameter_tuning.tuning_report import get_reference

CONFIG=ROOT/"configs"/"explainability_config.json"
REPORTS=ROOT/"reports"/"explainability"
ARTIFACTS=ROOT/"artifacts"/"explainability"
FROZEN_CONFIG=ROOT/"configs"/"frozen_decisions.json"
PAIRS=[("previous_round_count","days_since_last_round"),("previous_reported_funding","company_age"),
       ("amount_sold","investor_count"),("amount_sold","funding_completion_rate"),("industry","previous_round_count"),
       ("company_age","previous_round_count"),("average_investment","investor_count")]
FOCUS="previous_round_count previous_reported_funding previous_average_round_amount days_since_last_round days_since_first_observed_round company_age amount_sold offering_amount funding_completion_rate investor_count average_investment industry entity_type minimum_investment".split()


def read_frozen():
    if sha256(FROZEN_CONFIG)!=sha256(FROZEN/"frozen_decisions.json"):
        raise ValueError("Frozen manifests differ.")
    manifest=load_config(FROZEN_CONFIG)
    verify_hashes(ROOT,manifest["fingerprints"])
    for entry in manifest["candidates"].values():
        verify_hashes(FROZEN,{entry["artifact"]:entry["sha256"]})
    return manifest


def run(config_path=CONFIG,output=REPORTS,artifacts=ARTIFACTS):
    cfg=load_config(config_path)
    manifest=read_frozen()
    versions={"shap":shap.__version__,"xgboost":xgboost.__version__}
    signature=hashlib.sha256(json.dumps([cfg,manifest,versions],sort_keys=True).encode()).hexdigest()
    output,artifacts=Path(output),Path(artifacts)
    tables_dir=output/"tables"
    tables_dir.mkdir(parents=True,exist_ok=True)
    artifacts.mkdir(parents=True,exist_ok=True)
    prep,meta,y,overview=split_contract(PREP)
    raw=raw_development(meta,prep,SOURCE)
    validation=meta["validation"]
    labels=y["validation"]
    X=raw["validation"]
    overlap=validation.cik.isin(meta["train"].cik).to_numpy()
    history=X.previous_round_count.to_numpy()
    yrs=validation.filing_date.dt.year.to_numpy()
    prior=get_reference(FROZEN/"validation_predictions.csv.gz",[f"{r}_original" for r in manifest["candidates"]],validation,labels)
    previous=get_reference(ROOT/"artifacts"/"imbalance"/"validation_predictions.csv.gz",
                           [f"{r}_tuned" for r in manifest["candidates"]],validation,labels)
    parts,views,predictions={}, {}, {}
    def add(name,d):
        parts.setdefault(name,[]).append(d)

    for recipe,entry in manifest["candidates"].items():
        frozen=joblib.load(FROZEN/entry["artifact"])
        pipeline=frozen["pipeline"]
        model=pipeline.named_steps["classifier"]
        params=model.get_params()
        tuning=load_config(ROOT/"artifacts"/"tuning"/"frozen_candidates.json")
        fixed={**tuning["advanced_config"]["xgboost"],**entry["parameters"]}
        if (frozen["method"]!=entry["method"] or entry["method"]!="original" or frozen["calibrator"] is not None or
            frozen["thresholds"]!=entry["thresholds"] or list(frozen["groups"])!=entry["groups"] or
            tuple(pipeline.named_steps["source_mask"].groups)!=tuple(entry["groups"]) or
            pipeline.named_steps["source_mask"].include_year or
            params["scale_pos_weight"]!=1 or any(params.get(k)!=v for k,v in fixed.items())):
            raise ValueError("Frozen model settings differ.")
        matrix=pipeline[:-1].transform(X)
        width=246 if recipe=="l1_selected" else 205
        if matrix.shape!=(len(X),width) or matrix.dtype!=np.float32 or not np.isfinite(matrix).all():
            raise ValueError("Unexpected frozen encoded design.")
        mapping=encoded_mapping(pipeline,entry["groups"])
        if len(mapping)!=width or mapping.encoded_column.duplicated().any():
            raise ValueError("Nonunique feature mapping.")
        p=model.predict_proba(matrix)[:,1].astype(float)
        np.testing.assert_allclose(p,prior[f"{recipe}_original"],rtol=0,atol=1e-8)
        np.testing.assert_allclose(p,previous[f"{recipe}_tuned"],rtol=0,atol=1e-8)
        raw_margin=model.predict(matrix,output_margin=True).astype(float)
        tol=cfg["additivity_tolerance"]
        explainer=shap.TreeExplainer(model,model_output="raw",feature_perturbation="tree_path_dependent")
        def compute():
            start=perf_counter()
            values=explainer.shap_values(matrix)
            return np.asarray(values),float(explainer.expected_value),perf_counter()-start
        values,base,seconds=cached(artifacts,f"{recipe}_shap",signature,compute)
        if values.shape!=matrix.shape or not np.isfinite(values).all():
            raise ValueError("Invalid SHAP matrix.")
        reconstructed=base+values.sum(axis=1,dtype=float)
        np.testing.assert_allclose(raw_margin,reconstructed,atol=tol,rtol=0)
        np.testing.assert_allclose(p,expit(reconstructed),atol=tol,rtol=0)
        np.testing.assert_allclose(p,expit(raw_margin),atol=2e-7,rtol=0)
        add("additivity_audit",pd.DataFrame([{"recipe":recipe,"rows":len(X),"encoded":width,"values":values.size,
            "source_groups":len(entry["groups"]),"expected_margin":base,"max_margin_error":max(abs(raw_margin-reconstructed)),
            "max_probability_error":max(abs(p-expit(reconstructed))),"max_sigmoid_error":max(abs(p-expit(raw_margin))),
            "seconds":seconds,"shap_version":versions["shap"],"xgboost_version":versions["xgboost"],
            "method":"tree_path_dependent","output":"raw"}]))
        grouped,gn,G=aggregate(values,mapping.group)
        blocks,bn,_=aggregate(values,mapping.block)
        assert len(mapping)==len(G)
        add("feature_mapping",mapping.assign(recipe=recipe))
        native=model.get_booster()
        imp=importance(values,mapping.encoded_column)
        for key in ("gain","total_gain","weight","cover"):
            score=native.get_score(importance_type=key)
            imp[key]=imp.feature.map(dict(zip(mapping.encoded_column,[score.get(f"f{i}",0) for i in range(width)])))
        add("global_shap_importance",imp.assign(recipe=recipe))
        agg=importance(grouped,gn)
        agg["is_source_group"]=agg.feature.isin(entry["groups"])
        agg["sum_column_mean_abs"]=agg.feature.map(imp.set_index("feature").mean_abs.reindex(mapping.encoded_column).groupby(mapping.group.to_numpy()).sum())
        add("grouped_shap_importance",agg.assign(recipe=recipe))
        types=np.where(mapping.encoded_column.str.startswith("category__"),"One-hot modality",
              np.where(mapping.encoded_field.str.endswith("_unknown"),"Missingness indicator",
              np.where(mapping.encoded_column.str.startswith("indicator__"),"Binary or structural indicator","Numeric or derived")))
        type_values,type_names,_=aggregate(values,types)
        add("encoding_type_importance",importance(type_values,type_names).assign(recipe=recipe))
        block=importance(blocks,bn)
        add("financial_block_importance",block.assign(recipe=recipe,normalized_share=block.mean_abs/block.mean_abs.sum()))
        add("bootstrap_importance",clustered_intervals(grouped,gn,validation.cik,cfg["bootstrap_replicates"],cfg["seed"]).assign(recipe=recipe))
        temp=[]
        for year in (2020,2021):
            yy=yrs==year
            temp.append(importance(grouped[yy],gn).assign(recipe=recipe,year=year,n=int(yy.sum())))
        add("temporal_importance",pd.concat(temp))
        left,right=[q.set_index("feature").reindex(gn) for q in temp]
        for k in (10,20):
            a=set(left.nsmallest(k,"rank").index)
            b=set(right.nsmallest(k,"rank").index)
            add("ranking_stability",pd.DataFrame([{"recipe":recipe,"scope":"2020 versus 2021","top_k":k,
                "spearman":spearmanr(left.mean_abs,right.mean_abs).statistic,"jaccard":len(a&b)/len(a|b)}]))
        add("temporal_differences",pd.DataFrame({"recipe":recipe,"feature":gn,"rank_2020":left["rank"].values,
            "rank_2021":right["rank"].values,"signed_change":(right.mean_signed-left.mean_signed).values,
            "absolute_change":(right.mean_abs-left.mean_abs).values}))
        cut=entry["thresholds"]["f1"]
        pred=p>=cut
        status=np.where(pred,np.where(labels==1,"TP","FP"),np.where(labels==1,"FN","TN"))
        subsets={"Seen issuer":overlap,"Unseen issuer":~overlap,"Observed history":history>0,
                 "No observed history":history==0,"Low score":p<=np.quantile(p,.2),"High score":p>=np.quantile(p,.8)}
        for sector,n in X.industry.value_counts().items():
            if n>=cfg["minimum_subgroup"]:
                subsets[f"Sector: {sector}"]=X.industry.eq(sector).fillna(False).to_numpy()
        for name,mask in subsets.items():
            add("subgroup_importance",importance(grouped[mask],gn).assign(recipe=recipe,subgroup=name,n=int(mask.sum()),
                                                                          prevalence=labels[mask].mean()))
        for kind in ("TP","TN","FP","FN"):
            a=status==kind
            add("error_analysis",pd.DataFrame([{"recipe":recipe,"outcome":kind,"n":int(a.sum()),
                "no_history_fraction":np.mean(history[a]==0),"mean_probability":np.mean(p[a]),
                "near_threshold_fraction":np.mean(abs(p[a]-cut)<=.025),
                **{f"median_{f}":X.loc[a,f].median() for f in ["company_age","amount_sold","offering_amount","investor_count","previous_round_count"]}}]))
            add("error_group_contributions",importance(grouped[a],gn).assign(recipe=recipe,outcome=kind,n=int(a.sum())))
            sectors=X.loc[a,"industry"].value_counts().rename_axis("industry").reset_index(name="n")
            totals=X.industry.value_counts()
            sectors=sectors.loc[sectors.industry.map(totals).ge(cfg["minimum_subgroup"])]
            add("error_sector_profiles",sectors.assign(recipe=recipe,outcome=kind,cohort_fraction=sectors.n/a.sum(),
                                                        within_sector_fraction=sectors.n/sectors.industry.map(totals)))
        for f in FOCUS:
            if f not in gn:
                continue
            s=X[f]
            bins=s.astype("string").fillna("[missing]")
            if pd.api.types.is_numeric_dtype(s) and s.nunique()>12:
                observed=s.notna()&s.ne(0)
                bins.loc[observed]=pd.qcut(s[observed],8,duplicates="drop").astype("string")
            d=pd.DataFrame({"bin":bins,"raw":s,"shap":grouped[:,gn.index(f)]})
            agg_d=d.groupby("bin",as_index=False).shap.agg(n="size",mean_signed="mean",min_shap="min",max_shap="max")
            if pd.api.types.is_numeric_dtype(s):
                agg_d=agg_d.merge(d.groupby("bin",as_index=False).raw.agg(raw_min="min",raw_max="max"),on="bin")
            # Public tables omit small cells and round numeric support boundaries.
            agg_d=agg_d.loc[agg_d.n.ge(30)].copy()
            if "raw_min" in agg_d:
                for key in ("raw_min","raw_max"):
                    agg_d[key]=agg_d[key].map(lambda v: float(f"{v:.3g}"))
                agg_d["bin"]=agg_d.apply(lambda r: r["bin"] if pd.isna(r.raw_min) else
                                            f"{r.raw_min:.3g} to {r.raw_max:.3g}",axis=1)
            add("feature_dependence_summary",agg_d.assign(recipe=recipe,feature=f))
        cases=[]
        for i,(category,row) in enumerate(select_cases(labels,p,cut,history,cfg["seed"]),1):
            case=f"{recipe}-case-{i:02d}"
            v=grouped[row]
            positive=np.flatnonzero(v>0)
            negative=np.flatnonzero(v<0)
            order=np.r_[positive[np.argsort(-v[positive])[:4]],negative[np.argsort(v[negative])[:4]]]
            order=order[np.argsort(-abs(v[order]))]
            top_positive=gn[positive[np.argmax(v[positive])]] if positive.size else "none"
            top_negative=gn[negative[np.argmin(v[negative])]] if negative.size else "none"
            record={"case":case,"category":category,"actual":int(labels[row]),"predicted":int(pred[row]),
                    "probability":p[row],"threshold":cut,"expected_margin":base,"margin":raw_margin[row],
                    "threshold_margin":logit(cut),"identified_accession":validation.accession_number.iloc[row],
                    **{f:X[f].iloc[row] for f in FOCUS}}
            text=(f"{top_positive.replace('_',' ')} is the strongest upward group and "
                  f"{top_negative.replace('_',' ')} is the strongest downward group relative to the reference. "
                  "Their contributions explain the fitted score. The observed filing outcome can differ from the decision.")
            cases.append({**record,"interpretation":text,"other_group_sum":float(v.sum(dtype=float)-v[order].sum(dtype=float)),
                          "contributions":{gn[j]:float(v[j]) for j in order}})
        joblib.dump(cases,artifacts/f"{recipe}_private_cases.joblib",compress=3)
        idx=draw(len(X),cfg["interaction_rows"],cfg["seed"]+11)
        def interaction_fit():
            return np.asarray(explainer.shap_interaction_values(matrix[idx]))
        tensor=cached(artifacts,f"{recipe}_interactions",signature,interaction_fit)
        np.testing.assert_allclose(tensor.sum(axis=2),values[idx],atol=tol,rtol=0)
        inter=np.einsum("ab,nbc,cd->nad",G.T,tensor,G,optimize=True)
        for i,a in enumerate(gn):
            for j in range(i+1,len(gn)):
                b=gn[j]
                q=2*inter[:,i,j]
                add("interaction_importance",pd.DataFrame([{"recipe":recipe,"left":a,"right":b,"n":len(idx),
                     "mean_abs":np.mean(abs(q)),"mean_signed":np.mean(q),
                     "prespecified":(a,b) in PAIRS or (b,a) in PAIRS}]))
        del tensor,inter
        int_idx=draw(len(X),cfg["interventional_rows"],cfg["seed"]+23)
        bg_idx=draw(len(raw["train"]),cfg["background_rows"],cfg["seed"]+31)
        def interventional_fit():
            expl=shap.TreeExplainer(model,pipeline[:-1].transform(raw["train"].iloc[bg_idx]),
                                    model_output="raw",feature_perturbation="interventional")
            v=np.asarray(expl.shap_values(matrix[int_idx]))
            return v,float(expl.expected_value)
        v,b=cached(artifacts,f"{recipe}_interventional",signature,interventional_fit)
        np.testing.assert_allclose(v.sum(axis=1,dtype=float)+b,raw_margin[int_idx],atol=tol,rtol=0)
        g_alt,_,_=aggregate(v,mapping.group)
        add("assumption_sensitivity",pd.DataFrame({"recipe":recipe,"feature":gn,"n":len(int_idx),
            "path_mean_abs":abs(grouped[int_idx]).mean(axis=0),"interventional_mean_abs":abs(g_alt).mean(axis=0),
            "path_expected_margin":base,"interventional_expected_margin":b,"background_n":len(bg_idx)}))
        np.savez_compressed(artifacts/f"{recipe}_aligned_arrays.npz",encoded=matrix,grouped=grouped,blocks=blocks,
                            interaction_indices=idx,interventional_indices=int_idx,background_indices=bg_idx)
        views[recipe]={"mapping":mapping,"grouped":grouped,"groups":gn,"matrix":matrix,"values":values,"base":base,
                       "cases":cases,"status":status}
        predictions[recipe]=p
        validation.assign(target_24m=labels,probability=p,prediction=pred,raw_margin=raw_margin).to_csv(
            artifacts/f"{recipe}_private_predictions.csv.gz",index=False)

    tables={k:pd.concat(v,ignore_index=True) for k,v in parts.items()}
    a,b=predictions["l1_selected"],predictions["top_20"]
    aa=a>=manifest["candidates"]["l1_selected"]["thresholds"]["f1"]
    bb=b>=manifest["candidates"]["top_20"]["thresholds"]["f1"]
    g=tables["grouped_shap_importance"]
    left=g.query("recipe=='l1_selected' and is_source_group").set_index("feature")
    right=g.query("recipe=='top_20' and is_source_group").set_index("feature")
    common=left.index.intersection(right.index)
    tables["model_comparison"]=pd.DataFrame([{"rows":len(X),"pearson_probability":np.corrcoef(a,b)[0,1],
        "spearman_probability":spearmanr(a,b).statistic,"mean_absolute_probability_difference":abs(a-b).mean(),
        "decision_agreement":(aa==bb).mean(),"l1_only":int((aa&~bb).sum()),"top20_only":int((bb&~aa).sum()),
        "common_source_groups":len(common),"common_rank_spearman":spearmanr(left.loc[common,"mean_abs"],right.loc[common,"mean_abs"]).statistic}])
    families=pd.read_csv(FS/"tables"/"feature_rankings.csv").query("fold=='full_train'")[["group","rank_top_k","consensus_rank"]]
    perms=pd.read_csv(FS/"tables"/"permutation_summary.csv").groupby("block",as_index=False).ap_loss.mean()
    native=tables["global_shap_importance"].merge(tables["feature_mapping"][["recipe","encoded_column","group"]],
                                                    left_on=["recipe","feature"],right_on=["recipe","encoded_column"])
    native=native.groupby(["recipe","group"],as_index=False)[["total_gain","weight"]].sum()
    native["group_gain"]=native.total_gain.div(native.weight.where(native.weight.gt(0))).fillna(0)
    tables["cross_method_ranks"]=g.merge(native,left_on=["recipe","feature"],right_on=["recipe","group"]).merge(
        families,on="group",how="left").merge(perms,left_on="group",right_on="block",how="left")
    disagreement=[]
    for label,mask in [("Both positive",aa&bb),("Both negative",~aa&~bb),("L1 only",aa&~bb),("Top-20 only",~aa&bb)]:
        disagreement.append({"decision_group":label,"n":int(mask.sum()),"positive_rate":labels[mask].mean(),
                             "no_history_fraction":np.mean(history[mask]==0),"l1_mean_probability":a[mask].mean(),
                             "top20_mean_probability":b[mask].mean()})
    tables["decision_disagreement"]=pd.DataFrame(disagreement)
    tables["temporal_split"]=overview
    for name,frame in tables.items():
        frame.to_csv(tables_dir/f"{name}.csv",index=False)
    if read_frozen()!=manifest:
        raise ValueError("Frozen inputs changed during explainability.")
    (artifacts/"run_metadata.json").write_text(json.dumps({"signature":signature,"versions":versions,"config":cfg,
        "manifest_sha256":sha256(FROZEN_CONFIG),"model_sha256":{k:v["sha256"] for k,v in manifest["candidates"].items()},
        "validation_only":True},indent=2),encoding="utf-8")
    from research.explainability.explainability_report import publish
    publish(output,artifacts,tables,views,X,predictions,manifest,cfg)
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

