"""Compute aggregate diagnostics from the locked predictions and write the final report."""
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr, wasserstein_distance
from sklearn.metrics import cohen_kappa_score
import joblib
import shap

from research.calibration.calibration_methods import bins, calibration_coefficients
from research.explainability.explainability_methods import aggregate, encoded_mapping, importance
from research.evaluation.final_evaluation_methods import COMPACT, DUMMY, FULL, LOGISTIC, NAMES, PRIMARY, clustered_ci, drift, group_masks, score
from research.evaluation.model_evaluation import metrics
from research.calibration.threshold_methods import lift

LABELS = {PRIMARY:"XGBoost L1", COMPACT:"XGBoost Top-20", FULL:"XGBoost Full",
          LOGISTIC:"Logistic Full", DUMMY:"Dummy Prior"}


def count_sample(meta,y,seen,hist):
    n = len(y)
    pos = int(y.sum())
    return {"filings":n,"issuers":meta.cik.nunique(),"positives":pos,"negatives":n-pos,
            "prevalence":pos/n,"negative_positive_ratio":(n-pos)/pos if pos else np.nan,
            "seen_in_train":np.mean(seen),"observed_history":np.mean(hist)}


def cost_rows(y,p,thresholds,ratios):
    rows = []
    for ratio in ratios:
        for name,prob in p.items():
            for policy,cut in {**thresholds[name],"theoretical":1/(1+ratio)}.items():
                row = metrics(y,prob,cut,ranking=False)
                rows.append((ratio,name,policy,cut,row["fp"],row["fn"]))
        rows.extend([(ratio,"all_negative","trivial",np.nan,0,int(y.sum())),
                     (ratio,"all_positive","trivial",np.nan,int((1-y).sum()),0)])
    out = pd.DataFrame(rows,columns=["fn_fp_ratio","model","rule","threshold","fp","fn"])
    return out.assign(total_cost=out.fp+out.fn_fp_ratio*out.fn,cost_per_filing=(out.fp+out.fn_fp_ratio*out.fn)/len(y))


def shap_stability(private,lock,manifest,X,p):
    from research.evaluation.final_evaluation import ROOT, model_paths, read_json
    paths = model_paths(manifest)
    prior = ROOT / "reports/explainability/tables"
    tol = read_json(ROOT/"configs/explainability_config.json")["additivity_tolerance"]
    rows,summary,audit = [],[],[]
    for name in (PRIMARY,COMPACT):
        pipe = joblib.load(paths[name])["pipeline"]
        model = pipe[-1]
        matrix = pipe[:-1].transform(X)
        mapping = encoded_mapping(pipe,manifest["candidates"][name]["groups"])
        explainer = shap.TreeExplainer(model,model_output="raw",feature_perturbation="tree_path_dependent")
        values = np.asarray(explainer.shap_values(matrix))
        expected = float(explainer.expected_value)
        margin = model.predict(matrix,output_margin=True).astype(float)
        reconstructed = expected + values.sum(axis=1,dtype=float)
        np.testing.assert_allclose(margin,reconstructed,atol=tol,rtol=0)
        np.testing.assert_allclose(p[name],expit(reconstructed),atol=tol,rtol=0)
        np.testing.assert_allclose(p[name],expit(margin),atol=2e-7,rtol=0)
        repeat = np.asarray(explainer.shap_values(matrix[:32]))
        np.testing.assert_allclose(values[:32],repeat,atol=1e-7,rtol=0)
        np.savez_compressed(private/f"{name}_shap.npz",values=values,expected=expected)
        audit.append((name,len(X),matrix.shape[1],max(abs(margin-reconstructed)),
                      max(abs(p[name]-expit(reconstructed))),shap.__version__))
        for grouping,field,path in (("source_group","group","grouped_shap_importance.csv"),
                                     ("financial_block","block","financial_block_importance.csv")):
            values_group,labels,_ = aggregate(values,mapping[field])
            a = pd.read_csv(prior/path).query("recipe == @name")
            b = importance(values_group,labels)
            pd.testing.assert_index_equal(pd.Index(sorted(a.feature)),pd.Index(sorted(b.feature)))
            comp = a[["feature","mean_abs","rank"]].merge(b[["feature","mean_abs","rank"]],on="feature",
                suffixes=("_validation","_test"),validate="one_to_one")
            for period in ("validation","test"):
                col = comp[f"mean_abs_{period}"]
                comp[f"share_{period}"] = col/col.sum()
            comp["rank_change"] = comp.rank_test-comp.rank_validation
            rho = spearmanr(comp.rank_test,comp.rank_validation).statistic
            summary.append((name,grouping,rho,len(comp)))
            rows.append(comp.assign(model=name,granularity=grouping))
    return (pd.concat(rows,ignore_index=True),
            pd.DataFrame(summary,columns=["model","granularity","spearman","groups"]),
            pd.DataFrame(audit,columns=["model","filings","encoded","max_margin_error","max_probability_error","shap_version"]))


def errors(frames,y,p,thresholds,cfg):
    vals = []
    for period,X in frames.items():
        for name in (PRIMARY,COMPACT):
            prob = p[period][name]
            cut = thresholds[name]["f1"]
            label = np.select([(prob>=cut)&(y[period]==1),(prob<cut)&(y[period]==0),prob>=cut],["TP","TN","FP"],default="FN")
            slices = {("all","All filings"):np.ones(len(X),dtype=bool)}
            for field in ("industry","entity_type"):
                for level,n in X[field].value_counts().items():
                    if n>=cfg["min_group"]:
                        slices[field,level] = X[field].eq(level).fillna(False).to_numpy()
            for (field,level),sl in slices.items():
                for kind in ("TP","TN","FP","FN"):
                    hit = sl & (label==kind)
                    group = X.loc[hit]
                    prob_sel = prob[hit]
                    data = {field:f"median_{field}" for field in ("company_age","amount_sold","offering_amount","investor_count","previous_round_count")}
                    row = {"period":period,"model":name,"dimension":field,"group":level,"outcome":kind,
                           "n":int(hit.sum()),"share_of_group":hit.sum()/sl.sum(),"no_history_fraction":group.previous_round_count.eq(0).mean(),
                           "mean_probability":prob_sel.mean() if len(prob_sel) else np.nan,
                           "near_threshold_fraction":np.mean(abs(prob_sel-cut)<=.02) if len(prob_sel) else np.nan,
                           "high_confidence_error_fraction":np.mean(prob_sel>=.8 if kind=="FP" else prob_sel<=.1)
                           if len(prob_sel) and kind in ("FP","FN") else np.nan}
                    vals.append({**row,**{v:group[k].median() for k,v in data.items()}})
    return pd.DataFrame(vals)


def analyze(output,private,lock,manifest,meta,y,raw,p):
    from research.evaluation.final_evaluation_figures import figures
    cfg,cuts = lock["config"],lock["thresholds"]
    directory = output/"tables"
    directory.mkdir(parents=True,exist_ok=True)
    tables = {}
    def save(name,frame):
        tables[name] = frame
        frame.to_csv(directory/f"{name}.csv",index=False)

    save("temporal_split",pd.DataFrame(lock["split"]))
    save("history_integrity_audit",pd.DataFrame(lock["history_audit"]))
    model_audit = pd.DataFrame(lock["model_audit"])
    save("model_complexity",model_audit)
    summaries,distributions,operating,calibration,reliability,subgroups,capacity,curves,deltas,quantiles = ([] for _ in range(10))
    for period,m in meta.items():
        X,z = raw[period],y[period]
        seen = m.cik.isin(meta["train"].cik).to_numpy()
        hist = X.previous_round_count.gt(0).to_numpy()
        summaries.append({"period":period,**count_sample(m,z,seen,hist)})
        groups = [("month",m.filing_date.dt.to_period("M")),("quarter",m.filing_date.dt.to_period("Q")),
                  ("industry",X.industry),("entity_type",X.entity_type)]
        for field,levels in groups:
            for label,idx in levels.astype("string").fillna("[missing]").groupby(levels.astype("string").fillna("[missing]")).groups.items():
                ids = np.asarray(idx)
                distributions.append({"period":period,"dimension":field,"group":label,**count_sample(m.iloc[ids],z[ids],seen[ids],hist[ids])})
        for name,prob in p[period].items():
            ref = p["train"][name]
            quantiles.append({"period":period,"model":name,"mean":prob.mean(),"wasserstein_train":wasserstein_distance(ref,prob),
                              **dict(zip(("q01","q10","q25","q50","q75","q90","q99"),np.quantile(prob,[.01,.1,.25,.5,.75,.9,.99])))})
        if period == "train":
            continue
        masks = group_masks(m,X,seen,z,cfg) if period=="test" else {}
        brier_dummy = score(z,p[period][DUMMY],.5)["brier"]
        for name,prob in p[period].items():
            for rule,cut in cuts[name].items():
                metrics_row = score(z,prob,cut)
                operating.append({"period":period,"model":name,"rule":rule,"threshold":cut,**metrics_row,
                                  "brier_skill":1-metrics_row["brier"]/brier_dummy,"ap_over_prevalence":metrics_row["average_precision"]/z.mean()})
            intc,slope = calibration_coefficients(prob,z)
            for scheme in ("fixed","quantile"):
                for n in cfg["calibration_bins"]:
                    rr = bins(prob,z,n,scheme,m.cik)
                    gap = (rr.mean_probability-rr.observed_rate).abs()
                    reliability.append(rr.assign(period=period,model=name,scheme=scheme,requested_bins=n))
                    calibration.append({"period":period,"model":name,"scheme":scheme,"requested_bins":n,"occupied_bins":len(rr),
                                        "ece":float(np.average(gap,weights=rr.n)),"mce":gap.max(),"intercept":intc,"slope":slope,
                                        "brier":metrics_row["brier"],"brier_skill":1-metrics_row["brier"]/brier_dummy,
                                        "log_loss":metrics_row["log_loss"],"prevalence":z.mean(),"mean_probability":prob.mean()})
            capacity.append(lift(prob,z,m,cfg["budgets"]).assign(model=name,period=period))
            curves.append(lift(prob,z,m,np.linspace(.01,1,100)).assign(model=name,period=period))
            for (field,label),mask in masks.items():
                ys = z[mask]
                sample = count_sample(m.loc[mask],ys,seen[mask],hist[mask])
                valid = len(ys)>=cfg["min_group"] and min(ys.sum(),len(ys)-ys.sum())>=cfg["min_class"]
                rule = "f1" if "f1" in cuts[name] else "default"
                cut = cuts[name][rule]
                result = score(ys,prob[mask],cut) if valid else {}
                if result and not result["precision_defined"]:
                    result["precision"] = np.nan
                subgroups.append({"dimension":field,"group":label,"model":name,"rule":rule,"threshold":cut,
                                  "sufficient":valid,**sample,**{key:result.get(key,np.nan) for key in
                                  ("average_precision","roc_auc","brier","precision","recall","f1")}})
    save("test_dataset_summary",pd.DataFrame(summaries))
    save("dataset_distribution",pd.DataFrame(distributions))
    save("probability_drift",pd.DataFrame(quantiles))
    performance = pd.DataFrame(operating)
    save("model_comparison",performance.query("period == 'test'"))
    save("calibration_results",pd.DataFrame(calibration))
    save("reliability_bins",pd.concat(reliability,ignore_index=True))
    groups = pd.DataFrame(subgroups)
    save("quarterly_performance",groups.query("dimension == 'quarter'"))
    save("subgroup_performance",groups.query("dimension != 'quarter'"))
    lifts = pd.concat(capacity,ignore_index=True)
    save("lift_analysis",lifts)
    save("capacity_curves",pd.concat(curves,ignore_index=True))
    fields = ("average_precision","ap_over_prevalence","roc_auc","brier","log_loss","precision","recall","f1")
    for (name,rule),frame in performance.groupby(["model","rule"]):
        a,b = (frame.set_index("period").loc[period] for period in ("validation","test"))
        for field in fields:
            deltas.append((name,rule,field,a[field],b[field],b[field]-a[field],(b[field]-a[field])/a[field] if a[field] else np.nan))
    for (name,budget),frame in lifts.groupby(["model","budget"]):
        a,b = frame.set_index("period").lift.loc[["validation","test"]]
        deltas.append((name,"ranking",f"lift_{budget:g}",a,b,b-a,(b-a)/a if a else np.nan))
    save("validation_test_comparison",pd.DataFrame(deltas,columns=["model","rule","metric","validation","test","difference","relative_difference"]))
    save("data_drift",drift(raw["train"],{k:raw[k] for k in ("validation","test")},cfg))
    save("cost_scenarios",pd.concat([cost_rows(y[k],p[k],cuts,cfg["cost_ratios"]).assign(period=k) for k in ("validation","test")],ignore_index=True))
    save("error_analysis",errors({k:raw[k] for k in ("validation","test")},y,p,cuts,cfg))
    for key,frame in zip(("confidence_intervals","pairwise_comparisons"),clustered_ci(y["test"],p["test"],meta["test"].cik,cuts,cfg)):
        save(key,frame)
    a,b = p["test"][PRIMARY],p["test"][COMPACT]
    agreements=[]
    for rule in cuts[PRIMARY]:
        l,r = a>=cuts[PRIMARY][rule],b>=cuts[COMPACT][rule]
        agreements.append({"rule":rule,"pearson":np.corrcoef(a,b)[0,1],"spearman":spearmanr(a,b).statistic,
                           "agreement":np.mean(l==r),"kappa":cohen_kappa_score(l,r),
                           "both_positive":(l&r).sum(),"both_negative":((~l)&(~r)).sum(),
                           "l1_only":(l&(~r)).sum(),"top20_only":((~l)&r).sum()})
    save("model_agreement",pd.DataFrame(agreements))
    if cfg["shap"]:
        for key,frame in zip(("shap_stability","shap_rank_correlations","shap_audit"),shap_stability(private,lock,manifest,raw["test"],p["test"])):
            save(key,frame)
    figures(output/"figures",tables,y["test"],p,raw)
    report(output,lock,tables)

def report(output,lock,t):
    def fmt(x):
        return "—" if pd.isna(x) else f"{x:.4f}" if isinstance(x,(float,np.floating)) else str(x)
    def table(frame,cols):
        head = "| "+" | ".join(c.replace("_"," ").title() for c in cols)+" |"
        sep = "| "+" | ".join("---" for _ in cols)+" |"
        return "\n".join([head,sep]+["| "+" | ".join(fmt(x).replace("|","/") for x in row)+" |"
                                      for row in frame[cols].itertuples(index=False,name=None)])
    def model_names(frame):
        return frame.assign(model=frame.model.map(LABELS).fillna(frame.model))
    ds=t["test_dataset_summary"].set_index("period")
    perf=t["model_comparison"].set_index(["model","rule"])
    main,compact,logistic=(perf.loc[k,r] for k,r in [(PRIMARY,"f1"),(COMPACT,"f1"),(LOGISTIC,"default")])
    ap_ci=t["pairwise_comparisons"].query("comparison == 'common_0.5' and metric == 'average_precision'")
    def contrast(ref):
        return ap_ci.query("model == @PRIMARY and reference == @ref").iloc[0]
    def delta_line(ref):
        r=contrast(ref)
        return f"{r.difference:+.4f} (95% interval {r.ci_lower:+.4f} to {r.ci_upper:+.4f})"
    def gap_text(ref):
        r=contrast(ref)
        if r.ci_lower>0:
            return "The paired interval supports higher AP for L1."
        if r.ci_upper<0:
            return "The paired interval supports higher AP for the comparator."
        return "The paired interval includes zero and leaves the direction uncertain."
    shift=t["validation_test_comparison"].query("model == @PRIMARY and rule == 'f1'").set_index("metric")
    cal=t["calibration_results"].query("period == 'test' and scheme == 'fixed' and requested_bins == 10")
    cc=cal.query("model == @PRIMARY").iloc[0]
    qq=t["quarterly_performance"].query("model == @PRIMARY")
    sub=t["subgroup_performance"].query("model == @PRIMARY and dimension in ['issuer','history']")
    cap=t["lift_analysis"].query("model == @PRIMARY and period == 'test'")
    cost=t["cost_scenarios"].query("period == 'test' and ((model == @PRIMARY and rule in ['f1','theoretical']) or rule == 'trivial')")
    err=t["error_analysis"].query("model == @PRIMARY and dimension == 'all'")
    fn=err.query("period == 'test' and outcome == 'FN'").iloc[0]
    val_fn=err.query("period == 'validation' and outcome == 'FN'").iloc[0]
    drift_top=t["data_drift"].query("period == 'test'").nlargest(5,"psi")
    agree=t["model_agreement"].query("rule == 'f1'").iloc[0]
    shap_ranks=t.get("shap_rank_correlations",pd.DataFrame())
    if len(shap_ranks):
        blocks=t["shap_stability"].query("granularity == 'financial_block' and feature in ['Historical funding','Company and sector']")
        shap_text=table(model_names(shap_ranks),["model","granularity","spearman"])+ "\n\n"+table(model_names(blocks),["model","feature","rank_validation","rank_test","share_validation","share_test"])
    else:
        shap_text="SHAP was disabled in the locked configuration."
    sections = [
        ("Introduction","This retrospective temporal holdout evaluates screening of SEC Form D equity filings with a 24-calendar-month follow-up."),
        ("Research Question","Can filing-time financial, structural and observed funding-history characteristics predict a qualifying subsequent equity filing within 24 months?"),
        ("Final Evaluation Objectives","Average precision (AP), defined as the recall-weighted step average used by scikit-learn, was the primary endpoint. Secondary endpoints cover discrimination, probability quality, decision rules, uncertainty and review capacity."),
        ("Frozen Model Integrity",f"The two manifests and all pinned SHA-256 digests matched. Saved fitted pipelines reproduced the five validation probability series. L1 and Top-20 retained original scores, standard class weighting, exact manifest thresholds, 246 and 205 encoded columns and 179 and 160 trees. The source and five models were reverified after evaluation. Historical baseline validation predictions and the advanced run signature corroborated provenance. The logistic bundle digest was recorded at the evaluation lock. The score archive SHA-256 is `{lock['scores_sha256']}`."),
        ("Temporal Evaluation Protocol",f"The cohort sizes were 47,935 train, 21,325 purge, 22,811 validation, 22,225 purge and 7,006 test. Calendar follow-up in {lock['coverage']['verified_quarters']} consecutive local SEC quarters extends through {lock['coverage']['coverage_end']}, covering the latest test maturity date, {lock['coverage']['latest_deadline']}. Feature-only historical replay matched the stored histories, including replays truncated at each test quarter. Development labels matured by {lock['decision_latest_maturity']}. The recorded freeze dates to {lock['decision_commit_timestamp']}, after the test filings. Predictions and methods were locked before joining the individual outcomes in this final evaluation. Earlier EDA used aggregate dataset summaries. This is a retrospective holdout of a later filing cohort."),
        ("Test Dataset Characteristics",table(ds.reset_index(),["period","filings","issuers","positives","negatives","prevalence","negative_positive_ratio","seen_in_train","observed_history"])+"\n\nThe [distribution tables](tables/dataset_distribution.csv) cover months, quarters, sectors and entity types. Filings, issuers and economic rounds are distinct units."),
        ("Baseline Comparison",table(model_names(t["model_comparison"].query("rule == 'default'")),
            ["model","average_precision","roc_auc","brier","log_loss","precision","recall","f1"])),
        ("Final Discrimination Performance",f"L1 achieved AP {main.average_precision:.4f} and ROC AUC {main.roc_auc:.4f}. L1 minus dummy AP was {delta_line(DUMMY)}. L1 minus logistic AP was {delta_line(LOGISTIC)}. {gap_text(LOGISTIC)} L1 minus full XGBoost AP was {delta_line(FULL)}. {gap_text(FULL)}"),
        ("Probability Calibration Performance",f"L1 mean probability was {main.mean_probability:.2%} versus {main.positive_rate:.2%} observed, with 10-bin fixed ECE {cc.ece:.4f}, MCE {cc.mce:.4f}, calibration intercept {cc.intercept:.3f} and slope {cc.slope:.3f}. Brier skill relative to training-prior dummy was {main.brier_skill:.3f}. Use the reliability curve and bin sensitivity when interpreting score levels. The constant dummy has unidentified intercept and slope in the two-parameter diagnostic."),
        ("Classification Performance",table(model_names(t["model_comparison"]),["model","rule","threshold","precision","recall","f1","tp","tn","fp","fn"])+"\n\nPrecision is reported as zero by software for a model issuing zero positive predictions, with its undefined status retained in the table."),
        ("Validation versus Test Comparison",table(shift.reset_index(),["metric","validation","test","difference","relative_difference"])+"\n\nAP depends on prevalence. Compare the rate-adjusted AP ratio with ROC AUC and probability metrics before attributing changes to model ranking or generalization. Period changes alone cannot identify overfitting."),
        ("Statistical Uncertainty","Intervals are percentile intervals from 1,000 paired CIK-cluster draws with common random weights across models. Model settings and thresholds were fixed. Model-specific F1 thresholds compare complete decision rules, including their thresholds. Repeated issuers motivate cluster resampling. Shared calendar shocks, only three test quarters and unadjusted multiple comparisons limit inference. An interval crossing zero leaves equivalence unresolved.\n\n"+table(t["pairwise_comparisons"].query("comparison == 'common_0.5' and metric == 'average_precision'"),["model","reference","difference","ci_lower","ci_upper"])),
        ("Data Drift Assessment","Reference numeric bins use train quantiles and missingness is an explicit bin. Unseen categories are pooled and tracked. PSI uses a small probability floor, JS uses base 2, and Wasserstein uses the recorded feature units. Changes in covariates and outcome prevalence are descriptive. Establishing a shift in the predictive relationship would require stronger evidence.\n\n"+table(drift_top,["feature","psi","js_divergence","wasserstein","train_missing","period_missing","unseen_rate"])),
        ("Quarterly Generalization",table(qq,["group","filings","issuers","positives","prevalence","average_precision","roc_auc","brier","precision","recall","f1"])),
        ("Subgroup Performance",table(sub,["dimension","group","filings","issuers","positives","prevalence","average_precision","roc_auc","brier","precision","recall","f1"])+"\n\nAdditional sectors and entity types are in [subgroup performance](tables/subgroup_performance.csv). Metrics are suppressed when there are fewer than 150 filings or 15 observations of either class."),
        ("Financial Decision Analysis","Costs are in hypothetical units with false positives costing 1. The theoretical rules assume sufficiently calibrated probabilities and constant costs. Costs do not measure observed profits or losses. The table shows prespecified scenarios.\n\n"+table(cost,["fn_fp_ratio","model","rule","fp","fn","cost_per_filing"])),
        ("Precision@K and Lift Analysis",table(cap,["budget","filings","unique_issuers","detected","false_alerts","precision_at_k","recall_at_k","lift"])+"\n\nRanking is by score, then accession for ties. Capacity is rounded upward, as in validation. The retrospective queue may include multiple filings for an issuer. A live queue would need prospective evaluation with time-local capacity."),
        ("Error Analysis",f"At the L1 F1 rule, {fn.no_history_fraction:.1%} of false negatives lacked observed history in 2024 versus {val_fn.no_history_fraction:.1%} in validation. False positives indicate that no subsequent qualifying filing was observed. The complete error profiles include amounts, age, sector, entity type and both models. Near-threshold means within 0.02. High-confidence errors are FP with score at least 0.8 or FN with score at most 0.1.\n\n"+table(err,["period","outcome","n","no_history_fraction","median_amount_sold","median_offering_amount","near_threshold_fraction","high_confidence_error_fraction"])),
        ("SHAP Stability","TreeExplainer used tree-path-dependent raw log-odds on the saved dense float32 design. Encoded contributions sum to the margin and sigmoid reconstruction was checked against locked probabilities. Grouped contributions are summed within each group before computing mean absolute importance. Attribution describes the fitted models.\n\n"+shap_text),
        ("Primary versus Compact Model",f"Top-20 achieved AP {compact.average_precision:.4f}, compared with {main.average_precision:.4f} for L1. L1 minus Top-20 was {delta_line(COMPACT)}. {gap_text(COMPACT)} Probability Pearson correlation was {agree.pearson:.4f} and agreement at the two F1 rules was {agree.agreement:.2%}. Timings are single-batch wall-clock measurements on this machine.\n\n"+table(model_names(t["model_complexity"].query("model in [@PRIMARY,@COMPACT]")),["model","source_groups","encoded","trees","leaves","bytes","transform_seconds","inference_seconds"])),
        ("Financial Interpretation",f"The top 1% contained {int(cap.iloc[0].detected)} positive filings among {int(cap.iloc[0].filings)} reviews, at {cap.iloc[0].lift:.2f} times the cohort prevalence. The F1 rule reached {main.recall:.1%} recall with {main.precision:.1%} precision. Review capacity, missed-case tolerance and probability reliability determine suitability."),
        ("Research Question Answer",f"The holdout supplies evidence of predictive ranking when its primary contrast clears zero. The observed L1-to-dummy AP difference was {delta_line(DUMMY)}. The observed L1-to-logistic difference was {delta_line(LOGISTIC)}. Funding history and structural contributions can be evaluated directly in the SHAP and subgroup tables. The weakest L1 recall among the eligible issuer and history groups was {sub.loc[sub.recall.idxmin(),'group']} ({sub.recall.min():.1%})."),
        ("Limitations","This is a specific SEC regulatory population. A reported filing is a proxy for a financing, one economic event may span filings, and earlier financing history may be incomplete. Issuers can recur across periods. The 24-month horizon, the long training gap and three 2024 quarters constrain generalization. Costs are hypothetical. SHAP is descriptive and associations do not establish causality. Development outcomes matured before 2024 while the documented selection occurred retrospectively."),
        ("Future Research","Evaluate a prospective time-local review queue, quantify realized review costs, validate on additional mature cohorts, and test generalization to issuers with little observed history."),
        ("Conclusion",f"L1 delivered AP {main.average_precision:.4f}, ROC AUC {main.roc_auc:.4f} and a top-decile lift of {cap.iloc[2].lift:.2f}. The holdout quantifies its usefulness for regulatory-filing triage and leaves deployment and probability-based financial decisions to prospective assessment. Main report and presentation figures are the precision–recall curve, paired AP intervals, reliability diagram, capacity trade-off and SHAP stability."),
    ]
    content = "# Final Test Evaluation\n\nPredicting Subsequent Equity Funding Using Machine Learning and SEC Form D Data\n"
    content += "".join(f"\n## {i}. {title}\n\n{body}\n" for i,(title,body) in enumerate(sections,1))
    (output/"final_evaluation_report.md").write_text(content,encoding="utf-8")
