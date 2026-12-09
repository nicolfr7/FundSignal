"""Aligned reporting for class imbalance, matched decisions and hypothetical costs."""
import numpy as np
import pandas as pd

from research.baseline.baseline_models import CONFIG as BASELINE_CONFIG, subgroup_metrics
from research.baseline.baseline_report import markdown
from research.feature_selection.feature_selection import cached
from research.feature_selection.feature_selection_methods import fold_windows
from research.hyperparameter_tuning.hyperparameter_tuning import REPORTS as TUNING_REPORTS
from research.class_imbalance.imbalance_methods import augmented, match_point, matched_bootstrap, operating_curve
from research.evaluation.model_evaluation import calibration, grouped_bootstrap
from research.data_preparation.prepare_training_data import load_config
from research.hyperparameter_tuning.tuning_methods import RECIPES


def decision_tables(y, probabilities, cfg):
    points, costs, sweeps=[],[],[]
    for model,p in probabilities.items():
        curve=operating_curve(y,p)
        for kind,targets in [("recall",cfg["recall_targets"]),("precision",cfg["precision_targets"])]:
            for target in targets:
                point=match_point(curve,kind,target)
                points.append({"model":model,"match":kind,"target":target,
                               "deviation":point[kind]-target,**point})
        for ratio in cfg["cost_ratios"]:
            cost=(curve.fp+ratio*curve.fn)/len(y)
            best=curve.loc[cost.idxmin()]
            for label,point in [("threshold_0.5",augmented(y,p)),("validation_minimum",best.to_dict())]:
                costs.append({"model":model,"fn_fp_cost_ratio":ratio,"decision":label,
                              "threshold":.5 if label=="threshold_0.5" else point["threshold"],
                              "fp":point["fp"],"fn":point["fn"],
                              "cost_per_filing":(point["fp"]+ratio*point["fn"])/len(y)})
            for cut in np.linspace(0,1,101):
                selected=p>=cut
                fp=int(np.sum(selected & (y==0)))
                fn=int(np.sum(~selected & (y==1)))
                sweeps.append((model,ratio,cut,(fp+ratio*fn)/len(y)))
    return (pd.DataFrame(points),pd.DataFrame(costs),
            pd.DataFrame(sweeps,columns=["model","fn_fp_cost_ratio","threshold","cost_per_filing"]))


def summarize(output,artifacts,cfg,metadata,y,raw,probabilities,results,internal,summary,leaders,windows,
              coverage,audit,overview,signature):
    from research.class_imbalance.imbalance_figures import plot_all

    root=output/"tables"
    yv=y["validation"]
    prior=pd.read_csv(TUNING_REPORTS/"tables"/"model_comparison.csv").set_index("model")
    new={row["model"]:row for row in results}
    comparison=[]
    for name,p in probabilities.items():
        if name in new:
            comparison.append(new[name])
        else:
            recipe=name.removesuffix("_tuned") if name.endswith("_tuned") else ""
            vals=prior.loc[name]
            comparison.append({"model":name,"recipe":recipe,"experiment":"standard","method":"standard",
                               **augmented(yv,p),**{k:vals[k] for k in ["train_average_precision","ap_gap","leaves",
                                                                        "fit_seconds","prediction_seconds"]}})
    comparison=pd.DataFrame(comparison).sort_values("average_precision",ascending=False).reset_index(drop=True)
    comparison.insert(0,"ap_rank",np.arange(1,len(comparison)+1))
    pairs=[(n+"_rebalanced",n+"_tuned") for n in RECIPES]
    pair_names={n for pair in pairs for n in pair}
    values=comparison.set_index("model")
    deltas=pd.DataFrame([{"model":a,"reference":b,**{f"delta_{k}":values.at[a,k]-values.at[b,k]
                      for k in ["average_precision","roc_auc","brier","log_loss","precision","recall","f1","f2","fp","fn","fpr"]}}
                         for a,b in pairs])
    fixed_recall=[]
    for a,b in pairs:
        target=values.at[a,"recall"]
        calibrated=match_point(operating_curve(yv,probabilities[b]),"recall",target)
        fixed_recall.append({"model":a,"reference":b,"target_recall":target,
                             "intervention_precision":values.at[a,"precision"],"intervention_fp":values.at[a,"fp"],
                             "intervention_fn":values.at[a,"fn"],**{f"standard_{k}":v for k,v in calibrated.items()}})
    fixed_recall=pd.DataFrame(fixed_recall)
    aligned=metadata["validation"].assign(target_24m=yv,**probabilities)
    aligned.to_csv(artifacts/"validation_predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    points,costs,curves=decision_tables(yv,probabilities,cfg)
    matched_delta=[]
    for a,b in pairs:
        left=points.loc[points.model.eq(a)].set_index(["match","target"])
        right=points.loc[points.model.eq(b)].set_index(["match","target"])
        for key,row in left.iterrows():
            alt=right.loc[key]
            matched_delta.append({"model":a,"reference":b,"match":key[0],"target":key[1],
                                  **{f"delta_{k}":row[k]-alt[k] for k in ["recall","precision","fpr","fp","fn"]}})
    distribution=[]
    for year,ti,pi,vi in fold_windows(metadata["train"].filing_date,cfg["fold_years"]):
        for partition,indices in zip(["train","purge","validation"],[ti,pi,vi]):
            distribution.append((f"fold_{year}_{partition}",y["train"][indices]))
    for partition in ("train","validation"):
        distribution.append((partition,y[partition]))
        years=metadata[partition].filing_date.dt.year.to_numpy()
        for year in sorted(set(years)):
            distribution.append((f"{partition}_{year}",y[partition][years==year]))
    distribution=pd.DataFrame([(n,len(v),int(v.sum()),int(len(v)-v.sum()),float(v.mean()),
                                 float((len(v)-v.sum())/v.sum())) for n,v in distribution],
                               columns=["scope","rows","positives","negatives","positive_rate","negative_to_positive"])
    samples=internal[["recipe","fold","experiment","method","setting","seed","phase","train_before","train_after",
                      "pos_before","neg_before","pos_after","neg_after","duplicated_rows","removed_rows",
                      "realized_ratio","scale_pos_weight","resample_seconds","fit_seconds"]].copy()
    for row in results:
        samples.loc[len(samples)] = [row.get(k,"full_train" if k=="fold" else cfg["seed"] if k=="seed" else "final") for k in samples.columns]
    samples_all=internal.loc[internal.method.isin(["over","under"])]
    repeat=samples_all.groupby(["recipe","experiment","seed"],as_index=False).agg(
        ap=("average_precision","mean"),brier=("brier","mean"),folds=("fold","nunique"))
    subgroup=subgroup_metrics(yv,{n:probabilities[n] for n in probabilities if n in pair_names},
                              metadata,raw,load_config(BASELINE_CONFIG))
    tables={"model_comparison":comparison,"comparison_deltas":deltas,"internal_cv_results":internal,
            "internal_summary":summary,"method_leaders":leaders,"class_distribution":distribution,
            "sampling_summary":samples,"seed_sensitivity":repeat,"matched_operating_points":points,
            "matched_deltas":pd.DataFrame(matched_delta),"fixed_recall_comparison":fixed_recall,"cost_scenarios":costs,"cost_curves":curves,
            "calibration_results":pd.concat([calibration(yv,p).assign(model=n) for n,p in probabilities.items()]),
            "subgroup_performance":subgroup,"fold_windows":windows,"temporal_split":overview,
            "standard_reproduction":pd.DataFrame(audit,columns=["recipe","fold","ap","prior_ap","explicit_train_zeros"]),
            "undersampling_coverage":pd.DataFrame(coverage,columns=["recipe","fold","experiment","seed","scope",
                 "industry","rows_before","rows_after","issuers_before","issuers_after"])}
    for name,frame in tables.items():
        frame.to_csv(root/f"{name}.csv",index=False)
    ps={name:probabilities[name] for name in probabilities if name in pair_names}
    cis=cached(artifacts,"paired_bootstrap",signature,lambda:grouped_bootstrap(
        yv,ps,metadata["validation"].cik,cfg["bootstrap_replicates"],cfg["seed"],.5,pairs))
    matched=cached(artifacts,"matched_bootstrap",signature,lambda:matched_bootstrap(
        yv,ps,metadata["validation"].cik,pairs,cfg))
    tables["confidence_intervals"]=pd.concat([cis,matched],ignore_index=True)
    tables["confidence_intervals"].to_csv(root/"confidence_intervals.csv",index=False)
    plot_all(output/"figures",tables,probabilities,yv,cfg)
    write_report(output,tables,cfg,pairs)
    return output


def write_report(output,t,cfg,pairs):
    m=t["model_comparison"]
    d=t["comparison_deltas"]
    matched=t["matched_operating_points"]
    actual=matched.loc[matched.model.isin({n for p in pairs for n in p}) & matched.match.eq("recall")]
    ci=t["confidence_intervals"].loc[lambda x:x.model_or_contrast.str.contains("minus") &
        (x.metric.isin(["average_precision","roc_auc","f1","brier"]) | x.metric.str.startswith("precision_at"))]
    cost=t["cost_scenarios"].query("decision == 'validation_minimum'")
    costs=cost.loc[cost.model.isin({n for p in pairs for n in p})].pivot(index="model",columns="fn_fp_cost_ratio",values="cost_per_filing")
    yearly=t["subgroup_performance"].query("segment == 'year'")
    sampling=t["sampling_summary"].query("phase == 'primary' and method in ['over','under']")
    count=sampling.groupby(["method","setting"],as_index=False).agg(train_before=("train_before","mean"),
                    train_after=("train_after","mean"),duplicated=("duplicated_rows","mean"),
                    removed=("removed_rows","mean"),fit_seconds=("fit_seconds","mean"))
    dep=t["undersampling_coverage"].query("scope == 'majority' and fold != 'full_train'").copy()
    sector_loss=(dep.loc[dep.rows_before.ge(50)].assign(retained=lambda x:x.rows_after/x.rows_before)
                 .nsmallest(6,"retained"))
    before_after=" ".join(
        f"{r.model} changes validation AP by {r.delta_average_precision:+.4f}, Brier by {r.delta_brier:+.4f}, and false positives by {int(r.delta_fp):+,}."
        for r in d.itertuples())
    fixed_ops=t["matched_deltas"].query("match=='recall'")
    larger_gain=float(d.delta_average_precision.max())
    at_same=t["fixed_recall_comparison"]
    verdict=("The point estimates do not show an AP gain from the selected interventions."
             if larger_gain<=0 else
             "Any AP increase must be weighed against matched operating points and probability error.")
    chosen_steps = " ".join(
        f"{r.reference} reaches the intervention's recall at cutoff {r.standard_threshold:.4f}, "
        f"with {int(r.standard_fp):,} false positives versus {int(r.intervention_fp):,}."
        for r in at_same.itertuples())
    report=f"""# Class imbalance in subsequent SEC Form D funding

## 1. Introduction

The positive outcome is a subsequent eligible SEC financing declaration within 24 calendar months.
This records observable filings and does not capture all economic fundraising.

## 2. Class Imbalance Assessment

{markdown(t['class_distribution'])}

## 3. Temporal Validation Methodology

The train is 2013–2017 and the main validation is 2020–2021. The 2018–2019 and 2022–2023 outer
purges are preserved. The internal validations use the previously verified 2016 and 2017 windows.
Fold-local feature lists come from the signed tuning artifacts and preprocessing is refit on the
original fold train. The evaluation cohorts retain their original prevalence. The 2024 outcomes
stay sealed. The standard fits reproduce the saved tuned internal AP. Explicit numeric zeros are
preserved in dense float32 matrices.

{markdown(t['standard_reproduction'])}

## 4. Class Weighting

Weights are 1, 1.25, 1.5, 2, 2.5, 3, 4 and the train-only negative-to-positive ratio.
Duplicate realized weights are skipped. Weighting changes split and leaf optimization while
keeping each original training row.

{markdown(t['internal_summary'].query("method in ['standard','weight']")[['recipe','experiment','average_precision','recall','precision','fpr','brier']])}

## 5. Random Oversampling

The random oversampler duplicates original positive rows at target positive-to-negative ratios
0.5, 0.75 and 1. Data transformations are already fitted on the natural training distribution.
Training AP is always measured on the original rows. The duplicate counts and timings are shown
with undersampling below. The most promising ratios for each method are additionally evaluated
with two fixed alternate seeds. Sampling is isolated from class weighting.

## 6. Random Undersampling

Random undersampling removes original negative rows without replacement. Issuers are counted once
per sector after sampling. The sector audit reports both unique issuers and filings, including the
negative cohort separately. The rows below show the lowest retention among negative sectors with
at least 50 original filings. Means in the sampling table are over both recipes and both folds.

{markdown(count)}

{markdown(sector_loss[['recipe','fold','experiment','industry','rows_before','rows_after','issuers_before','issuers_after']])}

- [Seed sensitivity](tables/seed_sensitivity.csv)
- [Full sector and issuer retention audit](tables/undersampling_coverage.csv)

## 7. Synthetic Minority Oversampling Assessment

The one-hot matrix contains binary indicators, integer investor and round counts, and related
financial values. Ordinary interpolation can create fractional indicators or counts.
SMOTENC handles nominal categories before encoding but does not enforce chronological consistency,
structural missingness, integer accounting or matching monetary ratios with their source amounts.
The historical inputs are aggregates of prior issuer filings. Reconstructing a coherent synthetic
issuer trajectory would require a separately validated generative model. No synthetic rows were
generated. Minority counts are sufficient for five neighbors, so data integrity is the constraint.
[SMOTENC documentation](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html)

## 8. Experimental Results

There are {len(t['internal_cv_results'].query("phase == 'primary'"))} primary internal fits,
{len(t['internal_cv_results'].query("phase == 'seed_sensitivity'"))} seed-sensitivity fits and
two new full-train fits. AP is the primary ranking metric. F2 gives recall four times the weight
of precision in their weighted harmonic mean. Confusion and threshold metrics use 0.5.

{markdown(m[['model','experiment','average_precision','roc_auc','precision','recall','f1','f2','brier','fp','fn']])}

## 9. Precision-Recall Trade-off

{before_after} Changes at a fixed threshold combine movement of the score scale and changes in
ranking. A higher recall from weighting or resampling alone does not establish a useful ranking gain.

## 10. Matched Operating Point Analysis

For each recall floor, the cutoff is the highest observed score threshold attaining it. Ties remain
intact. Precision matching minimizes the absolute discrepancy, then favors higher recall and
higher cutoff. There is no interpolation between attainable decisions. Actual achieved levels and
departures from targets are reported. These points are exploratory on the main validation.

{markdown(actual[['model','target','threshold','recall','precision','fpr','fp','fn']])}

{markdown(fixed_ops[['model','target','delta_precision','delta_fpr','delta_fp','delta_fn']])}

{chosen_steps} The full internal operating points cover each primary intervention.

- [Internal matched operating points](tables/internal_matched_points.csv)
- [Standard scores at the intervention's 0.5 recall](tables/fixed_recall_comparison.csv)

## 11. Probability Calibration

{markdown(m[['model','positive_rate','mean_probability','brier','log_loss']])}

Reliability diagrams and approximate quantile bins compare predicted and observed filing rates.
Sampling changes the training prior and weighting changes the loss, so raw candidate scores require
calibration assessment. No calibration mapping was fitted.

## 12. Financial Decision Cost Analysis

A false positive is a flagged issuer without an observed eligible filing. A false negative is
an observed eligible filing that the decision rule missed. Each illustrative loss is
(FP + r × FN) divided by validation filings, where r is the assumed FN-to-FP cost ratio.
Costs are hypothetical and do not represent measured investment losses. Each entry below is
the best observed cost on this validation across attainable thresholds. The threshold optimizer
uses the same validation and the minima are descriptive.

{markdown(costs.reset_index())}

## 13. Temporal Generalization

{markdown(yearly[['model','group','n','positive_rate','average_precision','recall','precision','brier']])}

The complete subgroup table reports issuer overlap, prior observable history and sectors with
sufficient class counts. Year-to-year AP reflects prevalence and ranking changes jointly.

## 14. Statistical Uncertainty

{cfg['bootstrap_replicates']} paired CIK bootstrap draws retain all observations of a sampled issuer.
Matched-recall thresholds are recomputed inside each draw. The intervals condition on the fixed
models and on a validation set already used in development. They omit refitting and time-wide
shocks. Zero-crossing does not establish equivalence.

{markdown(ci[['model_or_contrast','metric','ci_lower','ci_upper']])}

## 15. Computational Efficiency

{markdown(m[['model','fit_seconds','prediction_seconds','leaves']])}

Training times concern the estimator on encoded data. Resampling time is reported separately.
Oversampling adds duplicates and undersampling trades computation for reduced coverage.

## 16. Selected Models

The selected intervention for each recipe maximizes internal mean AP within a predeclared
{cfg['near_tie_ap']:.3f} tolerance. Within the band, lower Brier, lower fold AP variability,
fewer leaves, shorter training time and name order resolve ties. The standard remains a fixed
reference. Candidate recipes were frozen before evaluating the main validation.

{markdown(t['method_leaders'][['recipe','method','experiment','average_precision','brier','recall','precision']])}

## 17. Limitations

Only two internal windows and two main validation years are available. Sector and firm mix vary
with time. Matched thresholds and hypothetical costs were assessed on the reused main validation.
Point differences around score ties and finite-support boundaries can be noisy.

## 18. Recommendations for Calibration and Threshold Optimization

Use the standard tuned L1 and compact Top-20 as the primary probability candidates unless the
paired matched-recall results show a consistent advantage for an intervention. Estimate any
calibration mapping or operational threshold with a purged chronological design. Keep the
2024 reserve untouched until the full decision rule is fixed.

## 19. Conclusion

{verdict} {before_after} Matched operating points determine whether a different threshold on the
standard scorer can reproduce the practical precision–recall trade-off.

- [Internal experiments](tables/internal_cv_results.csv)
- [Model comparison](tables/model_comparison.csv)
- [Matched operating points](tables/matched_operating_points.csv)
- [Cost scenarios](tables/cost_scenarios.csv)
- [Grouped confidence intervals](tables/confidence_intervals.csv)
"""
    (output/"imbalance_report.md").write_text(report,encoding="utf-8")
