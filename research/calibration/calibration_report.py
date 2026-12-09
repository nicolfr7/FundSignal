"""English report generated from the frozen development analysis."""
import pandas as pd
from research.baseline.baseline_report import markdown
from research.calibration.calibration_figures import plot_all


def publish(out,t,selected,manifest,scores,y,cfg):
    plot_all(out/"figures",t,selected,scores,y)
    cal=t["calibration_comparison"]
    e=t["calibration_errors"]
    main=cal.query("period=='all'").merge(e.query("period=='all' and kind=='fixed' and requested_bins==10"),
                                       on=["recipe","method","period"])
    m=t["model_comparison"]
    names=[f"{r}_{method}" for r,method in selected.items()]
    opt=t["optimal_thresholds"].query("period=='all' and model in @names")
    c=t["cost_scenarios"].query("model in @names")
    lifts=t["lift_analysis"].query("model in @names")
    ci=t["confidence_intervals"]
    contrast=ci.loc[ci.contrast.str.contains(" f1 ") & ci.metric.isin(["f1","precision","recall","cost_ratio_1"])]
    yr=cal.query("period!='all' and recipe in @selected")
    sg=t["subgroup_performance"].query("strategy=='f1' and segment in ['issuer_overlap','history','year']")
    cols=["recipe","method","brier","log_loss","ece","mce","calibration_intercept","calibration_slope",
          "mean_probability","positive_rate","average_precision","roc_auc","unique_scores"]
    lines=" ".join(f"{r} retains {m0} with F1 cutoff {manifest[r]['thresholds']['f1']:.10f}."
                   for r,m0 in selected.items())
    report=f"""# Probability calibration and decision thresholds for SEC Form D

## 1. Introduction

The outcome is an eligible subsequent financing filing within 24 calendar months. The model
estimates the probability of an observable Form D filing event. Filings can share issuers.

## 2. Probability Calibration Objectives

Probability quality is assessed primarily by Brier score and supplemented by log loss and reliability.
AP and ROC-AUC evaluate ranking. Threshold metrics evaluate decisions at a specified cutoff.

## 3. Temporal Calibration Protocol

{markdown(t['fold_windows'])}

The 2016–2017 OOF scores were reconstructed with frozen hyperparameters, fold-local feature recipes
and preprocessing fits, then verified against the standard imbalance checkpoints. There are 19,912
distinct OOF accessions per recipe. Both OOF cohorts' outcomes are mature before January 2020.
The 2020–2021 full-train predictions are used for strategy development, with outcomes mature before
January 2024. The 2024 reserve remains unopened.

## 4. Uncalibrated Probability Assessment

{markdown(main.query("method=='original'")[cols])}

Calibration intercept and slope come from a joint unpenalized logistic regression of outcome on clipped
log-odds. Ideal values are zero and one. They are undefined for a constant score.

## 5. Platt Scaling

A univariate unpenalized logistic model maps clipped logit probabilities to the observed OOF labels.
The clipping bound is 1e-12. Its positive slope preserves ranking on the realized scores.

## 6. Isotonic Regression

The nondecreasing fit clips extrapolations to the nearest learned boundary. Plateaus cause ties
and can alter AP and ROC-AUC. Unique scores and the duplicate-score fraction are reported.
Greater flexibility can amplify differences between smaller-fold and complete-train score distributions.

## 7. Calibration Method Comparison

{markdown(main[cols])}

A mapping must improve Brier by at least {cfg['min_brier_gain']}, avoid increasing log loss, lose
at most {cfg['max_ap_loss']} AP, and worsen annual Brier by at most {cfg['max_year_brier_loss']}.
Within 0.0002 of the best eligible Brier, preference is original, Platt, then isotonic. These
are practical selection margins on reused development data.

## 8. Calibration Error Analysis

ECE is the count-weighted absolute gap between the mean predicted and observed rate in each
nonempty bin. MCE is the largest such gap. We use 5, 10 and 20 equal-width and quantile bins.
Quantile boundaries collapse when scores tie. Both errors depend on binning and small bins can
inflate MCE. Nominal 95% CIK-cluster normal intervals describe observed rates in bins with at least
30 issuers and both observed classes. Bins and all error sensitivities are saved separately.

## 9. Classification Threshold Analysis

The sweeps use 0.01–0.99 in increments of 0.01. Exact optima enumerate unique score cutoffs
and the no-alert boundary. Predictions are positive at score >= threshold. Precision with no
alerts is reported as zero with an undefined flag. Score ties are never split for threshold rules.

## 10. Optimal Decision Thresholds

{markdown(opt[['model','strategy','feasible','threshold','precision','recall','f1','f2','balanced_accuracy','mcc','fp','fn']])}

Metric maxima prefer higher cutoffs on ties. Recall floors maximize precision then recall and
cutoff. Precision floors maximize recall then precision and cutoff. Main-period F1 is the frozen
primary rule. The 0.5 cutoff and the 70% recall-floor rule are frozen secondary comparisons.

## 11. Financial Cost-sensitive Decision Analysis

{markdown(c[['model','ratio','policy','threshold','fp','fn','total_cost','cost_per_filing']])}

Costs use FP cost one and FN cost equal to the specified ratio. The analytic threshold
1/(1+ratio) assumes calibrated probabilities, constant additive error costs, and independent
decisions without a capacity constraint. Empirical minima use this validation itself.
These are hypothetical loss units and do not estimate actual financial losses.

## 12. Precision@K and Lift Analysis

{markdown(lifts)}

Budgets round upward to whole filings. Accession breaks score ties without using labels.
Precision@K equals detected filings divided by selected filings. Lift divides precision
by the cohort prevalence. The number of distinct issuers is reported separately.

## 13. Temporal Generalization

{markdown(yr[['recipe','method','period','n','positive_rate','mean_probability','brier','average_precision']])}

Annual reoptimizations are descriptive and available in the threshold table. No 2020-to-2021
prospective recalibration is claimed because 2020 outcomes were not mature by January 2021.

## 14. Subgroup Performance

{markdown(sg[['model','segment','group','n','positive_rate','mean_probability','brier','average_precision','precision','recall','f1']])}

The methodology also reports sufficiently supported sectors. A common frozen threshold is applied
within each rule, without sector-specific decisions.

## 15. Statistical Uncertainty

{cfg['bootstrap_replicates']} paired bootstrap samples resample CIKs with all their filings.
Thresholds and score transformations remain fixed. Intervals condition on prior development
selection and omit time-wide shocks and selection variability.

{markdown(contrast)}

## 16. Selected Calibration and Decision Rules

{lines}

{markdown(m[['model','strategy','average_precision','roc_auc','brier','precision','recall','f1','tp','tn','fp','fn']])}

The model, feature pipeline, mapping and all cutoffs are serialized together. The manifest
records preprocessing provenance, fingerprints and the maturity deadlines.

## 17. Limitations

Hyperparameters were selected using the same two folds, so their OOF scores are not wholly
independent of development choices. The fold estimators are trained on less data than the
full estimator. Main validation is reused and its decision results are optimistic after selection.
Final 2024 evaluation is necessary to quantify performance on the reserved period.

## 18. Recommendations for Model Explainability

Explain the primary estimator's raw margin and distinguish it from the frozen probability
mapping and threshold. Use filing-level examples and describe repeated issuer observations.
Keep the final test outcomes sealed until the evaluation protocol is opened.

## 19. Conclusion

{lines}
Ranking metrics remain attached to probabilities. Threshold changes alter operational precision
and coverage at a fixed ranking. Final evaluation should apply these exact serialized rules.

- [Probability scores and calibration](tables/calibration_comparison.csv)
- [Thresholds and confusion matrices](tables/optimal_thresholds.csv)
- [Cost scenarios](tables/cost_scenarios.csv)
- [CI for all contrasts](tables/confidence_intervals.csv)
- [Lift and gains](tables/lift_analysis.csv)
"""
    (out/"calibration_report.md").write_text(report,encoding="utf-8")
