"""Build aligned tuning comparisons, grouped uncertainty and the academic report."""

import joblib
import numpy as np
import optuna
import pandas as pd

from research.advanced_models.advanced_models import ARTIFACTS as ADVANCED, REPORTS as ADVANCED_REPORTS, PREP
from research.baseline.baseline_models import ARTIFACTS as BASELINE, REPORTS as BASELINE_REPORTS, CONFIG as BASELINE_CONFIG
from research.baseline.baseline_models import fit_logistic, subgroup_metrics
from research.baseline.baseline_report import markdown
from research.feature_selection.feature_selection import ARTIFACTS as SELECTED, REPORTS as SELECTION_REPORTS, ROOT, prepare
from research.feature_selection.feature_selection_methods import GROUPS, fold_windows
from research.evaluation.model_evaluation import calibration, grouped_bootstrap, metrics
from research.data_preparation.prepare_training_data import load_config
from research.data_preparation.preprocessing import ID, TARGET
from research.hyperparameter_tuning.tuning_methods import RECIPES

FULL = "xgboost_full_standard_no_year"
LOGISTIC = "full_standard"
DUMMY = "dummy_prior"


def get_reference(path, columns, metadata, labels):
    frame = pd.read_csv(path, usecols=[*ID, TARGET, *columns], dtype={k:str for k in ID[:3]}, parse_dates=["filing_date"])
    pd.testing.assert_frame_equal(frame[ID], metadata)
    np.testing.assert_array_equal(frame[TARGET], labels)
    return {name:frame[name].to_numpy() for name in columns}


def internal_references(raw, ids, y, config):
    prep = load_config(PREP/"run_config.json")
    baseline = load_config(BASELINE_CONFIG)
    records = []
    for year, ti, _, vi in fold_windows(ids["train"].filing_date, config["fold_years"]):
        X, yy = raw["train"], y["train"]
        pipeline, design, _ = prepare(X.iloc[ti], "linear", GROUPS, prep["rare_min_count"], include_year=True)
        model, _, _ = fit_logistic(design, yy[ti], "standard", baseline)
        probability = model.predict_proba(pipeline.transform(X.iloc[vi]))[:,1]
        records.extend([
            {"model": LOGISTIC, "fold": year, **metrics(yy[vi], probability)},
            {"model": DUMMY, "fold": year, **metrics(yy[vi], np.full(len(vi), yy[ti].mean()))},
        ])
    return pd.DataFrame(records)


def summarize(output, artifacts, cfg, metadata, y, raw, studies, trials, internal, chosen, results, predictions,
              audit, windows, signature):
    from research.feature_selection.feature_selection import cached
    from research.hyperparameter_tuning.tuning_figures import plot_all

    table_dir = output/"tables"
    names = [FULL, DUMMY]
    predictions.update(get_reference(ADVANCED/"validation_predictions.csv.gz", names, metadata["validation"], y["validation"]))
    predictions.update(get_reference(BASELINE/"validation_predictions.csv.gz", [LOGISTIC], metadata["validation"], y["validation"]))
    before = [f"xgboost_{n}" for n in RECIPES]
    predictions.update(get_reference(SELECTED/"validation_predictions.csv.gz", before, metadata["validation"], y["validation"]))
    selection_old = pd.read_csv(SELECTION_REPORTS/"tables"/"model_comparison.csv").set_index("model")
    selection_cv = pd.read_csv(SELECTION_REPORTS/"tables"/"internal_cv_results.csv")
    references = cached(artifacts, "additional_internal_references", signature,
                        lambda: internal_references(raw, metadata, y, cfg))
    refs = references.groupby("model").average_precision.mean()
    fold_check_rows = []
    for (recipe, fold), frame in internal.loc[internal.reference].groupby(["recipe","fold"]):
        prior = selection_cv.query("configuration == @recipe and fold == @fold").average_precision.item()
        actual = frame.average_precision.iloc[0]
        matched_groups = bool(audit.query("recipe == @recipe and fold == @fold").matches_prior_recipe.item())
        fold_check_rows.append((recipe,fold,prior,actual,actual-prior,matched_groups))
        if matched_groups:
            np.testing.assert_allclose(actual, prior, atol=1e-10, rtol=1e-8)
    fold_check = pd.DataFrame(fold_check_rows, columns=["recipe","fold","prior_ap","trial_0_ap","ap_delta","matched_groups"])
    advanced = pd.read_csv(ADVANCED_REPORTS/"tables"/"model_comparison.csv").set_index("model")
    bench = pd.read_csv(ADVANCED_REPORTS/"tables"/"benchmark_results.csv").set_index("model")
    logistic_val = pd.read_csv(BASELINE_REPORTS/"tables"/"validation_metrics.csv").set_index("model")
    logistic_train = pd.read_csv(BASELINE_REPORTS/"tables"/"train_metrics.csv").set_index("model")
    y_val = y["validation"]
    all_rows = []
    for model in [DUMMY, LOGISTIC, FULL, *before]:
        row = {"model":model, **metrics(y_val, predictions[model])}
        if model in names:
            trained = advanced.loc[model]
            row.update(group_count=40 if model==FULL else 0, encoded_count=247 if model==FULL else 0,
                       train_average_precision=trained.train_average_precision,
                       fit_seconds=bench.at[model,"fit_seconds"], prediction_seconds=bench.at[model,"validation_predict_seconds"],
                       leaves=bench.at[model,"leaves"], artifact_bytes=bench.at[model,"artifact_bytes"],
                       internal_ap=selection_cv.query("configuration=='full'").average_precision.mean() if model==FULL else refs[model])
        elif model==LOGISTIC:
            row.update(group_count=41, encoded_count=int(logistic_val.at[model,"features"]),
                       train_average_precision=logistic_train.at[model,"average_precision"],
                       fit_seconds=np.nan, prediction_seconds=np.nan, leaves=np.nan,
                       artifact_bytes=(BASELINE/f"{model}.joblib").stat().st_size, internal_ap=refs[model])
        else:
            recipe = model.removeprefix("xgboost_")
            prev = selection_old.loc[model]
            row.update({k:prev[k] for k in ["group_count","encoded_count","train_average_precision","fit_seconds","prediction_seconds","leaves"]},
                       artifact_bytes=(SELECTED/f"{model}.joblib").stat().st_size,
                       internal_ap=trials.query("recipe == @recipe and is_reference").average_precision.iloc[0])
        row["ap_gap"] = row["train_average_precision"] - row["average_precision"]
        all_rows.append(row)
    for row in results:
        recipe = row["model"].removesuffix("_tuned")
        all_rows.append({**row,"internal_ap":chosen.query("recipe==@recipe").average_precision.item()})
    comparison = pd.DataFrame(all_rows).sort_values("average_precision", ascending=False).reset_index(drop=True)
    comparison["ap_rank"] = np.arange(1,len(comparison)+1)
    lookup = comparison.set_index("model")
    contrasts = [(name+"_tuned", ref) for name in RECIPES for ref in (f"xgboost_{name}", FULL, LOGISTIC)]
    differences = []
    for a,b in contrasts:
        ra,rb = lookup.loc[a],lookup.loc[b]
        row = {"model":a,"reference":b}
        for k in ("average_precision","roc_auc","brier","f1","ap_gap","internal_ap","fit_seconds"):
            row[f"delta_{k}"] = ra[k]-rb[k]
            row[f"relative_{k}"] = (ra[k]-rb[k])/abs(rb[k]) if pd.notna(rb[k]) and rb[k]!=0 else np.nan
        differences.append(row)
    difference = pd.DataFrame(differences)
    cis = cached(artifacts, "paired_bootstrap", signature, lambda: grouped_bootstrap(
        y_val, {name:predictions[name] for name in predictions if name!=DUMMY}, metadata["validation"].cik,
        cfg["bootstrap_replicates"], cfg["seed"], .5, contrasts))
    segmentation = subgroup_metrics(y_val, {n:predictions[n] for n in [FULL, LOGISTIC, *(r+"_tuned" for r in RECIPES)]},
                                   metadata, raw, load_config(BASELINE_CONFIG))
    calibrations = pd.concat([calibration(y_val,p).assign(model=n) for n,p in predictions.items()], ignore_index=True)
    importance_rows = []
    for name, study in studies.items():
        vals = optuna.importance.get_param_importances(
            study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=cfg["seed"]))
        for key, value in vals.items():
            corr = trials.loc[trials.recipe.eq(name),[key,"average_precision","ap_gap"]].corr(method="spearman")
            importance_rows.append((name,key,value,corr.loc[key,"average_precision"],corr.loc[key,"ap_gap"]))
    importance = pd.DataFrame(importance_rows,columns=["recipe","parameter","fanova_importance","rho_ap","rho_gap"])
    metadata["validation"].assign(target_24m=y_val,**predictions).to_csv(
        artifacts/"validation_predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    tables = {"optuna_trials":trials,"internal_cv_results":internal,"best_hyperparameters":chosen,
              "model_comparison":comparison,"comparison_deltas":difference,"confidence_intervals":cis,
              "subgroup_performance":segmentation,"calibration_results":calibrations,"parameter_importance":importance,
              "internal_reference_metrics":references,"reference_reproduction":fold_check,"fold_windows":windows}
    for name, frame in tables.items():
        frame.to_csv(table_dir/f"{name}.csv",index=False)
    plot_all(output/"figures",tables,predictions,y_val,cfg)
    write_report(output,tables,cfg)
    return output


def write_report(output, t, cfg):
    chosen, trials, compare = t["best_hyperparameters"], t["optuna_trials"], t["model_comparison"]
    lineup = compare.set_index("model")
    winner = compare.iloc[0]
    changes = t["comparison_deltas"]
    own = changes.loc[changes.reference.eq("xgboost_"+changes.model.str.removesuffix("_tuned"))]
    deltas = ["model","reference","delta_internal_ap","delta_average_precision","relative_average_precision",
              "delta_roc_auc","delta_brier","delta_f1","delta_ap_gap"]
    chosen_columns = ["recipe","trial",*cfg["search_space"],"average_precision","ap_std","brier","ap_gap","leaves"]
    comparison_columns = ["model","group_count","encoded_count","internal_ap","train_average_precision",
                          "average_precision","roc_auc","brier","f1","ap_gap"]
    paired = t["confidence_intervals"].loc[lambda x:x.model_or_contrast.str.contains("minus") &
                                           x.metric.isin(["average_precision","roc_auc","brier"])]
    imp = t["parameter_importance"].sort_values("fanova_importance",ascending=False).groupby("recipe").head(4)
    extremes = pd.concat([g.nlargest(1,"ap_gap") for _,g in trials.groupby("recipe")])
    weak = pd.concat([g.nsmallest(1,"train_average_precision") for _,g in trials.groupby("recipe")])
    years = t["subgroup_performance"].query("segment == 'year' and model.str.endswith('_tuned')",engine="python")
    top_validation = compare.loc[compare.model.str.endswith("_tuned")].iloc[0]
    rank_range = trials.groupby("recipe").average_precision.agg(["min","median","max"]).reset_index()
    changes_summary = " ".join(
        f"{r.model} changes main-validation AP by {r.delta_average_precision:+.4f} and the train?validation AP gap by {r.delta_ap_gap:+.4f}."
        for r in own.itertuples())
    subgroup_view = t["subgroup_performance"].loc[
        t["subgroup_performance"].model.eq(top_validation.model) &
        t["subgroup_performance"].segment.isin(["issuer_overlap","history"])]
    own_ap_intervals = paired.loc[paired.metric.eq("average_precision") &
                                paired.model_or_contrast.isin([f"{r.model} minus {r.reference}" for r in own.itertuples()])]
    uncertainty = ("The paired AP interval includes zero for each before-and-after comparison."
                   if ((own_ap_intervals.ci_lower <= 0) & (own_ap_intervals.ci_upper >= 0)).all()
                   else "The paired AP intervals differ by recipe. Inspect the reported endpoints.")
    report = f"""# Hyperparameter tuning for subsequent SEC Form D funding

## 1. Introduction

The target is a subsequent eligible Form D equity financing declaration within 24 calendar months.
This measures observed filing activity and has incomplete coverage of economic fundraising.

## 2. Hyperparameter Optimization Objectives

The objective is mean Average Precision (AP) across two equally weighted forward-validation windows.
AP is computed from probabilistic rankings and uses recall-increment weighting. ROC-AUC complements ranking and Brier measures squared
probability error. The classification threshold remains 0.5. Class weighting is fixed at one.

## 3. Temporal Validation Methodology

{markdown(t['fold_windows'])}

The 24-calendar-month training label deadline is strictly earlier than the next validation window.
The main train consists of 47,935 filings from 2013–2017, and the main validation consists of
22,811 filings from 2020–2021. The two outer purge intervals are unchanged and 2024 remains sealed.
We audited the previous recipe and rebuilt Top-20 and L1 using only each fold's eligible training
filings and labels. Preprocessing fits are fixed across trials within each fold.

{markdown(t['reference_reproduction'])}

## 4. Search Space Definition

{markdown(pd.DataFrame([(k,*v) for k,v in cfg['search_space'].items()],columns=['parameter','scale','min','max']))}

The estimator is the CPU histogram XGBoost binary logistic model. The search directly sets tree count.
All fitting preserves meaningful zeros by converting to dense float32 after preprocessing,
as in the original feature-selection phase. The zero audit checks sparse/dense agreement and
the absence of NaNs in the resulting fitting matrices.

## 5. Bayesian Optimization with Optuna

A sequential seeded TPE sampler proposes each trial from the completed history. Each study begins
with the prior hyperparameters. SQLite preserves completed states and per-fold statistics, including
partial records for an interrupted trial. Restart recovers the remaining budget. Early stopping,
resampling and class-weight optimization are outside this protocol.
[Optuna reproducibility guidance](https://optuna.readthedocs.io/en/stable/faq.html)

## 6. Optimization Results

Completed trials: {len(trials)} across both recipes. The score range includes the reference.

{markdown(rank_range)}

{markdown(chosen[chosen_columns])}

## 7. Hyperparameter Importance

The fANOVA estimates describe variation over the explored trial distribution. Correlation columns
are rank associations with internal AP and the train–validation gap. TPE preferentially explores
some regions and parameters interact, so these are descriptive sensitivity results.

{markdown(imp)}

## 8. Overfitting and Regularization Analysis

The most extreme train–validation gaps and lowest train AP values show how trial complexity varies.

{markdown(pd.concat([extremes.assign(diagnostic="largest gap"),weak.assign(diagnostic="lowest training AP")])
[['recipe','trial','diagnostic','max_depth','min_child_weight','gamma','reg_alpha','reg_lambda','subsample',
  'colsample_bytree','train_average_precision','average_precision','ap_gap','ap_std','leaves']])}

Lower depth and stronger split penalties constrain growth. Feature and row subsampling alter split
opportunities and the ensemble variance. The correlation table quantifies their associations in
these trials. A low gap accompanied by poor training and validation AP is evidence consistent with
underfitting. High train AP and a poor held-out AP can indicate overfitting or a change in cohorts.

## 9. Before and After Tuning Comparison

{markdown(compare[comparison_columns])}

{markdown(own[deltas])}

{changes_summary} A positive AP delta indicates improved ranking and a negative Brier delta indicates lower squared
probability error. The entire table includes paired comparisons to the other references.

## 10. Feature Configuration Comparison

The highest observed AP across the scored models is {winner.average_precision:.4f} for
**{winner.model}**. The strongest tuned result is **{top_validation.model}**, with
{int(top_validation.group_count)} source groups and {int(top_validation.encoded_count)} columns.
Full and the untuned recipes retain their existing main-validation predictions.

## 11. Probability Calibration Assessment

{markdown(compare[['model','positive_rate','mean_probability','brier','log_loss']])}

The calibration bins are ordered by predicted probability and honor tied scores. This is an
assessment of the original probabilities before formal recalibration.

## 12. Temporal Generalization

{markdown(years[['model','group','n','positive_rate','average_precision','roc_auc','brier']])}

For the best tuned candidate, the issuer-level segments show the following variation.

{markdown(subgroup_view[['segment','group','n','positive_rate','average_precision','roc_auc','brier']])}

Adequately represented sectors are included in the full subgroup table. Changes in AP between years
are interpreted alongside the change in prevalence.

## 13. Statistical Uncertainty

{cfg['bootstrap_replicates']} paired percentile bootstrap replicates resample entire CIK groups.
Intervals condition on the fitted candidates and reuse the same validation observations that were
used during development. Common temporal shocks and refitting variability are outside this
calculation. {uncertainty} An interval crossing zero does not establish equivalence.

{markdown(paired[['model_or_contrast','metric','ci_lower','ci_upper']])}

## 14. Computational Efficiency

{markdown(compare[['model','fit_seconds','prediction_seconds','artifact_bytes','leaves']])}

Times concern the classifier on encoded inputs and can vary with CPU load. Saved artifact sizes
include the complete inference pipeline where available and reflect the serializer packaging.
Prior logistic timings were unavailable.

## 15. Selected Models

The predeclared tie window is {cfg['near_tie_ap']:.3f} AP from the best internal trial. Eligible trials
are ordered by fold AP dispersion, Brier score, total leaves, fit time and trial number. Both choices
were frozen before calculating their 2020–2021 predictions. Recipes and preprocessing were then
refit on the full training set.

## 16. Limitations

Two forward folds offer limited evidence about broader temporal stability. Validation 2020–2021
was used earlier in development, and the reserve remains unopened. Importance estimates are sensitive
to the sampled search region, and probability reliability is only assessed on available cohorts.

## 17. Next Steps

Use the two frozen feature recipes as candidates for the class imbalance experiment, with the
untuned Full model as a ranking reference. Compare class-weight variants at matched operating
points and reserve a separate purged window for calibration decisions.

## 18. Conclusion

The tuned compact and larger recipes are evaluated under the same calendar and at the same
classification threshold. The observed main-validation ranking favors **{winner.model}**.
The best tuned result is **{top_validation.model}** at AP {top_validation.average_precision:.4f}.
{changes_summary} {uncertainty} Retain the tuned models for the reduction in complexity and the
small observed changes in AP, with the untuned Full model as the ranking reference.

- [All Optuna trials](tables/optuna_trials.csv)
- [Frozen candidates](tables/best_hyperparameters.csv)
- [Aligned model comparison](tables/model_comparison.csv)
- [Paired intervals](tables/confidence_intervals.csv)
- [Subgroups](tables/subgroup_performance.csv)
"""
    (output/"tuning_report.md").write_text(report,encoding="utf-8")
