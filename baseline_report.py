"""Render the academic baseline report directly from the evaluation tables."""

import pandas as pd


def markdown(frame):
    headers = [str(col) for col in frame]
    rows = []
    for row in frame.itertuples(index=False, name=None):
        cells = ["NA" if pd.isna(x) else f"{x:.4f}" if isinstance(x, float) else str(x) for x in row]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |", *rows])


def write_report(folder, tables, config, main_names):
    train = tables["train_metrics"].set_index("model")
    val = tables["validation_metrics"].set_index("model")
    primary = val.loc[main_names]
    auc, ap, f1 = (primary[key].idxmax() for key in ["roc_auc", "average_precision", "f1"])
    main_metrics = ["roc_auc", "average_precision", "f1", "precision", "recall", "brier"]
    deltas = tables["ablation_results"]
    delta_cols = ["model", "reference", "delta_roc_auc", "delta_average_precision", "delta_f1", "delta_recall", "delta_brier"]
    coefficients = tables["feature_coefficients"].query("model == 'full_standard'")
    strongest = coefficients.sort_values("coefficient")
    required = ["previous_round_count", "log_previous_reported_funding", "days_since_last_round",
                "has_previous_funding", "company_age", "log_investor_count", "log_amount_sold",
                "funding_completion_rate", "director_count"]
    focus = coefficients.loc[coefficients.feature.str.split("__", n=1).str[-1].isin(required)]
    industry = coefficients.loc[coefficients.feature.str.startswith("category__industry_")].sort_values("coefficient")
    coefficient_cols = ["feature", "coefficient", "odds_ratio", "scale"]
    grouped = tables["subgroup_performance"].loc[lambda x: x.model.eq(ap)]
    group_cols = ["segment", "group", "n", "positives", "positive_rate", "roc_auc", "average_precision", "f1"]
    year = grouped.query("segment == 'year'").set_index("group")
    seed_summary = tables["stratified_seed_summary"].query("metric in ['accuracy', 'roc_auc', 'average_precision', 'f1']")
    uncertainty = tables["bootstrap_intervals"]
    ci_ap = uncertainty.loc[uncertainty.model_or_contrast.eq(ap) & uncertainty.metric.eq("average_precision")].iloc[0]
    threshold = tables["threshold_analysis"]
    threshold = threshold.loc[threshold.model.eq(ap) & threshold.threshold.round(4).isin([.25, .5, .75])]
    threshold_cols = ["threshold", "precision", "recall", "specificity", "f1", "balanced_accuracy", "fp", "fn"]
    convergence = tables["convergence"].query("iterations > 0")
    calibration_cols = ["positive_rate", "mean_probability", "brier", "log_loss"]
    overall_f1 = val.f1.idxmax()
    history = deltas.query("model == 'full_standard' and reference == 'no_history_standard'").iloc[0]
    history_ci = uncertainty.query("model_or_contrast == 'full_standard minus no_history_standard' and metric == 'average_precision'").iloc[0]
    year_change = deltas.query("model == 'full_standard_no_year'").iloc[0]
    train_prevalence = train.positive_rate.iloc[0]
    balanced = val.loc["full_balanced"]
    standard = val.loc["full_standard"]
    deciles = tables["calibration_results"].loc[lambda x: x.model.eq(ap)]
    display_deciles = deciles[["n", "mean_probability", "observed_rate"]].reset_index(drop=True)
    display_deciles.index += 1
    report = f"""# Baseline models for subsequent SEC Form D funding

## 1. Introduction

This study estimates whether an eligible issuer will file another qualifying Form D financing within 24 calendar months. The target measures observable reported financings. Economic rounds can span multiple filing numbers, and other private financings can fall outside the observed universe.

## 2. Experimental Methodology

Two sklearn DummyClassifiers, six primary logistic regressions, and six paired calendar sensitivity fits share the same development observations. The primary logistic fits reuse the sparse linear matrices and trained preprocessing pipelines. The sensitivity fits refit preprocessing on train with filing year omitted. Logistic regression uses pure L2 regularization, C=1, sparse-compatible LBFGS, and a maximum of {config['max_iter']} iterations. Across 12 logistic fits, iteration counts ranged from {convergence.iterations.min()} to {convergence.iterations.max()}. Recorded warnings appeared in {convergence.warnings.ne('').sum()} fits. No threshold, features, or hyperparameters were selected for production.

## 3. Temporal Data Splitting

{markdown(tables['temporal_split'])}

The last training label deadline falls before the validation start. The last validation label deadline falls before the test start. Purged observations contribute no supervised rows. Point-in-time eligible filings can contribute to a later issuer's history. The 2024 reserve is represented here by metadata for split verification only.

## 4. Evaluation Metrics

Class decisions use P(y=1) at or above 0.5. ROC-AUC and average precision (AP) use probabilities. AP is computed as the recall-increment-weighted precision and is reported separately from any trapezoidal definition. The tables also provide accuracy, balanced accuracy, precision, recall, specificity, F1, MCC, Brier score, log loss and confusion counts. Precision is reported as zero with a separate undefined flag when no positives are predicted. ROC-AUC is blank for single-class groups.

Intervals use {config['bootstrap_replicates']} percentile bootstrap replicates of entire validation issuers, with seed {config['seed']}. Paired contrasts reuse the same draws. These intervals condition on fitted models, and issuer-level resampling cannot represent shocks shared by filing periods or uncertainty from model refitting.

## 5. Dummy Classifier Results

The positive prevalence was **{train.positive_rate.iloc[0]:.2%}** on train and **{val.positive_rate.iloc[0]:.2%}** on validation. The majority dummy predicts class 0 and its validation accuracy **{val.at['dummy_most_frequent', 'accuracy']:.2%}** equals the validation negative prevalence. Its zero positive probability produces heavy log-loss penalties on positive rows. The stratified dummy draws a hard 0 or 1 probability using the training class prevalence. Its validation variability over {config['dummy_seeds']} fixed seeds is shown below.

{markdown(seed_summary)}

## 6. Logistic Regression Results

{markdown(primary[main_metrics].reset_index())}

Among primary models, **{auc}** has the highest ROC-AUC ({primary.at[auc, 'roc_auc']:.4f}), **{ap}** has the highest AP ({primary.at[ap, 'average_precision']:.4f}), and **{f1}** has the highest F1 at 0.5 ({primary.at[f1, 'f1']:.4f}). The validation AP interval for {ap} is [{ci_ap.ci_lower:.4f}, {ci_ap.ci_upper:.4f}].

### Training performance

{markdown(train.loc[main_names, main_metrics].reset_index())}

## 7. Class Imbalance Analysis

For full logistic regression, balancing changes recall from {standard.recall:.3f} to {balanced.recall:.3f}, precision from {standard.precision:.3f} to {balanced.precision:.3f}, F1 from {standard.f1:.3f} to {balanced.f1:.3f}, and false positives from {int(standard.fp):,} to {int(balanced.fp):,}. The train-only weights are {0.5/(1-train_prevalence):.3f} for class 0 and {0.5/train_prevalence:.3f} for class 1. Full balanced AP moves from {standard.average_precision:.4f} to {balanced.average_precision:.4f}. The threshold comparison measures the combined effect of the fitted model and the common 0.5 decision rule.

{markdown(deltas.query("comparison == 'class_weight'")[delta_cols])}

## 8. Feature Configuration Comparison

The full, reduced, and no-history designs have 248, 242, and 231 columns. The no-year designs each have one fewer column. Reduced removes three source fields and the corresponding missingness indicators. The paired comparisons below use the same row order, fit periods and optimizer settings.

{markdown(deltas.query("comparison == 'feature_ablation' and reference.str.startswith('reduced')", engine="python")[delta_cols])}

## 9. Historical Funding Ablation Study

No-history removes prior financing features, derived variables, and historical missingness indicators. Its comparison with full estimates the incremental predictive value of this block under the same specification. For standard logistic regression, history increases ROC-AUC by {history.delta_roc_auc:.4f}, AP by {history.delta_average_precision:.4f}, and F1 by {history.delta_f1:.4f}. The paired issuer-bootstrap interval for the AP difference is [{history_ci.ci_lower:.4f}, {history_ci.ci_upper:.4f}]. Cohort and filing behavior can help explain the observed association.

{markdown(deltas.query("comparison == 'feature_ablation' and reference.str.startswith('no_history')", engine="python")[delta_cols])}

## 10. Temporal Feature Sensitivity

These differences subtract the matched model with filing year from the fit without it. The train-fitted scaling of calendar year extrapolates to later dates, so its use can affect the level of predicted probability as well as ranking. For full standard, omitting year changes AP by {year_change.delta_average_precision:+.4f} and F1 by {year_change.delta_f1:+.4f} at the fixed cutoff. Across all fits, {overall_f1} has the highest F1 ({val.at[overall_f1, 'f1']:.4f}). This is a sensitivity result on the shared validation set.

{markdown(deltas.query("comparison == 'filing_year'")[delta_cols])}

## 11. Financial Interpretation of Coefficients

Coefficients come from full standard logistic regression unless indicated. A one-unit numeric change means one training standard deviation on the actual working scale. For a log-transformed amount, this is a change in log(1 + amount), not one dollar. For a binary indicator, exp(coefficient) gives the conditional odds multiplier for a one-unit change. For two industry categories A and B, exp(beta_A − beta_B) compares their fitted odds while holding other inputs fixed. Individual category coefficients depend on the encoding and regularized intercept. Correlated histories, deal size and derived ratios can redistribute weights, and L2 shrinks coefficients. The positive cumulative amount coefficient and negative historical mean amount coefficient illustrate how jointly included count, total and mean describe different conditional comparisons. Several of these inputs cannot vary independently in real filings. The size of the commission share coefficient merits caution because the train scale includes large ratios and this variable is closely related to the reported commission. These are predictive conditional associations.

{markdown(focus[coefficient_cols])}

Largest negative and positive coefficients:

{markdown(pd.concat([strongest.head(5), strongest.tail(5).iloc[::-1]])[coefficient_cols])}

Lowest and highest fitted industry coefficients:

{markdown(pd.concat([industry.head(3), industry.tail(3).iloc[::-1]])[coefficient_cols])}

## 12. Classification Threshold Analysis

Threshold diagnostics for {ap} show the workload and missed opportunities implied by changing the cutoff. All thresholds here are exploratory on the same validation set. If an operational cutoff is needed later, estimate it from forward out-of-fold training predictions with the 24-month purge and an explicit cost or capacity constraint.

{markdown(threshold[threshold_cols])}

## 13. Probability Calibration

{markdown(primary[calibration_cols].reset_index())}

Class weighting changes the relative contribution of positive and negative observations to log loss. Consequently, a weighted model can classify more positives at 0.5 while overestimating absolute probability under the observed validation prevalence. For full regression, weighting moves the mean probability from {standard.mean_probability:.2%} to {balanced.mean_probability:.2%} at a validation prevalence of {standard.positive_rate:.2%}. Brier rises from {standard.brier:.4f} to {balanced.brier:.4f} and log loss rises from {standard.log_loss:.4f} to {balanced.log_loss:.4f}. Calibration bins preserve tied scores and can have unequal counts. The following bins for {ap} are ordered by predicted probability.

{markdown(display_deciles.rename_axis('bin').reset_index())}

## 14. Subgroup Performance

The table shows {ap} for groups with issuer overlap, history status, year and industry. Industries require at least {config['sector_min_rows']} rows and {config['sector_min_per_class']} observations in each class. Detailed estimates for every fit are saved separately. An issuer absent from train can still have a point-in-time financing history.

{markdown(grouped[group_cols])}

## 15. Generalization and Limitations

For {ap}, ROC-AUC changes from {train.at[ap, 'roc_auc']:.4f} on train to {val.at[ap, 'roc_auc']:.4f} on validation. AP changes from {train.at[ap, 'average_precision']:.4f} to {val.at[ap, 'average_precision']:.4f}. Between 2020 and 2021, positive prevalence changes from {year.at['2020', 'positive_rate']:.2%} to {year.at['2021', 'positive_rate']:.2%} and ROC-AUC from {year.at['2020', 'roc_auc']:.4f} to {year.at['2021', 'roc_auc']:.4f}. Train–validation differences combine estimation optimism and changes in filing cohorts. Two validation years, class-rate differences and composition shifts limit conclusions about temporal drift. SEC coverage and the available history window also constrain interpretation.

## 16. Recommendations for Advanced Models

Compare Decision Tree, Random Forest and XGBoost against the fixed baselines on the same validation accessions. Refit preprocessing within each purged temporal training fold used for tuning. Carry full and no-history designs to quantify nonlinear incremental history, and compare probability quality with AP, Brier and log loss. Evaluate any probability calibrator on a forward window separate from its fit window. Open the 2024 reserve after specifications and evaluation rules are fixed.

## 17. Conclusion

Primary rankings favor {auc} by ROC-AUC and {ap} by AP. At the fixed cutoff, {f1} leads by F1. These baselines quantify the ranking, operating-point and probability tradeoffs for subsequent SEC-reported fundraising.

- [Validation metrics](tables/validation_metrics.csv)
- [Training metrics](tables/train_metrics.csv)
- [Confidence intervals and paired contrasts](tables/bootstrap_intervals.csv)
- [All sensitivity comparisons](tables/ablation_results.csv)
- [Calibration plot](figures/calibration.png)
- [ROC curves](figures/roc.png)
- [Precision–recall curves](figures/precision_recall.png)
"""
    (folder / "baseline_report.md").write_text(report, encoding="utf-8")
