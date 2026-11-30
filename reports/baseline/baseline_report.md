# Baseline models for subsequent SEC Form D funding

## 1. Introduction

This study estimates whether an eligible issuer will file another qualifying Form D financing within 24 calendar months. The target measures observable reported financings. Economic rounds can span multiple filing numbers, and other private financings can fall outside the observed universe.

## 2. Experimental Methodology

Two sklearn DummyClassifiers, six primary logistic regressions, and six paired calendar sensitivity fits share the same development observations. The primary logistic fits reuse the sparse linear matrices and trained preprocessing pipelines. The sensitivity fits refit preprocessing on train with filing year omitted. Logistic regression uses pure L2 regularization, C=1, sparse-compatible LBFGS, and a maximum of 2000 iterations. Across 12 logistic fits, iteration counts ranged from 295 to 449. Recorded warnings appeared in 0 fits. No threshold, features, or hyperparameters were selected for production.

## 3. Temporal Data Splitting

| split | rows | first_date | last_date | last_deadline |
| --- | --- | --- | --- | --- |
| train | 47935 | 2013-01-02 | 2017-12-29 | 2019-12-29 |
| purge_before_validation | 21325 | 2018-01-02 | 2019-12-31 | 2021-12-31 |
| validation | 22811 | 2020-01-02 | 2021-12-30 | 2023-12-30 |
| purge_before_test | 22225 | 2022-01-03 | 2023-12-29 | 2025-12-29 |
| test | 7006 | 2024-01-02 | 2024-09-27 | 2026-09-27 |

The last training label deadline falls before the validation start. The last validation label deadline falls before the test start. Purged observations contribute no supervised rows. Point-in-time eligible filings can contribute to a later issuer's history. The 2024 reserve is represented here by metadata for split verification only.

## 4. Evaluation Metrics

Class decisions use P(y=1) at or above 0.5. ROC-AUC and average precision (AP) use probabilities. AP is computed as the recall-increment-weighted precision and is reported separately from any trapezoidal definition. The tables also provide accuracy, balanced accuracy, precision, recall, specificity, F1, MCC, Brier score, log loss and confusion counts. Precision is reported as zero with a separate undefined flag when no positives are predicted. ROC-AUC is blank for single-class groups.

Intervals use 300 percentile bootstrap replicates of entire validation issuers, with seed 2026. Paired contrasts reuse the same draws. These intervals condition on fitted models, and issuer-level resampling cannot represent shocks shared by filing periods or uncertainty from model refitting.

## 5. Dummy Classifier Results

The positive prevalence was **26.23%** on train and **23.64%** on validation. The majority dummy predicts class 0 and its validation accuracy **76.36%** equals the validation negative prevalence. Its zero positive probability produces heavy log-loss penalties on positive rows. The stratified dummy draws a hard 0 or 1 probability using the training class prevalence. Its validation variability over 30 fixed seeds is shown below.

| metric | mean | std | min | max |
| --- | --- | --- | --- | --- |
| accuracy | 0.6256 | 0.0029 | 0.6205 | 0.6320 |
| f1 | 0.2500 | 0.0056 | 0.2379 | 0.2589 |
| roc_auc | 0.5008 | 0.0037 | 0.4930 | 0.5061 |
| average_precision | 0.2367 | 0.0013 | 0.2340 | 0.2387 |

## 6. Logistic Regression Results

| model | roc_auc | average_precision | f1 | precision | recall | brier |
| --- | --- | --- | --- | --- | --- | --- |
| dummy_most_frequent | 0.5000 | 0.2364 | 0.0000 | 0.0000 | 0.0000 | 0.2364 |
| dummy_stratified | 0.5001 | 0.2364 | 0.2496 | 0.2365 | 0.2642 | 0.3756 |
| full_standard | 0.7775 | 0.5060 | 0.3116 | 0.6104 | 0.2092 | 0.1484 |
| full_balanced | 0.7769 | 0.5045 | 0.5169 | 0.4159 | 0.6829 | 0.1787 |
| reduced_standard | 0.7763 | 0.5032 | 0.3119 | 0.5862 | 0.2125 | 0.1491 |
| reduced_balanced | 0.7755 | 0.5014 | 0.5072 | 0.4137 | 0.6555 | 0.1786 |
| no_history_standard | 0.7389 | 0.4233 | 0.1616 | 0.5606 | 0.0944 | 0.1573 |
| no_history_balanced | 0.7377 | 0.4201 | 0.4848 | 0.3732 | 0.6913 | 0.1897 |

Among primary models, **full_standard** has the highest ROC-AUC (0.7775), **full_standard** has the highest AP (0.5060), and **full_balanced** has the highest F1 at 0.5 (0.5169). The validation AP interval for full_standard is [0.4818, 0.5260].

### Training performance

| model | roc_auc | average_precision | f1 | precision | recall | brier |
| --- | --- | --- | --- | --- | --- | --- |
| dummy_most_frequent | 0.5000 | 0.2623 | 0.0000 | 0.0000 | 0.0000 | 0.2623 |
| dummy_stratified | 0.5000 | 0.2623 | 0.2624 | 0.2623 | 0.2626 | 0.3872 |
| full_standard | 0.7799 | 0.5469 | 0.3824 | 0.6024 | 0.2801 | 0.1563 |
| full_balanced | 0.7792 | 0.5444 | 0.5536 | 0.4325 | 0.7689 | 0.1937 |
| reduced_standard | 0.7793 | 0.5449 | 0.3807 | 0.5953 | 0.2798 | 0.1566 |
| reduced_balanced | 0.7786 | 0.5422 | 0.5544 | 0.4335 | 0.7689 | 0.1940 |
| no_history_standard | 0.7432 | 0.4598 | 0.2348 | 0.5493 | 0.1493 | 0.1663 |
| no_history_balanced | 0.7418 | 0.4545 | 0.5302 | 0.3991 | 0.7897 | 0.2081 |

## 7. Class Imbalance Analysis

For full logistic regression, balancing changes recall from 0.209 to 0.683, precision from 0.610 to 0.416, F1 from 0.312 to 0.517, and false positives from 720 to 5,173. The train-only weights are 0.678 for class 0 and 1.906 for class 1. Full balanced AP moves from 0.5060 to 0.5045. The threshold comparison measures the combined effect of the fitted model and the common 0.5 decision rule.

| model | reference | delta_roc_auc | delta_average_precision | delta_f1 | delta_recall | delta_brier |
| --- | --- | --- | --- | --- | --- | --- |
| full_balanced | full_standard | -0.0006 | -0.0015 | 0.2054 | 0.4738 | 0.0303 |
| reduced_balanced | reduced_standard | -0.0008 | -0.0018 | 0.1953 | 0.4430 | 0.0295 |
| no_history_balanced | no_history_standard | -0.0012 | -0.0032 | 0.3232 | 0.5969 | 0.0324 |

## 8. Feature Configuration Comparison

The full, reduced, and no-history designs have 248, 242, and 231 columns. The no-year designs each have one fewer column. Reduced removes three source fields and the corresponding missingness indicators. The paired comparisons below use the same row order, fit periods and optimizer settings.

| model | reference | delta_roc_auc | delta_average_precision | delta_f1 | delta_recall | delta_brier |
| --- | --- | --- | --- | --- | --- | --- |
| full_standard | reduced_standard | 0.0012 | 0.0028 | -0.0004 | -0.0033 | -0.0007 |
| full_balanced | reduced_balanced | 0.0014 | 0.0031 | 0.0097 | 0.0274 | 0.0001 |

## 9. Historical Funding Ablation Study

No-history removes prior financing features, derived variables, and historical missingness indicators. Its comparison with full estimates the incremental predictive value of this block under the same specification. For standard logistic regression, history increases ROC-AUC by 0.0386, AP by 0.0827, and F1 by 0.1500. The paired issuer-bootstrap interval for the AP difference is [0.0667, 0.0954]. Cohort and filing behavior can help explain the observed association.

| model | reference | delta_roc_auc | delta_average_precision | delta_f1 | delta_recall | delta_brier |
| --- | --- | --- | --- | --- | --- | --- |
| full_standard | no_history_standard | 0.0386 | 0.0827 | 0.1500 | 0.1148 | -0.0089 |
| reduced_standard | no_history_standard | 0.0374 | 0.0800 | 0.1504 | 0.1181 | -0.0082 |
| full_balanced | no_history_balanced | 0.0392 | 0.0844 | 0.0322 | -0.0083 | -0.0110 |
| reduced_balanced | no_history_balanced | 0.0378 | 0.0813 | 0.0225 | -0.0358 | -0.0111 |

## 10. Temporal Feature Sensitivity

These differences subtract the matched model with filing year from the fit without it. The train-fitted scaling of calendar year extrapolates to later dates, so its use can affect the level of predicted probability as well as ranking. For full standard, omitting year changes AP by -0.0010 and F1 by +0.0499 at the fixed cutoff. Across all fits, reduced_balanced_no_year has the highest F1 (0.5261). This is a sensitivity result on the shared validation set.

| model | reference | delta_roc_auc | delta_average_precision | delta_f1 | delta_recall | delta_brier |
| --- | --- | --- | --- | --- | --- | --- |
| full_standard_no_year | full_standard | -0.0004 | -0.0010 | 0.0499 | 0.0543 | 0.0002 |
| full_balanced_no_year | full_balanced | -0.0004 | -0.0010 | 0.0089 | 0.0890 | 0.0113 |
| reduced_standard_no_year | reduced_standard | -0.0003 | -0.0007 | 0.0624 | 0.0706 | 0.0004 |
| reduced_balanced_no_year | reduced_balanced | -0.0003 | -0.0007 | 0.0189 | 0.1244 | 0.0145 |
| no_history_standard_no_year | no_history_standard | -0.0005 | -0.0009 | 0.0697 | 0.0560 | 0.0004 |
| no_history_balanced_no_year | no_history_balanced | -0.0005 | -0.0010 | 0.0186 | 0.1057 | 0.0163 |

## 11. Financial Interpretation of Coefficients

Coefficients come from full standard logistic regression unless indicated. A one-unit numeric change means one training standard deviation on the actual working scale. For a log-transformed amount, this is a change in log(1 + amount), not one dollar. For a binary indicator, exp(coefficient) gives the conditional odds multiplier for a one-unit change. For two industry categories A and B, exp(beta_A − beta_B) compares their fitted odds while holding other inputs fixed. Individual category coefficients depend on the encoding and regularized intercept. Correlated histories, deal size and derived ratios can redistribute weights, and L2 shrinks coefficients. The positive cumulative amount coefficient and negative historical mean amount coefficient illustrate how jointly included count, total and mean describe different conditional comparisons. Several of these inputs cannot vary independently in real filings. The size of the commission share coefficient merits caution because the train scale includes large ratios and this variable is closely related to the reported commission. These are predictive conditional associations.

| feature | coefficient | odds_ratio | scale |
| --- | --- | --- | --- |
| numeric__log_amount_sold | 0.0623 | 1.0643 | one training SD on the working scale |
| numeric__log_investor_count | 0.0284 | 1.0288 | one training SD on the working scale |
| numeric__director_count | 0.2219 | 1.2485 | one training SD on the working scale |
| numeric__company_age | 0.0527 | 1.0541 | one training SD on the working scale |
| numeric__funding_completion_rate | 0.1017 | 1.1071 | one training SD on the working scale |
| numeric__previous_round_count | 0.7195 | 2.0535 | one training SD on the working scale |
| numeric__log_previous_reported_funding | 1.5312 | 4.6238 | one training SD on the working scale |
| numeric__days_since_last_round | -0.1901 | 0.8269 | one training SD on the working scale |
| indicator__has_previous_funding | 1.6251 | 5.0790 | one-unit indicator change |

Largest negative and positive coefficients:

| feature | coefficient | odds_ratio | scale |
| --- | --- | --- | --- |
| category__industry_residential | -1.7274 | 0.1777 | one-hot coefficient; compare within field |
| category__industry_reits and finance | -1.6563 | 0.1908 | one-hot coefficient; compare within field |
| category__state_or_country_d0 | -1.5481 | 0.2126 | one-hot coefficient; compare within field |
| category__industry_commercial | -1.5457 | 0.2132 | one-hot coefficient; compare within field |
| indicator__previous_day_ambiguous | -1.4034 | 0.2458 | one-unit indicator change |
| indicator__has_previous_funding | 1.6251 | 5.0790 | one-unit indicator change |
| numeric__commission_share | 1.5495 | 4.7092 | one training SD on the working scale |
| numeric__log_previous_reported_funding | 1.5312 | 4.6238 | one training SD on the working scale |
| category__incorporation_jurisdiction_alaska | 0.9044 | 2.4704 | one-hot coefficient; compare within field |
| category__industry_investment banking | 0.7651 | 2.1493 | one-hot coefficient; compare within field |

Lowest and highest fitted industry coefficients:

| feature | coefficient | odds_ratio | scale |
| --- | --- | --- | --- |
| category__industry_residential | -1.7274 | 0.1777 | one-hot coefficient; compare within field |
| category__industry_reits and finance | -1.6563 | 0.1908 | one-hot coefficient; compare within field |
| category__industry_commercial | -1.5457 | 0.2132 | one-hot coefficient; compare within field |
| category__industry_investment banking | 0.7651 | 2.1493 | one-hot coefficient; compare within field |
| category__industry_insurance | 0.7553 | 2.1282 | one-hot coefficient; compare within field |
| category__industry_biotechnology | 0.4874 | 1.6281 | one-hot coefficient; compare within field |

## 12. Classification Threshold Analysis

Threshold diagnostics for full_standard show the workload and missed opportunities implied by changing the cutoff. All thresholds here are exploratory on the same validation set. If an operational cutoff is needed later, estimate it from forward out-of-fold training predictions with the 24-month purge and an explicit cost or capacity constraint.

| threshold | precision | recall | specificity | f1 | balanced_accuracy | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2500 | 0.4103 | 0.7243 | 0.6777 | 0.5239 | 0.7010 | 5613 | 1487 |
| 0.5000 | 0.6104 | 0.2092 | 0.9587 | 0.3116 | 0.5839 | 720 | 4265 |
| 0.7500 | 0.8295 | 0.0469 | 0.9970 | 0.0888 | 0.5220 | 52 | 5140 |

## 13. Probability Calibration

| model | positive_rate | mean_probability | brier | log_loss |
| --- | --- | --- | --- | --- |
| dummy_most_frequent | 0.2364 | 0.0000 | 0.2364 | 8.5215 |
| dummy_stratified | 0.2364 | 0.2641 | 0.3756 | 13.5383 |
| full_standard | 0.2364 | 0.2252 | 0.1484 | 0.4508 |
| full_balanced | 0.2364 | 0.3908 | 0.1787 | 0.5228 |
| reduced_standard | 0.2364 | 0.2232 | 0.1491 | 0.4525 |
| reduced_balanced | 0.2364 | 0.3882 | 0.1786 | 0.5230 |
| no_history_standard | 0.2364 | 0.2209 | 0.1573 | 0.4706 |
| no_history_balanced | 0.2364 | 0.3957 | 0.1897 | 0.5428 |

Class weighting changes the relative contribution of positive and negative observations to log loss. Consequently, a weighted model can classify more positives at 0.5 while overestimating absolute probability under the observed validation prevalence. For full regression, weighting moves the mean probability from 22.52% to 39.08% at a validation prevalence of 23.64%. Brier rises from 0.1484 to 0.1787 and log loss rises from 0.4508 to 0.5228. Calibration bins preserve tied scores and can have unequal counts. The following bins for full_standard are ordered by predicted probability.

| bin | n | mean_probability | observed_rate |
| --- | --- | --- | --- |
| 1 | 2282 | 0.0147 | 0.0197 |
| 2 | 2281 | 0.0256 | 0.0206 |
| 3 | 2281 | 0.0518 | 0.0522 |
| 4 | 2281 | 0.1142 | 0.1245 |
| 5 | 2281 | 0.1782 | 0.2039 |
| 6 | 2281 | 0.2350 | 0.2880 |
| 7 | 2281 | 0.2769 | 0.3336 |
| 8 | 2281 | 0.3294 | 0.3376 |
| 9 | 2281 | 0.4170 | 0.4042 |
| 10 | 2281 | 0.6097 | 0.5800 |

## 14. Subgroup Performance

The table shows full_standard for groups with issuer overlap, history status, year and industry. Industries require at least 300 rows and 20 observations in each class. Detailed estimates for every fit are saved separately. An issuer absent from train can still have a point-in-time financing history.

| segment | group | n | positives | positive_rate | roc_auc | average_precision | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| issuer_overlap | Seen in train | 3424 | 1370 | 0.4001 | 0.6924 | 0.6244 | 0.4883 |
| issuer_overlap | Absent from train | 19387 | 4023 | 0.2075 | 0.7829 | 0.4558 | 0.2353 |
| history | Prior observed funding | 7719 | 3150 | 0.4081 | 0.6605 | 0.5899 | 0.4505 |
| history | No prior observed funding | 15092 | 2243 | 0.1486 | 0.7860 | 0.3234 | 0.0027 |
| year | 2020 | 9824 | 2583 | 0.2629 | 0.7932 | 0.5631 | 0.3478 |
| year | 2021 | 12987 | 2810 | 0.2164 | 0.7630 | 0.4551 | 0.2774 |
| industry | Other Technology | 5377 | 1782 | 0.3314 | 0.6131 | 0.4544 | 0.2244 |
| industry | Other | 5188 | 1658 | 0.3196 | 0.7232 | 0.5540 | 0.3978 |
| industry | Commercial | 2147 | 44 | 0.0205 | 0.5903 | 0.0435 | 0.0000 |
| industry | Residential | 1453 | 40 | 0.0275 | 0.6273 | 0.0859 | 0.0000 |
| industry | Other Health Care | 1357 | 370 | 0.2727 | 0.6284 | 0.3763 | 0.1728 |
| industry | Other Real Estate | 1331 | 45 | 0.0338 | 0.6964 | 0.2845 | 0.0000 |
| industry | Biotechnology | 1112 | 373 | 0.3354 | 0.6157 | 0.4628 | 0.3184 |
| industry | REITS and Finance | 882 | 24 | 0.0272 | 0.7520 | 0.3021 | 0.0800 |
| industry | Investing | 739 | 114 | 0.1543 | 0.8738 | 0.7221 | 0.4636 |
| industry | Manufacturing | 373 | 109 | 0.2922 | 0.6974 | 0.5317 | 0.3357 |
| industry | Retailing | 353 | 104 | 0.2946 | 0.6595 | 0.4491 | 0.1789 |
| industry | Pharmaceuticals | 337 | 109 | 0.3234 | 0.6760 | 0.5099 | 0.3056 |
| industry | Other Banking and Financial Services | 319 | 99 | 0.3103 | 0.7160 | 0.5198 | 0.3231 |

## 15. Generalization and Limitations

For full_standard, ROC-AUC changes from 0.7799 on train to 0.7775 on validation. AP changes from 0.5469 to 0.5060. Between 2020 and 2021, positive prevalence changes from 26.29% to 21.64% and ROC-AUC from 0.7932 to 0.7630. Train–validation differences combine estimation optimism and changes in filing cohorts. Two validation years, class-rate differences and composition shifts limit conclusions about temporal drift. SEC coverage and the available history window also constrain interpretation.

## 16. Recommendations for Advanced Models

Compare Decision Tree, Random Forest and XGBoost against the fixed baselines on the same validation accessions. Refit preprocessing within each purged temporal training fold used for tuning. Carry full and no-history designs to quantify nonlinear incremental history, and compare probability quality with AP, Brier and log loss. Evaluate any probability calibrator on a forward window separate from its fit window. Open the 2024 reserve after specifications and evaluation rules are fixed.

## 17. Conclusion

Primary rankings favor full_standard by ROC-AUC and full_standard by AP. At the fixed cutoff, full_balanced leads by F1. These baselines quantify the ranking, operating-point and probability tradeoffs for subsequent SEC-reported fundraising.

- [Validation metrics](tables/validation_metrics.csv)
- [Training metrics](tables/train_metrics.csv)
- [Confidence intervals and paired contrasts](tables/bootstrap_intervals.csv)
- [All sensitivity comparisons](tables/ablation_results.csv)
- [Calibration plot](figures/calibration.png)
- [ROC curves](figures/roc.png)
- [Precision–recall curves](figures/precision_recall.png)
