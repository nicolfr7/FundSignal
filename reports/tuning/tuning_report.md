# Hyperparameter tuning for subsequent SEC Form D funding

## 1. Introduction

The target is a subsequent eligible Form D equity financing declaration within 24 calendar months.
This measures observed filing activity and has incomplete coverage of economic fundraising.

## 2. Hyperparameter Optimization Objectives

The objective is mean Average Precision (AP) across two equally weighted forward-validation windows.
AP is computed from probabilistic rankings and uses recall-increment weighting. ROC-AUC complements ranking and Brier measures squared
probability error. The classification threshold remains 0.5. Class weighting is fixed at one.

## 3. Temporal Validation Methodology

| fold | partition | rows | first_date | last_date | last_label_end | positive_rate |
| --- | --- | --- | --- | --- | --- | --- |
| 2016 | train | 8661 | 2013-01-02 00:00:00 | 2013-12-31 00:00:00 | 2015-12-31 00:00:00 | 0.2950 |
| 2016 | purge | 19362 | 2014-01-02 00:00:00 | 2015-12-31 00:00:00 | 2017-12-31 00:00:00 | 0.2584 |
| 2016 | validation | 9588 | 2016-01-04 00:00:00 | 2016-12-30 00:00:00 | 2018-12-30 00:00:00 | 0.2575 |
| 2017 | train | 18323 | 2013-01-02 00:00:00 | 2014-12-31 00:00:00 | 2016-12-31 00:00:00 | 0.2817 |
| 2017 | purge | 19288 | 2015-01-02 00:00:00 | 2016-12-30 00:00:00 | 2018-12-30 00:00:00 | 0.2523 |
| 2017 | validation | 10324 | 2017-01-03 00:00:00 | 2017-12-29 00:00:00 | 2019-12-29 00:00:00 | 0.2464 |

The 24-calendar-month training label deadline is strictly earlier than the next validation window.
The main train consists of 47,935 filings from 2013–2017, and the main validation consists of
22,811 filings from 2020–2021. The two outer purge intervals are unchanged and 2024 remains sealed.
We audited the previous recipe and rebuilt Top-20 and L1 using only each fold's eligible training
filings and labels. Preprocessing fits are fixed across trials within each fold.

| recipe | fold | prior_ap | trial_0_ap | ap_delta | matched_groups |
| --- | --- | --- | --- | --- | --- |
| l1_selected | 2016 | 0.5267 | 0.5267 | 0.0000 | True |
| l1_selected | 2017 | 0.5414 | 0.5414 | 0.0000 | True |
| top_20 | 2016 | 0.5225 | 0.5225 | 0.0000 | True |
| top_20 | 2017 | 0.5365 | 0.5365 | 0.0000 | True |

## 4. Search Space Definition

| parameter | scale | min | max |
| --- | --- | --- | --- |
| n_estimators | int | 100.0000 | 800.0000 |
| max_depth | int | 2.0000 | 7.0000 |
| learning_rate | log | 0.0100 | 0.2000 |
| min_child_weight | float | 1.0000 | 30.0000 |
| subsample | float | 0.5000 | 1.0000 |
| colsample_bytree | float | 0.5000 | 1.0000 |
| gamma | float | 0.0000 | 5.0000 |
| reg_alpha | float | 0.0000 | 10.0000 |
| reg_lambda | log | 0.1000 | 30.0000 |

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

Completed trials: 80 across both recipes. The score range includes the reference.

| recipe | min | median | max |
| --- | --- | --- | --- |
| l1_selected | 0.5333 | 0.5416 | 0.5438 |
| top_20 | 0.5295 | 0.5415 | 0.5439 |

| recipe | trial | n_estimators | max_depth | learning_rate | min_child_weight | subsample | colsample_bytree | gamma | reg_alpha | reg_lambda | average_precision | ap_std | brier | ap_gap | leaves |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top_20 | 39 | 160 | 6 | 0.0289 | 15.4158 | 0.6908 | 0.9078 | 3.8257 | 3.4472 | 0.1361 | 0.5439 | 0.0024 | 0.1516 | 0.0834 | 2054.5000 |
| l1_selected | 5 | 179 | 7 | 0.0887 | 11.1926 | 0.8538 | 0.8998 | 3.2278 | 4.1460 | 5.6095 | 0.5431 | 0.0022 | 0.1515 | 0.1069 | 1213.0000 |

## 7. Hyperparameter Importance

The fANOVA estimates describe variation over the explored trial distribution. Correlation columns
are rank associations with internal AP and the train–validation gap. TPE preferentially explores
some regions and parameters interact, so these are descriptive sensitivity results.

| recipe | parameter | fanova_importance | rho_ap | rho_gap |
| --- | --- | --- | --- | --- |
| l1_selected | gamma | 0.5163 | 0.2383 | -0.3285 |
| top_20 | gamma | 0.4303 | 0.4529 | -0.4251 |
| top_20 | n_estimators | 0.1710 | -0.3422 | 0.5355 |
| top_20 | min_child_weight | 0.1500 | 0.0775 | -0.0529 |
| l1_selected | reg_lambda | 0.1407 | 0.3797 | -0.1191 |
| l1_selected | min_child_weight | 0.0996 | 0.0863 | -0.0683 |
| top_20 | reg_alpha | 0.0598 | -0.0696 | -0.6570 |
| l1_selected | max_depth | 0.0577 | 0.6583 | -0.1713 |

## 8. Overfitting and Regularization Analysis

The most extreme train–validation gaps and lowest train AP values show how trial complexity varies.

| recipe | trial | diagnostic | max_depth | min_child_weight | gamma | reg_alpha | reg_lambda | subsample | colsample_bytree | train_average_precision | average_precision | ap_gap | ap_std | leaves |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| l1_selected | 3 | largest gap | 5 | 3.2414 | 0.2426 | 1.6332 | 0.1937 | 0.7222 | 0.7364 | 0.7942 | 0.5368 | 0.2574 | 0.0047 | 16292.0000 |
| top_20 | 3 | largest gap | 5 | 3.2414 | 0.2426 | 1.6332 | 0.1937 | 0.7222 | 0.7364 | 0.7870 | 0.5330 | 0.2541 | 0.0026 | 16410.0000 |
| l1_selected | 17 | lowest training AP | 6 | 11.7775 | 4.8008 | 8.5005 | 4.0720 | 0.8391 | 0.7086 | 0.6089 | 0.5405 | 0.0684 | 0.0035 | 680.5000 |
| top_20 | 19 | lowest training AP | 6 | 19.2362 | 4.5730 | 4.8858 | 0.1418 | 0.5300 | 0.8398 | 0.5993 | 0.5378 | 0.0615 | 0.0001 | 1288.5000 |

Lower depth and stronger split penalties constrain growth. Feature and row subsampling alter split
opportunities and the ensemble variance. The correlation table quantifies their associations in
these trials. A low gap accompanied by poor training and validation AP is evidence consistent with
underfitting. High train AP and a poor held-out AP can indicate overfitting or a change in cohorts.

## 9. Before and After Tuning Comparison

| model | group_count | encoded_count | internal_ap | train_average_precision | average_precision | roc_auc | brier | f1 | ap_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost_full_standard_no_year | 40 | 247 | 0.5299 | 0.6507 | 0.5326 | 0.7911 | 0.1445 | 0.3654 | 0.1180 |
| l1_selected_tuned | 39 | 246 | 0.5431 | 0.6099 | 0.5321 | 0.7918 | 0.1445 | 0.3623 | 0.0778 |
| xgboost_l1_selected | 39 | 246 | 0.5340 | 0.6461 | 0.5314 | 0.7910 | 0.1446 | 0.3616 | 0.1147 |
| top_20_tuned | 20 | 205 | 0.5439 | 0.5844 | 0.5296 | 0.7898 | 0.1447 | 0.3414 | 0.0547 |
| xgboost_top_20 | 20 | 205 | 0.5295 | 0.6401 | 0.5289 | 0.7898 | 0.1450 | 0.3593 | 0.1112 |
| full_standard | 41 | 248 | 0.5184 | 0.5469 | 0.5060 | 0.7775 | 0.1484 | 0.3116 | 0.0409 |
| dummy_prior | 0 | 0 | 0.2520 | 0.2623 | 0.2364 | 0.5000 | 0.1812 | 0.0000 | 0.0259 |

| model | reference | delta_internal_ap | delta_average_precision | relative_average_precision | delta_roc_auc | delta_brier | delta_f1 | delta_ap_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top_20_tuned | xgboost_top_20 | 0.0144 | 0.0008 | 0.0014 | -0.0000 | -0.0002 | -0.0179 | -0.0565 |
| l1_selected_tuned | xgboost_l1_selected | 0.0091 | 0.0008 | 0.0014 | 0.0008 | -0.0001 | 0.0007 | -0.0369 |

top_20_tuned changes main-validation AP by +0.0008 and the train?validation AP gap by -0.0565. l1_selected_tuned changes main-validation AP by +0.0008 and the train?validation AP gap by -0.0369. A positive AP delta indicates improved ranking and a negative Brier delta indicates lower squared
probability error. The entire table includes paired comparisons to the other references.

## 10. Feature Configuration Comparison

The highest observed AP across the scored models is 0.5326 for
**xgboost_full_standard_no_year**. The strongest tuned result is **l1_selected_tuned**, with
39 source groups and 246 columns.
Full and the untuned recipes retain their existing main-validation predictions.

## 11. Probability Calibration Assessment

| model | positive_rate | mean_probability | brier | log_loss |
| --- | --- | --- | --- | --- |
| xgboost_full_standard_no_year | 0.2364 | 0.2486 | 0.1445 | 0.4350 |
| l1_selected_tuned | 0.2364 | 0.2517 | 0.1445 | 0.4350 |
| xgboost_l1_selected | 0.2364 | 0.2493 | 0.1446 | 0.4353 |
| top_20_tuned | 0.2364 | 0.2526 | 0.1447 | 0.4366 |
| xgboost_top_20 | 0.2364 | 0.2489 | 0.1450 | 0.4361 |
| full_standard | 0.2364 | 0.2252 | 0.1484 | 0.4508 |
| dummy_prior | 0.2364 | 0.2623 | 0.1812 | 0.5487 |

The calibration bins are ordered by predicted probability and honor tied scores. This is an
assessment of the original probabilities before formal recalibration.

## 12. Temporal Generalization

| model | group | n | positive_rate | average_precision | roc_auc | brier |
| --- | --- | --- | --- | --- | --- | --- |
| top_20_tuned | 2020 | 9824 | 0.2629 | 0.5763 | 0.8003 | 0.1507 |
| l1_selected_tuned | 2020 | 9824 | 0.2629 | 0.5809 | 0.8030 | 0.1498 |
| top_20_tuned | 2021 | 12987 | 0.2164 | 0.4898 | 0.7805 | 0.1402 |
| l1_selected_tuned | 2021 | 12987 | 0.2164 | 0.4898 | 0.7818 | 0.1405 |

For the best tuned candidate, the issuer-level segments show the following variation.

| segment | group | n | positive_rate | average_precision | roc_auc | brier |
| --- | --- | --- | --- | --- | --- | --- |
| issuer_overlap | Seen in train | 3424 | 0.4001 | 0.6579 | 0.7143 | 0.2040 |
| issuer_overlap | Absent from train | 19387 | 0.2075 | 0.4793 | 0.7968 | 0.1340 |
| history | Prior observed funding | 7719 | 0.4081 | 0.6214 | 0.6829 | 0.2154 |
| history | No prior observed funding | 15092 | 0.1486 | 0.3442 | 0.8006 | 0.1082 |

Adequately represented sectors are included in the full subgroup table. Changes in AP between years
are interpreted alongside the change in prevalence.

## 13. Statistical Uncertainty

300 paired percentile bootstrap replicates resample entire CIK groups.
Intervals condition on the fitted candidates and reuse the same validation observations that were
used during development. Common temporal shocks and refitting variability are outside this
calculation. The paired AP interval includes zero for each before-and-after comparison. An interval crossing zero does not establish equivalence.

| model_or_contrast | metric | ci_lower | ci_upper |
| --- | --- | --- | --- |
| top_20_tuned minus xgboost_top_20 | roc_auc | -0.0019 | 0.0017 |
| top_20_tuned minus xgboost_top_20 | average_precision | -0.0027 | 0.0040 |
| top_20_tuned minus xgboost_top_20 | brier | -0.0007 | 0.0002 |
| top_20_tuned minus xgboost_full_standard_no_year | roc_auc | -0.0033 | 0.0004 |
| top_20_tuned minus xgboost_full_standard_no_year | average_precision | -0.0063 | 0.0008 |
| top_20_tuned minus xgboost_full_standard_no_year | brier | -0.0002 | 0.0007 |
| top_20_tuned minus full_standard | roc_auc | 0.0084 | 0.0151 |
| top_20_tuned minus full_standard | average_precision | 0.0163 | 0.0305 |
| top_20_tuned minus full_standard | brier | -0.0047 | -0.0027 |
| l1_selected_tuned minus xgboost_l1_selected | roc_auc | -0.0007 | 0.0025 |
| l1_selected_tuned minus xgboost_l1_selected | average_precision | -0.0020 | 0.0036 |
| l1_selected_tuned minus xgboost_l1_selected | brier | -0.0005 | 0.0002 |
| l1_selected_tuned minus xgboost_full_standard_no_year | roc_auc | -0.0010 | 0.0024 |
| l1_selected_tuned minus xgboost_full_standard_no_year | average_precision | -0.0033 | 0.0026 |
| l1_selected_tuned minus xgboost_full_standard_no_year | brier | -0.0004 | 0.0004 |
| l1_selected_tuned minus full_standard | roc_auc | 0.0105 | 0.0175 |
| l1_selected_tuned minus full_standard | average_precision | 0.0186 | 0.0332 |
| l1_selected_tuned minus full_standard | brier | -0.0050 | -0.0028 |

## 14. Computational Efficiency

| model | fit_seconds | prediction_seconds | artifact_bytes | leaves |
| --- | --- | --- | --- | --- |
| xgboost_full_standard_no_year | 6.4287 | 0.0727 | 269535 | 8443.0000 |
| l1_selected_tuned | 2.5670 | 0.0415 | 199407 | 2514.0000 |
| xgboost_l1_selected | 3.6439 | 0.0490 | 369699 | 8254.0000 |
| top_20_tuned | 2.5796 | 0.0337 | 229482 | 3651.0000 |
| xgboost_top_20 | 3.2039 | 0.0441 | 370294 | 8366.0000 |
| full_standard | NA | NA | 9096 | NA |
| dummy_prior | 0.0027 | 0.0012 | 6108 | NA |

Times concern the classifier on encoded inputs and can vary with CPU load. Saved artifact sizes
include the complete inference pipeline where available and reflect the serializer packaging.
Prior logistic timings were unavailable.

## 15. Selected Models

The predeclared tie window is 0.001 AP from the best internal trial. Eligible trials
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
classification threshold. The observed main-validation ranking favors **xgboost_full_standard_no_year**.
The best tuned result is **l1_selected_tuned** at AP 0.5321.
top_20_tuned changes main-validation AP by +0.0008 and the train?validation AP gap by -0.0565. l1_selected_tuned changes main-validation AP by +0.0008 and the train?validation AP gap by -0.0369. The paired AP interval includes zero for each before-and-after comparison. Retain the tuned models for the reduction in complexity and the
small observed changes in AP, with the untuned Full model as the ranking reference.

- [All Optuna trials](tables/optuna_trials.csv)
- [Frozen candidates](tables/best_hyperparameters.csv)
- [Aligned model comparison](tables/model_comparison.csv)
- [Paired intervals](tables/confidence_intervals.csv)
- [Subgroups](tables/subgroup_performance.csv)
