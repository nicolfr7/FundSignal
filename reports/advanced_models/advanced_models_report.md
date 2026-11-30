# Advanced machine learning for subsequent SEC Form D funding

## 1. Introduction

This experiment evaluates whether nonlinear tree models improve prediction of a subsequent eligible SEC Form D financing declaration within 24 calendar months. An outcome is a qualifying observed filing. Economic financings outside the dataset and rounds split across multiple filing numbers remain limitations.

## 2. Experimental Methodology

The experiment fits 18 primary combinations of family, feature configuration and weighting. Six paired Full fits omit filing year, covering both weighting schemes in each family. Dummy Prior provides a constant probabilistic baseline. Existing logistic and dummy results are read from baseline artifacts after verifying validation identifiers, outcomes and metrics. The externally defined cutoff is 0.5. AP is the recall-weighted precision score, while ROC-AUC measures discrimination and Brier measures squared probability error.

| split | rows | first_date | last_date | last_deadline |
| --- | --- | --- | --- | --- |
| train | 47935 | 2013-01-02 | 2017-12-29 | 2019-12-29 |
| purge_before_validation | 21325 | 2018-01-02 | 2019-12-31 | 2021-12-31 |
| validation | 22811 | 2020-01-02 | 2021-12-30 | 2023-12-30 |
| purge_before_test | 22225 | 2022-01-03 | 2023-12-29 | 2025-12-29 |
| test | 7006 | 2024-01-02 | 2024-09-27 | 2026-09-27 |

The training and validation label deadlines precede their next evaluation dates. Purge rows and the 2024 reserve contribute no supervised examples. The baseline row alignment and source digests were verified. The tree preprocessor preserves train-fitted imputations and one-hot levels. Full, Reduced and No-history contain 248, 242 and 231 encoded columns, and Full without year contains 247.

## 3. Decision Tree

The Gini tree uses depth at most 8, a minimum split size of 50 and a minimum leaf size of 25. The AP-leading tree is decision_tree_full_balanced, with actual depth 8 and 178 leaves. Its AP is 0.5697 on train and 0.4908 on validation. The root uses `numeric__previous_reported_funding` at 276.5. The figure and rules table expose the first three levels and the training counts.

## 4. Random Forest

The forest averages 300 bootstrapped trees with depth at most 15 and square-root feature sampling. The AP-leading forest is random_forest_full_balanced. Its validation AP differs from the leading single tree by +0.0304. Its train–validation AP gap is +0.1388. Stability is examined across validation years and issuer-cluster bootstrap draws. This fixed-seed experiment does not estimate variability from refitting with other forest seeds.

## 5. XGBoost

The histogram booster uses 400 trees and the prescribed learning rate, depth, sampling and regularization. It uses CPU with at most 4 threads and no validation-driven early stopping. The balanced positive weight is 2.8128, calculated from the negative-to-positive ratio on train. Dense float32 inputs preserve meaningful zeros, including indicators and structural zeros. A sparse matrix is retained for the other tree estimators. [XGBoost documentation on sparse inputs](https://xgboost.readthedocs.io/en/stable/faq.html)

The AP-leading boosted model is xgboost_full_standard. Its train AP is 0.6537 and validation AP is 0.5302.

## 6. Model Comparison

| model | roc_auc | average_precision | precision | recall | f1 | brier | log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dummy_prior | 0.5000 | 0.2364 | 0.0000 | 0.0000 | 0.0000 | 0.1812 | 0.5487 |
| full_standard | 0.7775 | 0.5060 | 0.6104 | 0.2092 | 0.3116 | 0.1484 | 0.4508 |
| decision_tree_full_balanced | 0.7720 | 0.4908 | 0.3866 | 0.7925 | 0.5197 | 0.1930 | 0.5756 |
| random_forest_full_balanced | 0.7866 | 0.5212 | 0.3822 | 0.8376 | 0.5249 | 0.1868 | 0.5373 |
| xgboost_full_standard | 0.7904 | 0.5302 | 0.6153 | 0.2459 | 0.3514 | 0.1446 | 0.4353 |

| scope | metric | model | value |
| --- | --- | --- | --- |
| Primary advanced | average_precision | xgboost_full_standard | 0.5302 |
| All models and sensitivity fits | average_precision | xgboost_full_standard_no_year | 0.5326 |
| Primary advanced | roc_auc | xgboost_full_standard | 0.7904 |
| All models and sensitivity fits | roc_auc | xgboost_full_standard_no_year | 0.7911 |
| Primary advanced | f1 | xgboost_full_balanced | 0.5309 |
| All models and sensitivity fits | f1 | xgboost_full_balanced_no_year | 0.5310 |
| Primary advanced | brier | xgboost_full_standard | 0.1446 |
| All models and sensitivity fits | brier | xgboost_full_standard_no_year | 0.1445 |

The leading primary tree model by AP is **xgboost_full_standard**. Versus Full Standard Logistic Regression, its AP changes by +0.0242 (+4.78%), ROC-AUC by +0.0129, precision by +0.0049, and Brier by -0.0038. Model choice depends on whether the use case prioritizes ranking, probability estimates or classification under an explicit operating constraint. See the global table for all designs and relative changes.

## 7. Class Imbalance Analysis

The positive prevalence is 26.23% in train and 23.64% in validation. Weighting shifts the classification operating point and can change ranking and calibration. The differences below subtract the matching standard fit from its balanced counterpart.

| model | reference | delta_roc_auc | delta_average_precision | delta_f1 | delta_recall | delta_brier | delta_precision | delta_fp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decision_tree_full_balanced | decision_tree_full_standard | 0.0018 | 0.0055 | 0.1815 | 0.5518 | 0.0422 | -0.1817 | 5796 |
| decision_tree_reduced_balanced | decision_tree_reduced_standard | 0.0008 | 0.0021 | 0.1654 | 0.5268 | 0.0431 | -0.1731 | 5595 |
| decision_tree_no_history_balanced | decision_tree_no_history_standard | -0.0057 | -0.0119 | 0.3107 | 0.6957 | 0.0512 | -0.2020 | 7314 |
| random_forest_full_balanced | random_forest_full_standard | 0.0014 | 0.0004 | 0.2137 | 0.6334 | 0.0405 | -0.2720 | 6720 |
| random_forest_reduced_balanced | random_forest_reduced_standard | 0.0009 | -0.0012 | 0.2111 | 0.6345 | 0.0414 | -0.2731 | 6757 |
| random_forest_no_history_balanced | random_forest_no_history_standard | -0.0023 | -0.0060 | 0.3443 | 0.7417 | 0.0429 | -0.2500 | 7424 |
| xgboost_full_balanced | xgboost_full_standard | -0.0007 | -0.0002 | 0.1796 | 0.5401 | 0.0368 | -0.2145 | 5507 |
| xgboost_reduced_balanced | xgboost_reduced_standard | -0.0012 | -0.0010 | 0.1852 | 0.5509 | 0.0377 | -0.2104 | 5603 |
| xgboost_no_history_balanced | xgboost_no_history_standard | -0.0005 | -0.0008 | 0.2934 | 0.6677 | 0.0395 | -0.2081 | 6707 |

## 8. Historical Funding Ablation Study

| model | reference | delta_roc_auc | delta_average_precision | delta_f1 | delta_recall | delta_brier |
| --- | --- | --- | --- | --- | --- | --- |
| decision_tree_full_standard | decision_tree_no_history_standard | 0.0279 | 0.0606 | 0.1522 | 0.1292 | -0.0060 |
| decision_tree_full_balanced | decision_tree_no_history_balanced | 0.0354 | 0.0780 | 0.0231 | -0.0146 | -0.0149 |
| random_forest_full_standard | random_forest_no_history_standard | 0.0245 | 0.0585 | 0.1432 | 0.1070 | -0.0066 |
| random_forest_full_balanced | random_forest_no_history_balanced | 0.0282 | 0.0649 | 0.0126 | -0.0013 | -0.0090 |
| xgboost_full_standard | xgboost_no_history_standard | 0.0302 | 0.0720 | 0.1346 | 0.1127 | -0.0080 |
| xgboost_full_balanced | xgboost_no_history_balanced | 0.0300 | 0.0726 | 0.0208 | -0.0148 | -0.0106 |

For comparison, Full Standard Logistic Regression gains 0.0827 AP over its no-history design. Tree contrasts use matched weights and the same validation filings. A difference measures incremental information for the specified model and encoded design.

## 9. Temporal Feature Sensitivity

The Full preprocessor is refit using train with year removed. Differences subtract the corresponding model with year. The tree comparisons use the same seeds and hyperparameters after removal. A single change in available columns can also affect which variables are sampled at a split.

| model | reference | delta_roc_auc | delta_average_precision | delta_f1 | delta_recall | delta_brier |
| --- | --- | --- | --- | --- | --- | --- |
| decision_tree_full_standard_no_year | decision_tree_full_standard | 0.0004 | 0.0011 | 0.0034 | 0.0032 | -0.0001 |
| decision_tree_full_balanced_no_year | decision_tree_full_balanced | -0.0004 | -0.0007 | -0.0006 | -0.0080 | 0.0002 |
| random_forest_full_standard_no_year | random_forest_full_standard | -0.0005 | 0.0001 | 0.0065 | 0.0061 | 0.0001 |
| random_forest_full_balanced_no_year | random_forest_full_balanced | -0.0004 | -0.0007 | 0.0007 | 0.0037 | 0.0013 |
| xgboost_full_standard_no_year | xgboost_full_standard | 0.0008 | 0.0025 | 0.0140 | 0.0132 | -0.0001 |
| xgboost_full_balanced_no_year | xgboost_full_balanced | 0.0013 | 0.0020 | 0.0000 | 0.0072 | 0.0017 |

## 10. Feature Importance

Native importance is reported for every tree fit. Decision Tree and Random Forest report impurity reduction. XGBoost reports mean gain among splits using the feature. Summed normalized values permit within-model grouping, with different definitions across families. Impurity scores can favor high-cardinality inputs. Correlated signals can share or substitute for each other's importance.

The AP-loss estimates permute each encoded field as a group, including all one-hot columns for a source category. They use the same 6,000 validation rows and 3 permutations per field for the AP leader of each family. Standard deviations reflect permutation variability only. Field mappings and saved estimators support a future SHAP analysis.

| model | source_feature | mean_ap_loss | std_ap_loss |
| --- | --- | --- | --- |
| decision_tree_full_balanced | previous_reported_funding | 0.1607 | 0.0059 |
| xgboost_full_standard | previous_round_count | 0.0621 | 0.0101 |
| decision_tree_full_balanced | previous_round_count | 0.0588 | 0.0012 |
| decision_tree_full_balanced | entity_type | 0.0412 | 0.0025 |
| decision_tree_full_balanced | days_since_last_round | 0.0327 | 0.0041 |
| random_forest_full_balanced | days_since_last_round | 0.0268 | 0.0006 |
| xgboost_full_standard | days_since_last_round | 0.0260 | 0.0016 |
| random_forest_full_balanced | previous_round_count | 0.0235 | 0.0043 |
| xgboost_full_standard | industry | 0.0171 | 0.0009 |
| xgboost_full_standard | previous_reported_funding | 0.0154 | 0.0016 |
| xgboost_full_standard | entity_type | 0.0125 | 0.0025 |
| random_forest_full_balanced | previous_reported_funding | 0.0112 | 0.0019 |
| decision_tree_full_balanced | industry | 0.0106 | 0.0009 |
| random_forest_full_balanced | entity_type | 0.0102 | 0.0015 |
| decision_tree_full_balanced | related_person_count | 0.0091 | 0.0043 |
| random_forest_full_balanced | days_since_first_observed_round | 0.0088 | 0.0018 |
| decision_tree_full_balanced | incorporation_jurisdiction | 0.0086 | 0.0012 |
| xgboost_full_standard | days_since_first_observed_round | 0.0082 | 0.0005 |
| xgboost_full_standard | previous_average_round_amount | 0.0081 | 0.0010 |
| random_forest_full_balanced | industry | 0.0050 | 0.0007 |
| random_forest_full_balanced | previous_average_round_amount | 0.0049 | 0.0019 |

For the financing and issuer fields of interest, groupwise mean AP losses are:

| source_feature | decision_tree_full_balanced | random_forest_full_balanced | xgboost_full_standard |
| --- | --- | --- | --- |
| previous_round_count | 0.0588 | 0.0235 | 0.0621 |
| has_previous_funding | 0.0000 | 0.0042 | 0.0000 |
| previous_reported_funding | 0.1607 | 0.0112 | 0.0154 |
| days_since_last_round | 0.0327 | 0.0268 | 0.0260 |
| company_age | 0.0014 | 0.0006 | 0.0000 |
| amount_sold | 0.0050 | -0.0020 | 0.0025 |
| investor_count | -0.0000 | 0.0001 | 0.0019 |
| director_count | 0.0005 | 0.0014 | 0.0023 |
| industry | 0.0106 | 0.0050 | 0.0171 |

## 11. Probability Calibration

| model | positive_rate | mean_probability | brier | log_loss |
| --- | --- | --- | --- | --- |
| dummy_prior | 0.2364 | 0.2623 | 0.1812 | 0.5487 |
| full_standard | 0.2364 | 0.2252 | 0.1484 | 0.4508 |
| decision_tree_full_balanced | 0.2364 | 0.4185 | 0.1930 | 0.5756 |
| random_forest_full_balanced | 0.2364 | 0.4226 | 0.1868 | 0.5373 |
| xgboost_full_standard | 0.2364 | 0.2449 | 0.1446 | 0.4353 |

Probability bins are approximately deciles subject to score ties. The prior dummy uses train prevalence. Balanced scores reflect altered training weights, so they can depart from the observed validation filing rate. The calibration table contains bin counts, score ranges and observed outcomes. No probability recalibration was fitted.

## 12. Threshold Analysis

The primary cutoff remains 0.5. The threshold sweeps report recall, precision, F1, specificity, balanced accuracy and error counts. The comparison below finds the attainable recall closest to 0.5. Exact matching may be unavailable with tied scores. These points use validation labels and are descriptive.

| model | threshold | recall | precision | fp | fn |
| --- | --- | --- | --- | --- | --- |
| decision_tree_full_standard | 0.3916 | 0.5615 | 0.4371 | 3900 | 2365 |
| decision_tree_full_balanced | 0.6338 | 0.4378 | 0.4765 | 2594 | 3032 |
| random_forest_full_standard | 0.3732 | 0.5001 | 0.4679 | 3067 | 2696 |
| random_forest_full_balanced | 0.6118 | 0.5001 | 0.4710 | 3029 | 2696 |
| xgboost_full_standard | 0.3763 | 0.5001 | 0.4836 | 2880 | 2696 |
| xgboost_full_balanced | 0.6221 | 0.5001 | 0.4820 | 2898 | 2696 |

## 13. Generalization and Subgroup Analysis

The table shows xgboost_full_standard by year, train issuer overlap, funding history and sufficiently represented industry. Issuers absent from train can still have pre-filing history. In 2020 and 2021 the AP is 0.5777 and 0.4895. Class prevalence changes from 26.29% to 21.64%. Compare ranking and prevalence jointly.

| segment | group | n | positive_rate | roc_auc | average_precision | brier |
| --- | --- | --- | --- | --- | --- | --- |
| issuer_overlap | Seen in train | 3424 | 0.4001 | 0.7075 | 0.6535 | 0.2057 |
| issuer_overlap | Absent from train | 19387 | 0.2075 | 0.7963 | 0.4785 | 0.1338 |
| history | Prior observed funding | 7719 | 0.4081 | 0.6797 | 0.6196 | 0.2160 |
| history | No prior observed funding | 15092 | 0.1486 | 0.8001 | 0.3427 | 0.1081 |
| year | 2020 | 9824 | 0.2629 | 0.8014 | 0.5777 | 0.1504 |
| year | 2021 | 12987 | 0.2164 | 0.7806 | 0.4895 | 0.1402 |
| industry | Other Technology | 5377 | 0.3314 | 0.6306 | 0.4662 | 0.2101 |
| industry | Other | 5188 | 0.3196 | 0.7397 | 0.5772 | 0.1825 |
| industry | Commercial | 2147 | 0.0205 | 0.6923 | 0.1281 | 0.0190 |
| industry | Residential | 1453 | 0.0275 | 0.7044 | 0.1175 | 0.0258 |
| industry | Other Health Care | 1357 | 0.2727 | 0.6543 | 0.4133 | 0.1881 |
| industry | Other Real Estate | 1331 | 0.0338 | 0.7992 | 0.3391 | 0.0270 |
| industry | Biotechnology | 1112 | 0.3354 | 0.6266 | 0.4925 | 0.2126 |
| industry | REITS and Finance | 882 | 0.0272 | 0.9344 | 0.4840 | 0.0188 |
| industry | Investing | 739 | 0.1543 | 0.8892 | 0.7596 | 0.0684 |
| industry | Manufacturing | 373 | 0.2922 | 0.7108 | 0.5632 | 0.1769 |
| industry | Retailing | 353 | 0.2946 | 0.6666 | 0.4376 | 0.1940 |
| industry | Pharmaceuticals | 337 | 0.3234 | 0.7036 | 0.5633 | 0.1940 |
| industry | Other Banking and Financial Services | 319 | 0.3103 | 0.7171 | 0.5301 | 0.1869 |

## 14. Statistical Uncertainty

Intervals use 300 paired issuer-level bootstrap replicates with fixed seed 42. The resampling unit is CIK, with all its validation records retained together. These intervals condition on fitted and selected models and do not incorporate time-wide shocks or model-refitting uncertainty. They describe the shared validation set after the family leaders were identified.

| model_or_contrast | metric | issuers | replicates | ci_lower | ci_upper |
| --- | --- | --- | --- | --- | --- |
| decision_tree_full_balanced minus full_standard | roc_auc | 19833 | 300 | -0.0105 | -0.0010 |
| decision_tree_full_balanced minus full_standard | average_precision | 19833 | 300 | -0.0233 | -0.0078 |
| random_forest_full_balanced minus full_standard | roc_auc | 19833 | 300 | 0.0051 | 0.0125 |
| random_forest_full_balanced minus full_standard | average_precision | 19833 | 300 | 0.0074 | 0.0241 |
| xgboost_full_standard minus full_standard | roc_auc | 19833 | 300 | 0.0092 | 0.0162 |
| xgboost_full_standard minus full_standard | average_precision | 19833 | 300 | 0.0174 | 0.0314 |
| xgboost_full_standard_no_year minus full_standard | roc_auc | 19833 | 300 | 0.0096 | 0.0170 |
| xgboost_full_standard_no_year minus full_standard | average_precision | 19833 | 300 | 0.0195 | 0.0335 |

The following are individual model intervals, before taking paired differences.

| model_or_contrast | metric | ci_lower | ci_upper |
| --- | --- | --- | --- |
| full_standard | roc_auc | 0.7703 | 0.7848 |
| full_standard | average_precision | 0.4843 | 0.5251 |
| full_standard | f1 | 0.2867 | 0.3325 |
| full_standard | brier | 0.1453 | 0.1514 |
| decision_tree_full_balanced | roc_auc | 0.7649 | 0.7788 |
| decision_tree_full_balanced | average_precision | 0.4707 | 0.5108 |
| decision_tree_full_balanced | f1 | 0.5088 | 0.5310 |
| decision_tree_full_balanced | brier | 0.1903 | 0.1957 |
| random_forest_full_balanced | roc_auc | 0.7800 | 0.7936 |
| random_forest_full_balanced | average_precision | 0.5013 | 0.5424 |
| random_forest_full_balanced | f1 | 0.5140 | 0.5356 |
| random_forest_full_balanced | brier | 0.1846 | 0.1891 |
| xgboost_full_standard | roc_auc | 0.7832 | 0.7975 |
| xgboost_full_standard | average_precision | 0.5092 | 0.5522 |
| xgboost_full_standard | f1 | 0.3292 | 0.3741 |
| xgboost_full_standard | brier | 0.1420 | 0.1472 |
| xgboost_full_standard_no_year | roc_auc | 0.7844 | 0.7979 |
| xgboost_full_standard_no_year | average_precision | 0.5107 | 0.5545 |
| xgboost_full_standard_no_year | f1 | 0.3425 | 0.3876 |
| xgboost_full_standard_no_year | brier | 0.1420 | 0.1469 |

## 15. Computational Efficiency

| model | fit_seconds | validation_predict_seconds | artifact_bytes | trees | leaves |
| --- | --- | --- | --- | --- | --- |
| decision_tree_full_balanced | 3.1899 | 0.0106 | 21307 | 1 | 178.0000 |
| random_forest_full_balanced | 38.4827 | 0.6927 | 9181921 | 300 | 168944.0000 |
| xgboost_full_standard | 8.2547 | 0.0906 | 271050 | 400 | 8527.0000 |

Fit timings are classifier-only wall seconds. Prediction timings are the median of three warmed validation passes on the transformed representation. Artifact size includes the fitted preprocessor and classifier and uses compressed serialization. Times depend on CPU and process load. Existing logistic fits are referenced without retroactively assigning unmeasured training times.

## 16. Financial Interpretation

The largest leaves of the leading standalone tree illustrate the combinations of financing history, amounts, timing and issuer attributes associated with its fitted score. The score reflects its weighting scheme. Encoded thresholds are on the tree preprocessing scale. A split near 0.5 for a binary variable separates presence from absence. A prior-round count split below one separates issuers with no observed earlier operations. The paths are conditional descriptions of filing behavior.

- 10,870 train rows, fitted score 7.8%. previous reported funding <= 276.5 and entity type corporation <= 0.5 and industry other technology <= 0.5 and company age in years <= 1.5 and incorporation age category overfiveyears <= 0.5 and industry other <= 0.5 and industry biotechnology <= 0.5 and industry other health care <= 0.5.
- 4,321 train rows, fitted score 63.2%. previous reported funding <= 276.5 and entity type corporation > 0.5 and amount sold at filing in USD > 3.1728e+05 and incorporation age category withinfiveyears > 0.5 and minimum investment <= 53684 and funding completion rate > 0.43624 and funding completion rate unknown <= 0.5 and company age in years <= 2.5.
- 2,409 train rows, fitted score 67.2%. previous reported funding > 276.5 and days since the last observed round > 457.5 and days since the last observed round <= 749.5 and related person count > 3.5 and offering amount in USD <= 3.8875e+07 and state or country mn <= 0.5 and incorporation jurisdiction british columbia, canada <= 0.5 and state or country tn <= 0.5.

## 17. Limitations

This is an observational target defined by eligible filings. Strong histories may reflect recurrence in filing behavior, reporting coverage and issuer composition. Temporal validation spans two years. Training-to-validation gaps are compatible with overfitting and distribution change, and neither source is isolated here. Matched operating points and family leader intervals are exploratory. The final holdout remains sealed.

## 18. Recommendations for Hyperparameter Optimization

Carry the AP-leading nonlinear candidate, Full Standard Logistic Regression and the best probability candidate into purged forward validation. Compare shallow or more regularized variants using AP and Brier, and retain the history ablation. Set any class weight or operational threshold using only earlier splits, with a separate forward calibration window. Examine grouped feature attribution before final feature selection.

## 19. Conclusion

xgboost_full_standard leads the primary nonlinear experiments in validation AP. Its AP gain over the logistic reference is +0.0242. The leading nonlinear model is worth carrying forward for ranking, given the positive paired validation contrast. It also improves the observed Brier score. The 2024 reserve remains necessary for an independent comparison of the final specification.

- [All model metrics and baseline gains](tables/model_comparison.csv)
- [Train metrics](tables/train_metrics.csv)
- [Paired ablations](tables/ablation_results.csv)
- [Uncertainty intervals](tables/confidence_intervals.csv)
- [Calibration bins](tables/calibration_results.csv)
- [ROC curves](figures/global_roc.png)
- [Precision–recall curves](figures/global_precision_recall.png)
- [Decision tree](figures/decision_tree.png)
