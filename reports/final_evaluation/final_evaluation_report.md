# Final Test Evaluation

Predicting Subsequent Equity Funding Using Machine Learning and SEC Form D Data

## 1. Introduction

This retrospective temporal holdout evaluates screening of SEC Form D equity filings with a 24-calendar-month follow-up.

## 2. Research Question

Can filing-time financial, structural and observed funding-history characteristics predict a qualifying subsequent equity filing within 24 months?

## 3. Final Evaluation Objectives

Average precision (AP), defined as the recall-weighted step average used by scikit-learn, was the primary endpoint. Secondary endpoints cover discrimination, probability quality, decision rules, uncertainty and review capacity.

## 4. Frozen Model Integrity

The two manifests and all pinned SHA-256 digests matched. Saved fitted pipelines reproduced the five validation probability series. L1 and Top-20 retained original scores, standard class weighting, exact manifest thresholds, 246 and 205 encoded columns and 179 and 160 trees. The source and five models were reverified after evaluation. Historical baseline validation predictions and the advanced run signature corroborated provenance. The logistic bundle digest was recorded at the evaluation lock. The score archive SHA-256 is `aeb6a1a77a5b7dc2c36d04dcb95daaf79e290fe782e94cbf2b1f6b1f153fe94b`.

## 5. Temporal Evaluation Protocol

The cohort sizes were 47,935 train, 21,325 purge, 22,811 validation, 22,225 purge and 7,006 test. Calendar follow-up in 67 consecutive local SEC quarters extends through 2026-09-29, covering the latest test maturity date, 2026-09-27. Feature-only historical replay matched the stored histories, including replays truncated at each test quarter. Development labels matured by 2023-12-30. The recorded freeze dates to 2026-12-01T10:32:59+01:00, after the test filings. Predictions and methods were locked before joining the individual outcomes in this final evaluation. Earlier EDA used aggregate dataset summaries. This is a retrospective holdout of a later filing cohort.

## 6. Test Dataset Characteristics

| Period | Filings | Issuers | Positives | Negatives | Prevalence | Negative Positive Ratio | Seen In Train | Observed History |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 47935 | 36213 | 12572 | 35363 | 0.2623 | 2.8128 | 1.0000 | 0.3385 |
| validation | 22811 | 19833 | 5393 | 17418 | 0.2364 | 3.2297 | 0.1501 | 0.3384 |
| test | 7006 | 6719 | 1346 | 5660 | 0.1921 | 4.2051 | 0.0769 | 0.3356 |

The [distribution tables](tables/dataset_distribution.csv) cover months, quarters, sectors and entity types. Filings, issuers and economic rounds are distinct units.

## 7. Baseline Comparison

| Model | Average Precision | Roc Auc | Brier | Log Loss | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost L1 | 0.5421 | 0.8132 | 0.1234 | 0.3855 | 0.6631 | 0.3217 | 0.4332 |
| XGBoost Top-20 | 0.5427 | 0.8142 | 0.1233 | 0.3865 | 0.6787 | 0.3076 | 0.4233 |
| XGBoost Full | 0.5421 | 0.8132 | 0.1233 | 0.3851 | 0.6600 | 0.3172 | 0.4285 |
| Logistic Full | 0.5152 | 0.7914 | 0.1242 | 0.3935 | 0.7063 | 0.2162 | 0.3311 |
| Dummy Prior | 0.1921 | 0.5000 | 0.1601 | 0.5029 | 0.0000 | 0.0000 | 0.0000 |

## 8. Final Discrimination Performance

L1 achieved AP 0.5421 and ROC AUC 0.8132. L1 minus dummy AP was +0.3500 (95% interval +0.3187 to +0.3793). L1 minus logistic AP was +0.0269 (95% interval +0.0131 to +0.0410). The paired interval supports higher AP for L1. L1 minus full XGBoost AP was +0.0000 (95% interval -0.0072 to +0.0071). The paired interval includes zero and leaves the direction uncertain.

## 9. Probability Calibration Performance

L1 mean probability was 24.19% versus 19.21% observed, with 10-bin fixed ECE 0.0519, MCE 0.1119, calibration intercept -0.287 and slope 1.124. Brier skill relative to training-prior dummy was 0.229. Use the reliability curve and bin sensitivity when interpreting score levels. The constant dummy has unidentified intercept and slope in the two-parameter diagnostic.

## 10. Classification Performance

| Model | Rule | Threshold | Precision | Recall | F1 | Tp | Tn | Fp | Fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost L1 | default | 0.5000 | 0.6631 | 0.3217 | 0.4332 | 433 | 5440 | 220 | 913 |
| XGBoost L1 | f1 | 0.3028 | 0.3623 | 0.7348 | 0.4853 | 989 | 3919 | 1741 | 357 |
| XGBoost L1 | recall_0.7 | 0.3199 | 0.3768 | 0.6917 | 0.4878 | 931 | 4120 | 1540 | 415 |
| XGBoost Top-20 | default | 0.5000 | 0.6787 | 0.3076 | 0.4233 | 414 | 5464 | 196 | 932 |
| XGBoost Top-20 | f1 | 0.2912 | 0.3510 | 0.7831 | 0.4847 | 1054 | 3711 | 1949 | 292 |
| XGBoost Top-20 | recall_0.7 | 0.3232 | 0.3780 | 0.7058 | 0.4924 | 950 | 4097 | 1563 | 396 |
| XGBoost Full | default | 0.5000 | 0.6600 | 0.3172 | 0.4285 | 427 | 5440 | 220 | 919 |
| Logistic Full | default | 0.5000 | 0.7063 | 0.2162 | 0.3311 | 291 | 5539 | 121 | 1055 |
| Dummy Prior | default | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0 | 5660 | 0 | 1346 |

Precision is reported as zero by software for a model issuing zero positive predictions, with its undefined status retained in the table.

## 11. Validation versus Test Comparison

| Metric | Validation | Test | Difference | Relative Difference |
| --- | --- | --- | --- | --- |
| average_precision | 0.5321 | 0.5421 | 0.0100 | 0.0187 |
| ap_over_prevalence | 2.2508 | 2.8218 | 0.5709 | 0.2537 |
| roc_auc | 0.7918 | 0.8132 | 0.0214 | 0.0271 |
| brier | 0.1445 | 0.1234 | -0.0211 | -0.1460 |
| log_loss | 0.4350 | 0.3855 | -0.0495 | -0.1139 |
| precision | 0.4165 | 0.3623 | -0.0542 | -0.1301 |
| recall | 0.7419 | 0.7348 | -0.0071 | -0.0096 |
| f1 | 0.5335 | 0.4853 | -0.0482 | -0.0903 |

AP depends on prevalence. Compare the rate-adjusted AP ratio with ROC AUC and probability metrics before attributing changes to model ranking or generalization. Period changes alone cannot identify overfitting.

## 12. Statistical Uncertainty

Intervals are percentile intervals from 1,000 paired CIK-cluster draws with common random weights across models. Model settings and thresholds were fixed. Model-specific F1 thresholds compare complete decision rules, including their thresholds. Repeated issuers motivate cluster resampling. Shared calendar shocks, only three test quarters and unadjusted multiple comparisons limit inference. An interval crossing zero leaves equivalence unresolved.

| Model | Reference | Difference | Ci Lower | Ci Upper |
| --- | --- | --- | --- | --- |
| l1_selected | dummy_prior | 0.3500 | 0.3187 | 0.3793 |
| l1_selected | full_standard | 0.0269 | 0.0131 | 0.0410 |
| l1_selected | xgboost_full_standard_no_year | 0.0000 | -0.0072 | 0.0071 |
| l1_selected | top_20 | -0.0005 | -0.0057 | 0.0051 |
| top_20 | full_standard | 0.0275 | 0.0140 | 0.0416 |

## 13. Data Drift Assessment

Reference numeric bins use train quantiles and missingness is an explicit bin. Unseen categories are pooled and tracked. PSI uses a small probability floor, JS uses base 2, and Wasserstein uses the recorded feature units. Changes in covariates and outcome prevalence are descriptive. Establishing a shift in the predictive relationship would require stronger evidence.

| Feature | Psi | Js Divergence | Wasserstein | Train Missing | Period Missing | Unseen Rate |
| --- | --- | --- | --- | --- | --- | --- |
| filing_year | 26.0230 | 0.9999 | 8.9322 | 0.0000 | 0.0000 | — |
| filing_month | 2.9777 | 0.1416 | 1.6008 | 0.0000 | 0.0000 | — |
| state_or_country | 0.1526 | 0.0237 | — | 0.0000 | 0.0000 | 0.0013 |
| incorporation_jurisdiction | 0.1311 | 0.0203 | — | 0.0002 | 0.0001 | 0.0006 |
| industry | 0.0952 | 0.0163 | — | 0.0000 | 0.0000 | 0.0000 |

## 14. Quarterly Generalization

| Group | Filings | Issuers | Positives | Prevalence | Average Precision | Roc Auc | Brier | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2024Q1 | 2432 | 2393 | 450 | 0.1850 | 0.5642 | 0.8298 | 0.1163 | 0.3736 | 0.7356 | 0.4955 |
| 2024Q2 | 2355 | 2326 | 466 | 0.1979 | 0.5268 | 0.7927 | 0.1306 | 0.3485 | 0.7210 | 0.4699 |
| 2024Q3 | 2219 | 2187 | 430 | 0.1938 | 0.5396 | 0.8167 | 0.1235 | 0.3659 | 0.7488 | 0.4916 |

## 15. Subgroup Performance

| Dimension | Group | Filings | Issuers | Positives | Prevalence | Average Precision | Roc Auc | Brier | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| issuer | Seen in train | 539 | 478 | 242 | 0.4490 | 0.7449 | 0.7731 | 0.1917 | 0.5520 | 0.8554 | 0.6710 |
| issuer | Absent from train | 6467 | 6241 | 1104 | 0.1707 | 0.4858 | 0.8051 | 0.1177 | 0.3321 | 0.7083 | 0.4522 |
| history | Observed | 2351 | 2152 | 876 | 0.3726 | 0.6502 | 0.7308 | 0.1971 | 0.4408 | 0.8550 | 0.5817 |
| history | None observed | 4655 | 4655 | 470 | 0.1010 | 0.2529 | 0.7881 | 0.0862 | 0.2328 | 0.5106 | 0.3198 |

Additional sectors and entity types are in [subgroup performance](tables/subgroup_performance.csv). Metrics are suppressed when there are fewer than 150 filings or 15 observations of either class.

## 16. Financial Decision Analysis

Costs are in hypothetical units with false positives costing 1. The theoretical rules assume sufficiently calibrated probabilities and constant costs. Costs do not measure observed profits or losses. The table shows prespecified scenarios.

| Fn Fp Ratio | Model | Rule | Fp | Fn | Cost Per Filing |
| --- | --- | --- | --- | --- | --- |
| 1 | l1_selected | f1 | 1741 | 357 | 0.2995 |
| 1 | l1_selected | theoretical | 220 | 913 | 0.1617 |
| 1 | all_negative | trivial | 0 | 1346 | 0.1921 |
| 1 | all_positive | trivial | 5660 | 0 | 0.8079 |
| 2 | l1_selected | f1 | 1741 | 357 | 0.3504 |
| 2 | l1_selected | theoretical | 1380 | 458 | 0.3277 |
| 2 | all_negative | trivial | 0 | 1346 | 0.3842 |
| 2 | all_positive | trivial | 5660 | 0 | 0.8079 |
| 5 | l1_selected | f1 | 1741 | 357 | 0.5033 |
| 5 | l1_selected | theoretical | 2816 | 95 | 0.4697 |
| 5 | all_negative | trivial | 0 | 1346 | 0.9606 |
| 5 | all_positive | trivial | 5660 | 0 | 0.8079 |
| 10 | l1_selected | f1 | 1741 | 357 | 0.7581 |
| 10 | l1_selected | theoretical | 3329 | 45 | 0.5394 |
| 10 | all_negative | trivial | 0 | 1346 | 1.9212 |
| 10 | all_positive | trivial | 5660 | 0 | 0.8079 |

## 17. Precision@K and Lift Analysis

| Budget | Filings | Unique Issuers | Detected | False Alerts | Precision At K | Recall At K | Lift |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0100 | 71 | 36 | 63 | 8 | 0.8873 | 0.0468 | 4.6186 |
| 0.0500 | 351 | 249 | 266 | 85 | 0.7578 | 0.1976 | 3.9446 |
| 0.1000 | 701 | 562 | 455 | 246 | 0.6491 | 0.3380 | 3.3785 |
| 0.2000 | 1402 | 1230 | 684 | 718 | 0.4879 | 0.5082 | 2.5394 |
| 0.3000 | 2102 | 1909 | 851 | 1251 | 0.4049 | 0.6322 | 2.1073 |

Ranking is by score, then accession for ties. Capacity is rounded upward, as in validation. The retrospective queue may include multiple filings for an issuer. A live queue would need prospective evaluation with time-local capacity.

## 18. Error Analysis

At the L1 F1 rule, 64.4% of false negatives lacked observed history in 2024 versus 69.7% in validation. False positives indicate that no subsequent qualifying filing was observed. The complete error profiles include amounts, age, sector, entity type and both models. Near-threshold means within 0.02. High-confidence errors are FP with score at least 0.8 or FN with score at most 0.1.

| Period | Outcome | N | No History Fraction | Median Amount Sold | Median Offering Amount | Near Threshold Fraction | High Confidence Error Fraction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| validation | TP | 4001 | 0.3182 | 2687050.0000 | 3844217.0000 | 0.0685 | — |
| validation | TN | 11812 | 0.8811 | 1500000.0000 | 3000000.0000 | 0.0508 | — |
| validation | FP | 5606 | 0.4356 | 3926174.0000 | 5000000.0000 | 0.1095 | 0.0061 |
| validation | FN | 1392 | 0.6968 | 1687496.5000 | 3500000.0000 | 0.1523 | 0.1430 |
| test | TP | 989 | 0.2427 | 1999999.0000 | 3093968.0000 | 0.0698 | — |
| test | TN | 3919 | 0.8660 | 1250000.0000 | 3000000.0000 | 0.0536 | — |
| test | FP | 1741 | 0.4543 | 3999997.0000 | 5000000.0000 | 0.1361 | 0.0086 |
| test | FN | 357 | 0.6443 | 1492103.0000 | 3864618.5000 | 0.1625 | 0.1513 |

## 19. SHAP Stability

TreeExplainer used tree-path-dependent raw log-odds on the saved dense float32 design. Encoded contributions sum to the margin and sigmoid reconstruction was checked against locked probabilities. Grouped contributions are summed within each group before computing mean absolute importance. Attribution describes the fitted models.

| Model | Granularity | Spearman |
| --- | --- | --- |
| XGBoost L1 | source_group | 0.9981 |
| XGBoost L1 | financial_block | 1.0000 |
| XGBoost Top-20 | source_group | 0.9965 |
| XGBoost Top-20 | financial_block | 1.0000 |

| Model | Feature | Rank Validation | Rank Test | Share Validation | Share Test |
| --- | --- | --- | --- | --- | --- |
| XGBoost L1 | Company and sector | 1 | 1 | 0.3959 | 0.3858 |
| XGBoost L1 | Historical funding | 2 | 2 | 0.3276 | 0.3340 |
| XGBoost Top-20 | Company and sector | 1 | 1 | 0.4080 | 0.3988 |
| XGBoost Top-20 | Historical funding | 2 | 2 | 0.3477 | 0.3530 |

## 20. Primary versus Compact Model

Top-20 achieved AP 0.5427, compared with 0.5421 for L1. L1 minus Top-20 was -0.0005 (95% interval -0.0057 to +0.0051). The paired interval includes zero and leaves the direction uncertain. Probability Pearson correlation was 0.9909 and agreement at the two F1 rules was 94.02%. Timings are single-batch wall-clock measurements on this machine.

| Model | Source Groups | Encoded | Trees | Leaves | Bytes | Transform Seconds | Inference Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost L1 | 39.0000 | 246 | 179.0000 | 2514.0000 | 95149 | 0.2926 | 0.0228 |
| XGBoost Top-20 | 20.0000 | 205 | 160.0000 | 3651.0000 | 127099 | 0.2790 | 0.0161 |

## 21. Financial Interpretation

The top 1% contained 63 positive filings among 71 reviews, at 4.62 times the cohort prevalence. The F1 rule reached 73.5% recall with 36.2% precision. Review capacity, missed-case tolerance and probability reliability determine suitability.

## 22. Research Question Answer

The holdout supplies evidence of predictive ranking when its primary contrast clears zero. The observed L1-to-dummy AP difference was +0.3500 (95% interval +0.3187 to +0.3793). The observed L1-to-logistic difference was +0.0269 (95% interval +0.0131 to +0.0410). Funding history and structural contributions can be evaluated directly in the SHAP and subgroup tables. The weakest L1 recall among the eligible issuer and history groups was None observed (51.1%).

## 23. Limitations

This is a specific SEC regulatory population. A reported filing is a proxy for a financing, one economic event may span filings, and earlier financing history may be incomplete. Issuers can recur across periods. The 24-month horizon, the long training gap and three 2024 quarters constrain generalization. Costs are hypothetical. SHAP is descriptive and associations do not establish causality. Development outcomes matured before 2024 while the documented selection occurred retrospectively.

## 24. Future Research

Evaluate a prospective time-local review queue, quantify realized review costs, validate on additional mature cohorts, and test generalization to issuers with little observed history.

## 25. Conclusion

L1 delivered AP 0.5421, ROC AUC 0.8132 and a top-decile lift of 3.38. The holdout quantifies its usefulness for regulatory-filing triage and leaves deployment and probability-based financial decisions to prospective assessment. Main report and presentation figures are the precision–recall curve, paired AP intervals, reliability diagram, capacity trade-off and SHAP stability.
