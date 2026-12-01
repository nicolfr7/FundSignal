# Model explainability for subsequent SEC Form D funding

## 1. Introduction

The outcome is an observable eligible Form D financing filing within 24 months. It does not cover every economic financing.

## 2. Model Explainability Objectives

We explain the frozen score, its financial components and its classification at the saved threshold.
Predictive association connects observations to outcomes. Attribution describes the fitted model's
score. Economic interpretation contextualizes those patterns. Causal claims require separate identification.

## 3. Frozen Model Integrity

Both manifests and every pinned input matched their SHA-256 digest. The bundle settings, source groups,
hyperparameters and exact thresholds were checked. Full validation scores reproduced the preceding stages.
All transformations used existing fitted preprocessing and XGBoost objects. No final-reserve scores or labels were loaded.

| split | rows | first_date | last_date | last_deadline |
| --- | --- | --- | --- | --- |
| train | 47935 | 2013-01-02 00:00:00 | 2017-12-29 00:00:00 | 2019-12-29 00:00:00 |
| purge_before_validation | 21325 | 2018-01-02 00:00:00 | 2019-12-31 00:00:00 | 2021-12-31 00:00:00 |
| validation | 22811 | 2020-01-02 00:00:00 | 2021-12-30 00:00:00 | 2023-12-30 00:00:00 |
| purge_before_test | 22225 | 2022-01-03 00:00:00 | 2023-12-29 00:00:00 | 2025-12-29 00:00:00 |
| test | 7006 | 2024-01-02 00:00:00 | 2024-09-27 00:00:00 | 2026-09-27 00:00:00 |

## 4. SHAP Theoretical Background

TreeSHAP decomposes a model margin into a reference and additive feature contributions. A contribution
has log-odds units. A change in the margin maps nonlinearly to probabilities and has no constant
percentage-point interpretation. [TreeExplainer documentation](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)

## 5. TreeSHAP Methodology

Primary analysis covers all 22,811 validation filings for both models. It uses raw output,
tree-path-dependent weighting and the original dense float32 inputs. Training path counts provide
the reference for the primary explainer, without a separate background dataset. The audit checks
reconstructed margins and sigmoid probabilities. Numerical errors are exported at full precision.

| recipe | rows | encoded | values | expected_margin | seconds | shap_version | xgboost_version |
| --- | --- | --- | --- | --- | --- | --- | --- |
| top_20 | 22811 | 205 | 4676255 | -1.0377 | 2.8540 | 0.54.1 | 3.4.1 |
| l1_selected | 22811 | 246 | 5611506 | -1.0475 | 2.2224 | 0.54.1 | 3.4.1 |

The beeswarm uses a fixed random visual subset. The interventional sensitivity analysis uses
128 validation filings and 64 training background filings drawn with fixed seeds.
Spearman agreement in grouped absolute importance on the same validation subset is l1_selected rho=0.993; top_20 rho=0.988.
The attributions can vary with assumptions about feature dependence.

## 6. Global Feature Importance

The encoded table includes signed and absolute means, standard deviations, absolute medians,
positive and negative fractions, and ranks. Categorical and missingness columns can have different roles.
The L1 comparisons to earlier diagnostics are group_gain rho=0.863 (n=39), total_gain rho=0.962 (n=39), ap_loss rho=0.566 (n=22), rank_top_k rho=0.934 (n=39), consensus_rank rho=0.944 (n=39). Earlier permutation values apply
to joint blocks where available. Comparisons in the rank plot use only shared fields. Native gain
summarizes split choices, while SHAP averages local contributions and permutation measures score
sensitivity to disrupted inputs under the earlier evaluation design.

## 7. Grouped Feature Explainability

Encoded columns belong to one group each. Signed values are summed before taking absolute means.
The table also reports sums of columnwise absolute means, which ignore cancellation. Source counts
are 39 and 20. Auxiliary indicators are accounted for separately. The source group of prior round
count includes the prior-funding indicator.

| rank | feature | mean_abs | mean_signed |
| --- | --- | --- | --- |
| 1 | entity_type | 0.3918 | -0.1110 |
| 2 | industry | 0.3116 | -0.1770 |
| 3 | previous_reported_funding | 0.2636 | -0.0701 |
| 4 | director_count | 0.1312 | -0.0402 |
| 5 | previous_round_count | 0.1302 | -0.0374 |
| 6 | previous_average_round_amount | 0.1251 | -0.0344 |
| 7 | days_since_last_round | 0.1074 | 0.0227 |
| 8 | days_since_first_observed_round | 0.0957 | -0.0442 |
| 9 | company_age | 0.0626 | 0.0010 |
| 10 | investor_count | 0.0611 | -0.0172 |
| 11 | funding_completion_rate | 0.0595 | 0.0044 |
| 12 | incorporation_jurisdiction | 0.0521 | -0.0025 |
| 13 | amount_sold | 0.0478 | 0.0043 |
| 14 | executive_count | 0.0414 | -0.0120 |
| 15 | minimum_investment | 0.0385 | 0.0003 |
| 16 | average_investment | 0.0382 | -0.0041 |
| 17 | previous_single_round_amount | 0.0363 | -0.0177 |
| 18 | related_person_count | 0.0350 | -0.0127 |
| 19 | offering_amount | 0.0334 | -0.0085 |
| 20 | state_or_country | 0.0266 | -0.0003 |

| rank | feature | mean_abs | mean_signed |
| --- | --- | --- | --- |
| 1 | entity_type | 0.3956 | -0.1113 |
| 2 | industry | 0.2626 | -0.1379 |
| 3 | previous_average_round_amount | 0.1997 | -0.0575 |
| 4 | previous_round_count | 0.1491 | -0.0492 |
| 5 | director_count | 0.1450 | -0.0550 |
| 6 | previous_reported_funding | 0.1360 | -0.0402 |
| 7 | days_since_first_observed_round | 0.1182 | -0.0429 |
| 8 | days_since_last_round | 0.1168 | 0.0309 |
| 9 | company_age | 0.0641 | 0.0050 |
| 10 | investor_count | 0.0537 | -0.0162 |

## 8. Financial Feature Block Analysis

Company and sector leads on both models. Historical funding contributes 32.8%
of summed block importance for L1 and 34.8% for Top-20. These are
shares of mean absolute block contributions and do not estimate explained variance.

| recipe | feature | mean_abs | mean_signed | normalized_share |
| --- | --- | --- | --- | --- |
| top_20 | Company and sector | 0.6412 | -0.2442 | 0.4080 |
| top_20 | Historical funding | 0.5466 | -0.1588 | 0.3477 |
| top_20 | Governance | 0.1584 | -0.0666 | 0.1008 |
| top_20 | Current financing | 0.1124 | -0.0013 | 0.0715 |
| top_20 | Investors | 0.0537 | -0.0162 | 0.0341 |
| top_20 | Geography | 0.0467 | 0.0003 | 0.0297 |
| top_20 | Timing | 0.0128 | -0.0016 | 0.0082 |
| top_20 | Data quality | 0.0000 | 0.0000 | 0.0000 |
| l1_selected | Company and sector | 0.6919 | -0.2823 | 0.3959 |
| l1_selected | Historical funding | 0.5725 | -0.1823 | 0.3276 |
| l1_selected | Governance | 0.1651 | -0.0656 | 0.0945 |
| l1_selected | Current financing | 0.1343 | -0.0016 | 0.0768 |
| l1_selected | Investors | 0.0698 | -0.0191 | 0.0399 |
| l1_selected | Geography | 0.0634 | -0.0028 | 0.0363 |
| l1_selected | Offering structure and costs | 0.0358 | -0.0114 | 0.0205 |
| l1_selected | Timing | 0.0151 | -0.0005 | 0.0086 |
| l1_selected | Data quality | 0.0000 | 0.0000 | 0.0000 |

## 9. Historical Funding Characteristics

Previous funding amount, count and recency describe repeat filing activity observable as of the
anchor. The same issuer may file more than once. A zero cumulative observed amount and a missing
recency field have different meanings. The separate bins report that distinction.

| bin | n | mean_signed |
| --- | --- | --- |
| 1 to 113 | 968 | 0.3179 |
| 114 to 237 | 972 | 0.2330 |
| 238 to 349 | 970 | 0.1381 |
| 350 to 461 | 956 | 0.0500 |
| 462 to 617 | 962 | -0.1102 |
| 618 to 834 | 961 | -0.2103 |
| 835 to 1.25e+03 | 966 | -0.2951 |
| 1.26e+03 to 4.28e+03 | 964 | -0.3801 |
| [missing] | 15092 | 0.0505 |

## 10. Current Funding Characteristics

Reported amounts sold, offering size and investor counts characterize the current disclosed transaction.
For L1, the amount-sold contribution is negative at the smallest range, positive in intermediate
ranges and negative in the top range. It is not a linear relationship.

| bin | n | mean_signed |
| --- | --- | --- |
| 1 to 1.25e+05 | 3189 | -0.1044 |
| 1.25e+05 to 4.61e+05 | 2514 | -0.0048 |
| 4.62e+05 to 1.06e+06 | 2851 | 0.0306 |
| 1.06e+06 to 2.15e+06 | 2852 | 0.0389 |
| 2.15e+06 to 4.05e+06 | 2851 | 0.0349 |
| 4.05e+06 to 7.61e+06 | 2851 | 0.0377 |
| 7.61e+06 to 1.83e+07 | 2851 | 0.0366 |
| 1.83e+07 to 2.23e+09 | 2852 | -0.0236 |

## 11. Nonlinear Feature Relationships

Public plots show binned medians and interquartile ranges on original units, with minimum support
of 30 per displayed bin. Monetary axes use a symmetric logarithmic display. Dependence tables
include separate zero and missing groups. Company age, completion, offering size, minimum
investment and investment per investor are available alongside the funding-history diagnostics.
Sector and legal-form plots compare populated modalities.

## 12. Feature Interactions

Exact path-dependent TreeSHAP interactions use 128 randomly selected validation
rows per model. The symmetric off-diagonal terms are summed across groups and doubled to report
the combined pair contribution. Tensor row sums reproduced main SHAP values. These small-sample
pair rankings describe interactions in the model and are sensitive to sample composition.

| recipe | left | right | mean_abs | mean_signed |
| --- | --- | --- | --- | --- |
| l1_selected | previous_reported_funding | entity_type | 0.1053 | -0.0371 |
| l1_selected | industry | entity_type | 0.0932 | -0.0565 |
| top_20 | previous_average_round_amount | entity_type | 0.0786 | -0.0293 |
| top_20 | company_age | entity_type | 0.0738 | -0.0267 |
| l1_selected | previous_reported_funding | days_since_last_round | 0.0720 | -0.0481 |
| top_20 | industry | entity_type | 0.0709 | -0.0372 |
| top_20 | previous_average_round_amount | days_since_last_round | 0.0679 | -0.0434 |
| l1_selected | company_age | entity_type | 0.0575 | -0.0207 |
| top_20 | previous_round_count | days_since_last_round | 0.0518 | -0.0190 |
| l1_selected | previous_average_round_amount | entity_type | 0.0476 | -0.0170 |

## 13. Local Prediction Explanations

For each model, a fixed seed draws two examples without replacement within each of
TP, TN, FP and FN. Two unselected closest-to-cutoff rows are added. One row each is drawn from
zero history and the upper tail of historical activity. Private waterfall diagrams trace group
contributions to the raw margin. Private case records carry the sigmoid probability, the threshold,
the logit of the threshold, the financial inputs and the actual outcome. Exact individual scores,
identifiers and case files stay outside tracked reports. Only aggregate explanations are published.

## 14. False Positive and False Negative Analysis

| recipe | outcome | n | no_history_fraction | mean_probability | near_threshold_fraction | median_company_age | median_amount_sold | median_offering_amount | median_investor_count | median_previous_round_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top_20 | TP | 4205 | 0.3175 | 0.4670 | 0.0787 | 2.0000 | 2849999.0000 | 4000000.0000 | 8.0000 | 1.0000 |
| top_20 | TN | 11206 | 0.9117 | 0.0979 | 0.0726 | 0.0000 | 1400000.0000 | 2800000.0000 | 11.0000 | 0.0000 |
| top_20 | FP | 6212 | 0.4239 | 0.3971 | 0.1306 | 2.0000 | 4000000.0000 | 5054998.0000 | 9.0000 | 1.0000 |
| top_20 | FN | 1188 | 0.7643 | 0.1967 | 0.2264 | 1.0000 | 1357660.0000 | 3000000.0000 | 5.0000 | 0.0000 |
| l1_selected | TP | 4001 | 0.3182 | 0.4862 | 0.0852 | 2.0000 | 2687050.0000 | 3844217.0000 | 8.0000 | 1.0000 |
| l1_selected | TN | 11812 | 0.8811 | 0.1006 | 0.0640 | 0.0000 | 1500000.0000 | 3000000.0000 | 10.0000 | 0.0000 |
| l1_selected | FP | 5606 | 0.4356 | 0.4146 | 0.1443 | 2.0000 | 3926174.0000 | 5000000.0000 | 9.0000 | 1.0000 |
| l1_selected | FN | 1392 | 0.6968 | 0.2037 | 0.1904 | 1.0000 | 1687496.5000 | 3500000.0000 | 6.0000 | 0.0000 |

False positives have no future filing satisfying the label definition. They may have other financing.
Their historical activity and ticket size are descriptive profiles. False negatives often have
no observable prior financing. Error-type attribution means describe model behavior in the
selected cohorts. They do not prove why the economic outcomes occurred.

## 15. Temporal Explainability

| recipe | scope | top_k | spearman | jaccard |
| --- | --- | --- | --- | --- |
| top_20 | 2020 versus 2021 | 10 | 0.9956 | 1.0000 |
| top_20 | 2020 versus 2021 | 20 | 0.9956 | 1.0000 |
| l1_selected | 2020 versus 2021 | 10 | 0.9979 | 0.8182 |
| l1_selected | 2020 versus 2021 | 20 | 0.9979 | 1.0000 |

Both years use the same estimators and explanation rule. Yearly ranks, signed changes and sample
sizes are exported. Composition and prevalence change between years and can shift attribution distributions.

## 16. Subgroup Explainability

| subgroup | n | feature | mean_abs | mean_signed | prevalence |
| --- | --- | --- | --- | --- | --- |
| Seen issuer | 3424 | previous_reported_funding | 0.2837 | 0.2836 | 0.4001 |
| Seen issuer | 3424 | entity_type | 0.1606 | 0.0973 | 0.4001 |
| Unseen issuer | 19387 | entity_type | 0.4327 | -0.1478 | 0.2075 |
| Unseen issuer | 19387 | previous_reported_funding | 0.2600 | -0.1326 | 0.2075 |
| Observed history | 7719 | previous_reported_funding | 0.2861 | 0.2856 | 0.4081 |
| Observed history | 7719 | entity_type | 0.1649 | 0.0938 | 0.4081 |
| No observed history | 15092 | entity_type | 0.5079 | -0.2157 | 0.1486 |
| No observed history | 15092 | previous_reported_funding | 0.2520 | -0.2520 | 0.1486 |
| Low score | 4563 | entity_type | 0.6788 | -0.6697 | 0.0114 |
| Low score | 4563 | previous_reported_funding | 0.3143 | -0.3143 | 0.0114 |
| High score | 4563 | previous_reported_funding | 0.3122 | 0.2589 | 0.5108 |
| High score | 4563 | entity_type | 0.1986 | 0.1579 | 0.5108 |
| Sector: Other Technology | 5377 | entity_type | 0.2367 | 0.1815 | 0.3314 |
| Sector: Other Technology | 5377 | previous_reported_funding | 0.2133 | 0.0219 | 0.3314 |
| Sector: Other | 5188 | entity_type | 0.3138 | 0.0506 | 0.3196 |
| Sector: Other | 5188 | previous_reported_funding | 0.2574 | 0.0007 | 0.3196 |
| Sector: Commercial | 2147 | entity_type | 0.7011 | -0.6955 | 0.0205 |
| Sector: Commercial | 2147 | previous_reported_funding | 0.3135 | -0.2908 | 0.0205 |
| Sector: Residential | 1453 | entity_type | 0.6669 | -0.6499 | 0.0275 |
| Sector: Residential | 1453 | previous_reported_funding | 0.3097 | -0.2810 | 0.0275 |
| Sector: Other Health Care | 1357 | entity_type | 0.3070 | 0.0486 | 0.2727 |
| Sector: Other Health Care | 1357 | previous_reported_funding | 0.2498 | 0.0087 | 0.2727 |
| Sector: Other Real Estate | 1331 | entity_type | 0.7305 | -0.6914 | 0.0338 |
| Sector: Other Real Estate | 1331 | previous_reported_funding | 0.3025 | -0.2681 | 0.0338 |
| Sector: Biotechnology | 1112 | entity_type | 0.2530 | 0.1845 | 0.3354 |
| Sector: Biotechnology | 1112 | previous_reported_funding | 0.2284 | 0.0704 | 0.3354 |
| Sector: REITS and Finance | 882 | entity_type | 0.4137 | -0.3333 | 0.0272 |
| Sector: REITS and Finance | 882 | previous_reported_funding | 0.3277 | -0.2939 | 0.0272 |
| Sector: Investing | 739 | entity_type | 0.5458 | -0.5002 | 0.1543 |
| Sector: Investing | 739 | previous_reported_funding | 0.3453 | -0.1619 | 0.1543 |
| Sector: Manufacturing | 373 | entity_type | 0.3067 | 0.0258 | 0.2922 |
| Sector: Manufacturing | 373 | previous_reported_funding | 0.2608 | 0.0033 | 0.2922 |
| Sector: Retailing | 353 | entity_type | 0.3155 | 0.1023 | 0.2946 |
| Sector: Retailing | 353 | previous_reported_funding | 0.2377 | -0.0316 | 0.2946 |
| Sector: Pharmaceuticals | 337 | entity_type | 0.2816 | 0.2293 | 0.3234 |
| Sector: Pharmaceuticals | 337 | previous_reported_funding | 0.2298 | 0.0575 | 0.3234 |
| Sector: Other Banking and Financial Services | 319 | entity_type | 0.3658 | -0.0265 | 0.3103 |
| Sector: Other Banking and Financial Services | 319 | previous_reported_funding | 0.2719 | -0.0234 | 0.3103 |

The complete table includes issuer overlap, history presence, score tails and sectors with at
least 300 filings. Importance among unseen issuers does not imply the
absence of pre-filing history.

## 17. L1 versus Top-20 Comparison

| rows | pearson_probability | spearman_probability | mean_absolute_probability_difference | decision_agreement | l1_only | top20_only | common_source_groups | common_rank_spearman |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 22811 | 0.9900 | 0.9884 | 0.0205 | 0.9445 | 228 | 1038 | 19 | 0.9684 |

| decision_group | n | positive_rate | no_history_fraction | l1_mean_probability | top20_mean_probability |
| --- | --- | --- | --- | --- | --- |
| Both positive | 9379 | 0.4194 | 0.3787 | 0.4473 | 0.4376 |
| Both negative | 12166 | 0.0921 | 0.9010 | 0.0972 | 0.1043 |
| L1 only | 228 | 0.2939 | 0.7149 | 0.3257 | 0.2723 |
| Top-20 only | 1038 | 0.2611 | 0.4008 | 0.2787 | 0.3145 |

Both scores and decisions are aligned by accession. Differences in alert rates reflect the
respective frozen thresholds. This includes score ranking similarity without equating the
models' expected margins. Comparison of block shares normalizes within each model.

## 18. Financial Interpretation

Legal form and sector provide structural context. Recency and previous amounts indicate an
issuer's observed funding rhythm. These signals can reflect entry into the observable filing
universe and reporting behavior. A negative SHAP contribution is a lower margin relative to
the model reference for that filing. It is not an economic penalty or a causal effect.

## 19. Statistical Stability

300 issuer-cluster replicates retain all validation filings of each
sampled issuer. Intervals describe grouped mean absolute attribution conditional on the frozen
estimators and path-dependent rule. They omit common temporal shocks and model fitting uncertainty.

| feature | ci_lower | ci_upper | top10_frequency |
| --- | --- | --- | --- |
| entity_type | 0.3887 | 0.3953 | 1.0000 |
| industry | 0.3064 | 0.3167 | 1.0000 |
| previous_reported_funding | 0.2618 | 0.2653 | 1.0000 |
| director_count | 0.1294 | 0.1330 | 1.0000 |
| previous_round_count | 0.1246 | 0.1362 | 1.0000 |
| previous_average_round_amount | 0.1243 | 0.1259 | 1.0000 |
| days_since_last_round | 0.1057 | 0.1092 | 1.0000 |
| days_since_first_observed_round | 0.0950 | 0.0965 | 1.0000 |
| company_age | 0.0617 | 0.0634 | 1.0000 |
| investor_count | 0.0595 | 0.0628 | 0.9467 |
| funding_completion_rate | 0.0588 | 0.0602 | 0.0533 |
| incorporation_jurisdiction | 0.0511 | 0.0530 | 0.0000 |
| amount_sold | 0.0473 | 0.0485 | 0.0000 |
| executive_count | 0.0408 | 0.0420 | 0.0000 |
| minimum_investment | 0.0381 | 0.0389 | 0.0000 |
| average_investment | 0.0376 | 0.0388 | 0.0000 |
| previous_single_round_amount | 0.0360 | 0.0366 | 0.0000 |
| related_person_count | 0.0346 | 0.0353 | 0.0000 |
| offering_amount | 0.0328 | 0.0340 | 0.0000 |
| state_or_country | 0.0260 | 0.0271 | 0.0000 |

## 20. Limitations

Validation was used for development before this analysis. Correlated fields can share or exchange
importance. Interaction estimates are limited to the sampled rows. Missing histories may reflect
coverage. Model agreement does not imply performance on the unopened reserve.

## 21. Recommendations for Final Test Evaluation

Keep both model roles, original probabilities and exact thresholds. Follow the [final evaluation checklist](final_evaluation_checklist.md).
The final reserve remains sealed.

## 22. Conclusion

Financial history is a major signal, while company and sector contributes the largest block in
both models. Top-20 retains the broad attribution structure of L1, with differences in the
allocation to individual historical groups. The models and decision rules remain frozen.

### Figures for the report and defense

- [Grouped SHAP comparison](figures/grouped_shap.png)
- [Financial blocks](figures/financial_blocks.png)
- [Historical dependence](figures/historical_dependence.png)
- [Exact interaction heatmap](figures/interaction_heatmap.png)
- [Error contributions](figures/error_contributions.png)
- [Temporal attribution stability](figures/temporal_importance.png)
- [Probability agreement](figures/model_agreement.png)
- [L1 beeswarm](figures/l1_selected_beeswarm.png)
