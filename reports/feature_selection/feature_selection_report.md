# Feature selection for subsequent SEC Form D funding

## 1. Introduction

The task is to estimate whether a qualifying issuer will report another eligible equity financing within 24 calendar months. This is a filing outcome. It can miss private financings outside SEC Form D coverage or represent separate filings within one economic financing.

## 2. Feature Selection Objectives

The analysis tests whether a smaller source design preserves validation average precision (AP), improves probability quality, or reduces computation and the train–validation gap. AP is the primary ranking criterion. ROC-AUC and Brier score provide complementary evidence. Classification metrics use 0.5.

## 3. Temporal Validation Methodology

| fold | partition | rows | first_date | last_date | last_label_end | positive_rate |
| --- | --- | --- | --- | --- | --- | --- |
| 2016 | train | 8661 | 2013-01-02 00:00:00 | 2013-12-31 00:00:00 | 2015-12-31 00:00:00 | 0.2950 |
| 2016 | purge | 19362 | 2014-01-02 00:00:00 | 2015-12-31 00:00:00 | 2017-12-31 00:00:00 | 0.2584 |
| 2016 | validation | 9588 | 2016-01-04 00:00:00 | 2016-12-30 00:00:00 | 2018-12-30 00:00:00 | 0.2575 |
| 2017 | train | 18323 | 2013-01-02 00:00:00 | 2014-12-31 00:00:00 | 2016-12-31 00:00:00 | 0.2817 |
| 2017 | purge | 19288 | 2015-01-02 00:00:00 | 2016-12-30 00:00:00 | 2018-12-30 00:00:00 | 0.2523 |
| 2017 | validation | 10324 | 2017-01-03 00:00:00 | 2017-12-29 00:00:00 | 2019-12-29 00:00:00 | 0.2464 |

For each fold, the last training label deadline precedes the first validation filing. Source masking, imputation, scaling and category encoding are fit using only fold training records. All ranking inputs used to evaluate a recipe in a fold came from its training rows. Held-out permutation and validation SHAP describe stability and do not feed the candidate evaluated in that window. The selected recipe is applied again using the full 2013–2017 train. The 2020–2021 outcomes enter only after the shortlisting decision. The 2024 labels remain sealed. A validation AP mean weights the two years equally.

## 4. Feature Group Definition

The 44 candidate columns map to 40 admissible canonical groups. Filing year is excluded from subset experiments. Two existing log columns and the offering-availability indicator are grouped with their underlying amount fields. All levels of a selected categorical variable travel together. Prior-financing presence maps to prior-round count. The mapping explicitly records additional sources for ratios and joint quality indicators. Ranking budgets add prerequisite groups together when they fit. In reduced experiments excluded sources are masked before cleaning, and residual dependent columns are omitted. Aggregate quality flags are computed on the available inputs. Counts of original groups and encoded columns are reported independently.

## 5. Filter Methods

Each fold reports numeric variance, dominant share, raw and structural missingness, Pearson and Spearman correlations, mutual information and point-biserial or Cramer's V associations. Numeric MI combines missingness MI with the observed-data nearest-neighbor estimate. Discrete MI is empirical and can favor higher cardinality. P-values are descriptive and ignore within-issuer dependence. High correlation or structural absence is not a deletion rule.

| fold | method | left | right | corr |
| --- | --- | --- | --- | --- |
| 2017 | pearson | sales_commission | commission_share | 0.9999 |
| 2017 | pearson | nonaccredited_investor_count | nonaccredited_investor_share | 0.9990 |
| 2017 | spearman | nonaccredited_investor_count | nonaccredited_investor_share | 0.9989 |
| 2017 | spearman | sales_commission | commission_share | 0.9975 |
| 2017 | spearman | previous_round_count | days_since_first_observed_round | 0.9752 |
| 2017 | spearman | previous_round_count | previous_reported_funding | 0.9663 |
| 2017 | spearman | previous_reported_funding | days_since_first_observed_round | 0.9631 |
| 2017 | pearson | previous_average_round_amount | previous_single_round_amount | 0.9511 |
| 2017 | pearson | offering_amount | amount_sold | 0.9454 |
| 2016 | spearman | previous_average_round_amount | previous_single_round_amount | 0.9386 |
| 2016 | spearman | previous_reported_funding | previous_average_round_amount | 0.9310 |
| 2017 | spearman | amount_remaining | funding_completion_rate | -0.9092 |

## 6. L1 Regularization

Sparse standardized designs use liblinear with L1 penalty, a fixed seed and five C values. The predeclared L1 candidate uses C=0.1. The path assesses stability and sparsity within the folds. The final ranking refits only the fixed C on the full training window. Across folds, encoded levels and coefficients are compared by name.

| fold | C | nonzero_coefficients | selected_groups | average_precision | iterations |
| --- | --- | --- | --- | --- | --- |
| 2016 | 0.0010 | 1 | 1 | 0.3882 | 6 |
| 2016 | 0.0100 | 10 | 10 | 0.5012 | 18 |
| 2016 | 0.1000 | 48 | 31 | 0.5151 | 24 |
| 2016 | 1.0000 | 127 | 38 | 0.5118 | 30 |
| 2016 | 10.0000 | 153 | 40 | 0.5102 | 56 |
| 2017 | 0.0010 | 4 | 4 | 0.4126 | 15 |
| 2017 | 0.0100 | 15 | 14 | 0.5081 | 22 |
| 2017 | 0.1000 | 67 | 36 | 0.5303 | 26 |
| 2017 | 1.0000 | 157 | 39 | 0.5271 | 49 |
| 2017 | 10.0000 | 181 | 40 | 0.5239 | 78 |

## 7. XGBoost Feature Importance

The standard model is fitted with and without filing year on each fold. Total gain and split count are additive over encoded columns. Gain and cover are averaged with split-count weights. Correlated substitutes and multiple split opportunities can affect native importance.

| filing_year | importance | fold_spearman |
| --- | --- | --- |
| False | gain | 0.8541 |
| False | total_gain | 0.9545 |
| False | weight | 0.9902 |
| False | cover | 0.7293 |
| True | gain | 0.8706 |
| True | total_gain | 0.9535 |
| True | weight | 0.9778 |
| True | cover | 0.7821 |

## 8. Grouped Permutation Importance

Each held-out year uses up to 1,500 rows and 3 fixed-seed repetitions per block. Financial amounts, investor disclosure fields and historical source records are shuffled in coherent blocks. The preprocessor recalculates current derived ratios and indicators, and historical mean and growth are rebuilt from their source fields. Individual rankings inside a joint block are therefore assessed using other evidence. Negative effects can arise from sampling variation, redundancy or an unstable signal.

| fold | block | ap_loss | ap_sd | auc_loss | brier_increase |
| --- | --- | --- | --- | --- | --- |
| 2017 | funding_history | 0.1651 | 0.0169 | 0.0827 | 0.0264 |
| 2016 | funding_history | 0.1206 | 0.0101 | 0.0736 | 0.0216 |
| 2017 | investor_disclosures | 0.0180 | 0.0083 | 0.0077 | 0.0027 |
| 2017 | offering_amounts | 0.0166 | 0.0047 | 0.0100 | 0.0026 |
| 2017 | entity_type | 0.0157 | 0.0034 | 0.0208 | 0.0053 |
| 2017 | industry | 0.0146 | 0.0063 | 0.0167 | 0.0039 |
| 2016 | entity_type | 0.0142 | 0.0054 | 0.0258 | 0.0057 |
| 2016 | offering_amounts | 0.0101 | 0.0047 | 0.0148 | 0.0032 |
| 2016 | state_or_country | 0.0082 | 0.0023 | 0.0041 | 0.0012 |
| 2016 | days_from_first_sale_to_filing | 0.0076 | 0.0034 | 0.0055 | 0.0012 |

## 9. SHAP-based Analysis

TreeExplainer explained up to 500 rows per model and partition. Per-row additivity was verified against the XGBoost raw margin. Group values are summed across encoded columns for each row before computing their mean absolute magnitude. They describe the raw log-odds margin under the tree-path-dependent formulation. The method is sensitive to correlations and does not establish causality. [TreeExplainer documentation](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)

## 10. Feature Selection Experiments

There are 22 chronological XGBoost recipe evaluations across two folds. Full, Reduced, No-history, six Top-K sizes, L1 support and consensus are compared. Top-K uses training total gain. Consensus averages training-only MI, L1, total-gain and available training SHAP ranks. Chronological held-out permutation is a diagnostic. The budget was limited to eleven recipes per fold with fixed XGBoost settings. Their measured classifier fit time totals 30.0 seconds. The Top-K series replaces a sequential elimination search in this protocol.

| fold | configuration | group_count | encoded_count | average_precision | roc_auc | brier | ap_gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2016 | full | 40 | 188 | 0.5249 | 0.7743 | 0.1584 | 0.3076 |
| 2016 | reduced | 37 | 181 | 0.5272 | 0.7758 | 0.1584 | 0.3012 |
| 2016 | no_history | 33 | 171 | 0.4441 | 0.7465 | 0.1661 | 0.3569 |
| 2016 | top_10 | 10 | 53 | 0.5151 | 0.7657 | 0.1612 | 0.2675 |
| 2016 | top_15 | 15 | 62 | 0.5212 | 0.7728 | 0.1597 | 0.2962 |
| 2016 | top_20 | 20 | 145 | 0.5225 | 0.7727 | 0.1593 | 0.3045 |
| 2016 | top_25 | 25 | 154 | 0.5221 | 0.7726 | 0.1593 | 0.3130 |
| 2016 | top_30 | 30 | 175 | 0.5262 | 0.7740 | 0.1584 | 0.3099 |
| 2016 | top_35 | 35 | 183 | 0.5242 | 0.7739 | 0.1585 | 0.3052 |
| 2016 | l1_selected | 32 | 167 | 0.5267 | 0.7742 | 0.1586 | 0.3031 |
| 2016 | consensus | 20 | 146 | 0.5217 | 0.7733 | 0.1591 | 0.2934 |
| 2017 | full | 40 | 216 | 0.5349 | 0.7861 | 0.1498 | 0.2087 |
| 2017 | reduced | 37 | 209 | 0.5388 | 0.7879 | 0.1496 | 0.1972 |
| 2017 | no_history | 33 | 199 | 0.4563 | 0.7573 | 0.1576 | 0.2468 |
| 2017 | top_10 | 10 | 56 | 0.5255 | 0.7808 | 0.1515 | 0.1677 |
| 2017 | top_15 | 15 | 65 | 0.5301 | 0.7798 | 0.1512 | 0.1947 |
| 2017 | top_20 | 20 | 174 | 0.5365 | 0.7860 | 0.1499 | 0.1973 |
| 2017 | top_25 | 25 | 192 | 0.5364 | 0.7869 | 0.1497 | 0.2054 |
| 2017 | top_30 | 30 | 203 | 0.5348 | 0.7852 | 0.1500 | 0.2080 |
| 2017 | top_35 | 35 | 211 | 0.5396 | 0.7882 | 0.1493 | 0.2034 |
| 2017 | l1_selected | 37 | 211 | 0.5414 | 0.7887 | 0.1489 | 0.1968 |
| 2017 | consensus | 20 | 174 | 0.5352 | 0.7866 | 0.1496 | 0.1876 |

## 11. Feature Stability

The stability table shows funding-history and filing characteristics by mean consensus rank, rank standard deviation, two-fold L1 selection frequency and Top-20 frequency. The prior-funding flag shares the prior-round-count group. Two windows give only three possible selection-frequency values. Correlation of ranks, Jaccard overlap and sign agreement provide complementary checks.

| group | mean_consensus_rank | consensus_rank_sd | l1_selection_frequency | top_20_frequency |
| --- | --- | --- | --- | --- |
| previous_round_count | 2.5000 | 0.0000 | 1.0000 | 1.0000 |
| industry | 3.8750 | 0.5303 | 1.0000 | 1.0000 |
| days_since_last_round | 6.7500 | 0.7071 | 1.0000 | 1.0000 |
| director_count | 7.7500 | 2.1213 | 1.0000 | 1.0000 |
| previous_reported_funding | 12.1875 | 0.9723 | 0.0000 | 1.0000 |
| company_age | 13.5000 | 1.0607 | 1.0000 | 1.0000 |
| amount_sold | 14.3750 | 0.8839 | 1.0000 | 1.0000 |
| investor_count | 15.2500 | 2.1213 | 1.0000 | 1.0000 |
| funding_completion_rate | 15.3750 | 3.7123 | 1.0000 | 1.0000 |
| previous_average_round_amount | 17.6875 | 7.5130 | 0.0000 | 0.5000 |

| measure | comparison | value |
| --- | --- | --- |
| rank_spearman | rank_mutual_information | 0.9456 |
| rank_spearman | rank_total_gain | 0.9274 |
| rank_spearman | rank_l1_strength | 0.8213 |
| rank_spearman | rank_mean_abs_shap | 0.8550 |
| rank_spearman | consensus_rank | 0.9094 |
| rank_spearman | rank_top_k | 0.9274 |
| group_jaccard | full | 1.0000 |
| group_jaccard | reduced | 1.0000 |
| group_jaccard | no_history | 1.0000 |
| group_jaccard | top_10 | 0.6667 |
| group_jaccard | top_15 | 0.7647 |
| group_jaccard | top_20 | 0.9048 |
| group_jaccard | top_25 | 0.9231 |
| group_jaccard | top_30 | 1.0000 |
| group_jaccard | top_35 | 1.0000 |
| group_jaccard | l1_selected | 0.8649 |
| group_jaccard | consensus | 0.9048 |
| l1_surviving_sign_agreement | C=0.001 | 1.0000 |
| l1_surviving_sign_agreement | C=0.01 | 1.0000 |
| l1_surviving_sign_agreement | C=0.1 | 0.9362 |
| l1_surviving_sign_agreement | C=1 | 0.8793 |
| l1_surviving_sign_agreement | C=10 | 0.8027 |
| rank_spearman | held_out_permutation_blocks | 0.3415 |
| rank_spearman | held_out_grouped_shap | 0.9090 |

## 12. Model Performance Comparison

The reproduced Full model yields AP 0.5326 on the main validation. Only the shortlisted recipes and the Full references were fitted for this comparison. Remaining configurations are reported on the internal windows. Logistic regression uses the same group list with its original linear preprocessor.

| model | group_count | encoded_count | train_average_precision | average_precision | delta_average_precision | roc_auc | brier | ap_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost_full | 40 | 247 | 0.6507 | 0.5326 | 0.0000 | 0.7911 | 0.1445 | 0.1180 |
| xgboost_l1_selected | 39 | 246 | 0.6461 | 0.5314 | -0.0012 | 0.7910 | 0.1446 | 0.1147 |
| xgboost_top_20 | 20 | 205 | 0.6401 | 0.5289 | -0.0038 | 0.7898 | 0.1450 | 0.1112 |
| logistic_full | 40 | 247 | 0.5466 | 0.5050 | -0.0276 | 0.7772 | 0.1486 | 0.0415 |
| logistic_l1_selected | 39 | 246 | 0.5466 | 0.5050 | -0.0276 | 0.7771 | 0.1486 | 0.0415 |
| logistic_top_20 | 20 | 205 | 0.5440 | 0.5032 | -0.0294 | 0.7762 | 0.1489 | 0.0408 |

## 13. Complexity and Pareto Analysis

The nondominated set maximizes mean internal AP while minimizing source groups, Brier, total leaves, fit time and AP range across folds. Among nondominated fits within the AP tolerance, the simpler option must also have fold AP range within 0.010 of the leader's range. The tolerances are operational limits and do not establish statistical equivalence.

| configuration | groups | encoded | average_precision | roc_auc | brier | fit_seconds | leaves | fold_ap_range | gap | pareto |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| l1_selected | 34.5000 | 189.0000 | 0.5340 | 0.7815 | 0.1537 | 1.5250 | 6950.5000 | 0.0147 | 0.2499 | True |
| reduced | 37.0000 | 195.0000 | 0.5330 | 0.7818 | 0.1540 | 1.4618 | 6868.0000 | 0.0117 | 0.2492 | True |
| top_35 | 35.0000 | 197.0000 | 0.5319 | 0.7811 | 0.1539 | 1.5115 | 6919.0000 | 0.0154 | 0.2543 | True |
| top_30 | 30.0000 | 189.0000 | 0.5305 | 0.7796 | 0.1542 | 1.5180 | 7036.5000 | 0.0087 | 0.2589 | True |
| full | 40.0000 | 202.0000 | 0.5299 | 0.7802 | 0.1541 | 1.5699 | 6961.0000 | 0.0099 | 0.2582 | True |
| top_20 | 20.0000 | 159.5000 | 0.5295 | 0.7793 | 0.1546 | 1.3439 | 7142.5000 | 0.0140 | 0.2509 | True |
| top_25 | 25.0000 | 173.0000 | 0.5292 | 0.7797 | 0.1545 | 1.4212 | 7116.5000 | 0.0143 | 0.2592 | True |
| consensus | 20.0000 | 160.0000 | 0.5285 | 0.7800 | 0.1543 | 1.2692 | 6922.0000 | 0.0135 | 0.2405 | True |
| top_15 | 15.0000 | 63.5000 | 0.5256 | 0.7763 | 0.1554 | 1.0185 | 7581.0000 | 0.0089 | 0.2455 | True |
| top_10 | 10.0000 | 54.5000 | 0.5203 | 0.7732 | 0.1564 | 0.8927 | 7186.5000 | 0.0105 | 0.2176 | True |
| no_history | 33.0000 | 185.0000 | 0.4502 | 0.7519 | 0.1619 | 1.4532 | 6850.5000 | 0.0122 | 0.3018 | True |

| tolerance | ap_leader | parsimonious_choice | ap_difference |
| --- | --- | --- | --- |
| 0.0020 | l1_selected | l1_selected | 0.0000 |
| 0.0050 | l1_selected | top_20 | 0.0045 |
| 0.0100 | l1_selected | top_15 | 0.0084 |

## 14. Statistical Uncertainty

There are 300 paired bootstrap replicates at the issuer level. Each draw retains all records of a sampled CIK. These percentile intervals condition on the fixed predictions and model choices. They do not account for common time shocks, refitting, or prior development use of 2020–2021. An interval covering zero does not establish equivalence.

| model_or_contrast | metric | ci_lower | ci_upper |
| --- | --- | --- | --- |
| xgboost_l1_selected minus xgboost_full_standard_no_year | roc_auc | -0.0013 | 0.0010 |
| xgboost_l1_selected minus xgboost_full_standard_no_year | average_precision | -0.0031 | 0.0008 |
| xgboost_l1_selected minus xgboost_full_standard_no_year | brier | -0.0001 | 0.0004 |
| xgboost_top_20 minus xgboost_full_standard_no_year | roc_auc | -0.0028 | 0.0001 |
| xgboost_top_20 minus xgboost_full_standard_no_year | average_precision | -0.0065 | -0.0012 |
| xgboost_top_20 minus xgboost_full_standard_no_year | brier | 0.0001 | 0.0008 |
| logistic_full minus xgboost_full_standard_no_year | roc_auc | -0.0174 | -0.0099 |
| logistic_full minus xgboost_full_standard_no_year | average_precision | -0.0345 | -0.0204 |
| logistic_full minus xgboost_full_standard_no_year | brier | 0.0031 | 0.0050 |
| logistic_l1_selected minus xgboost_full_standard_no_year | roc_auc | -0.0174 | -0.0099 |
| logistic_l1_selected minus xgboost_full_standard_no_year | average_precision | -0.0344 | -0.0203 |
| logistic_l1_selected minus xgboost_full_standard_no_year | brier | 0.0031 | 0.0050 |
| logistic_top_20 minus xgboost_full_standard_no_year | roc_auc | -0.0185 | -0.0106 |
| logistic_top_20 minus xgboost_full_standard_no_year | average_precision | -0.0367 | -0.0223 |
| logistic_top_20 minus xgboost_full_standard_no_year | brier | 0.0035 | 0.0053 |

## 15. Financial Interpretation

The difference between Full and No-history in mean internal AP is +0.0797. Recurrence of earlier financings can reflect repeat issuer activity or a propensity to report. Current amounts, amounts already sold and investor counts describe the transaction at the filing date. Issuer age, legal form, governance, sector and jurisdiction characterize capacity, registration context and cohort composition. Missing values can describe whether a financial measure is applicable or whether a detail was disclosed. Co-movement between these fields limits interpretation of any isolated importance.

## 16. Selected Feature Configurations

The frozen recipes are **l1_selected, top_20**. The full-train Top-10, Top-15 and Top-20 unadjusted rankings are nested in the list below. Dependency-closed recipe membership is recorded separately.

- Ranks 1–10 — entity_type, previous_reported_funding, previous_average_round_amount, industry, previous_round_count, days_since_first_observed_round, days_since_last_round, director_count, amount_sold, investor_count.
- Ranks 11–15 — average_investment, offering_amount, minimum_investment, incorporation_jurisdiction, company_age.
- Ranks 16–20 — state_or_country, days_from_first_sale_to_filing, funding_completion_rate, executive_count, amount_remaining.

### l1_selected
- **Company Characteristics** — entity_type, incorporation_age_category, revenue_range, company_age.
- **Financial Characteristics** — offering_amount, amount_sold, amount_remaining, minimum_investment, investor_count, nonaccredited_investor_count, sales_commission, finders_fee, has_nonaccredited_investors, funding_completion_rate, average_investment, nonaccredited_investor_share, commission_share.
- **Funding History** — previous_round_count, previous_reported_funding, previous_average_round_amount, days_since_last_round, days_since_first_observed_round, previous_single_round_amount, funding_growth_rate.
- **Geographic and Sector Characteristics** — industry, state_or_country, incorporation_jurisdiction.
- **Governance** — proceeds_for_related_persons, related_person_count, executive_count, director_count, promoter_count, issuer_count.
- **Offering Characteristics** — offering_over_one_year, includes_debt, includes_options, includes_acquirable_securities, includes_other_securities, filing_month.
- **Missingness and Data Quality Indicators** — indicators depend on the retained source fields and the documented preprocessor.
- **Excluded canonical groups** — days_from_first_sale_to_filing.

### top_20
- **Company Characteristics** — entity_type, company_age.
- **Financial Characteristics** — offering_amount, amount_sold, amount_remaining, minimum_investment, investor_count, funding_completion_rate, average_investment.
- **Funding History** — previous_round_count, previous_reported_funding, previous_average_round_amount, days_since_last_round, days_since_first_observed_round.
- **Geographic and Sector Characteristics** — industry, state_or_country, incorporation_jurisdiction.
- **Governance** — executive_count, director_count.
- **Offering Characteristics** — days_from_first_sale_to_filing.
- **Missingness and Data Quality Indicators** — indicators depend on the retained source fields and the documented preprocessor.
- **Excluded canonical groups** — commission_share, filing_month, finders_fee, funding_growth_rate, has_nonaccredited_investors, includes_acquirable_securities, includes_debt, includes_options, includes_other_securities, incorporation_age_category, issuer_count, nonaccredited_investor_count, nonaccredited_investor_share, offering_over_one_year, previous_single_round_amount, proceeds_for_related_persons, promoter_count, related_person_count, revenue_range, sales_commission.


## 17. Limitations

Fold training sizes are modest and limited to the earliest years. The AP range is sensitive to base rates and temporal composition. Structural historical absence differs from a true first fundraising event. Hard group constraints can retain related fields jointly. Measured fit time depends on load and hardware. The SEC outcome and earlier validation comparisons limit claims about generalization.

## 18. Recommendations for Hyperparameter Tuning

Carry forward only the frozen recipes in section 16. Use purged forward validation to tune a limited parameter grid and evaluate probability quality on a later authorized window. Keep threshold choice separate from ranking. Revisit correlated attributions before any definitive removal.

## 19. Conclusion

The shortlisting rule chose **l1_selected, top_20** using internal temporal validation. The compact top_20 design retains 20 of 40 groups and
205 of 247 encoded columns. On the main validation,
its AP changes by -0.0038, Brier by +0.0005, and the AP gap
moves from 0.1180 to 0.1112. The internal leader retains 39
groups and yields validation AP 0.5314. The compact design is the useful complexity
comparison, while the internal leader preserves a higher-capacity comparator. Final assessment remains reserved for 2024 after the specification is fixed.

- [Internal fold results](tables/internal_cv_results.csv)
- [Selected features](tables/selected_features.csv)
- [Model comparison](tables/model_comparison.csv)
- [Paired confidence intervals](tables/confidence_intervals.csv)
- [Pareto frontier](figures/pareto_frontier.png)
