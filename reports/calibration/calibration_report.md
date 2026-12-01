# Probability calibration and decision thresholds for SEC Form D

## 1. Introduction

The outcome is an eligible subsequent financing filing within 24 calendar months. The model
estimates the probability of an observable Form D filing event. Filings can share issuers.

## 2. Probability Calibration Objectives

Probability quality is assessed primarily by Brier score and supplemented by log loss and reliability.
AP and ROC-AUC evaluate ranking. Threshold metrics evaluate decisions at a specified cutoff.

## 3. Temporal Calibration Protocol

| fold | partition | rows | first_date | last_date | last_label_end | positive_rate |
| --- | --- | --- | --- | --- | --- | --- |
| 2016 | train | 8661 | 2013-01-02 00:00:00 | 2013-12-31 00:00:00 | 2015-12-31 00:00:00 | 0.2950 |
| 2016 | purge | 19362 | 2014-01-02 00:00:00 | 2015-12-31 00:00:00 | 2017-12-31 00:00:00 | 0.2584 |
| 2016 | validation | 9588 | 2016-01-04 00:00:00 | 2016-12-30 00:00:00 | 2018-12-30 00:00:00 | 0.2575 |
| 2017 | train | 18323 | 2013-01-02 00:00:00 | 2014-12-31 00:00:00 | 2016-12-31 00:00:00 | 0.2817 |
| 2017 | purge | 19288 | 2015-01-02 00:00:00 | 2016-12-30 00:00:00 | 2018-12-30 00:00:00 | 0.2523 |
| 2017 | validation | 10324 | 2017-01-03 00:00:00 | 2017-12-29 00:00:00 | 2019-12-29 00:00:00 | 0.2464 |

The 2016–2017 OOF scores were reconstructed with frozen hyperparameters, fold-local feature recipes
and preprocessing fits, then verified against the standard imbalance checkpoints. There are 19,912
distinct OOF accessions per recipe. Both OOF cohorts' outcomes are mature before January 2020.
The 2020–2021 full-train predictions are used for strategy development, with outcomes mature before
January 2024. The 2024 reserve remains unopened.

## 4. Uncalibrated Probability Assessment

| recipe | method | brier | log_loss | ece | mce | calibration_intercept | calibration_slope | mean_probability | positive_rate | average_precision | roc_auc | unique_scores |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost_full_standard_no_year | original | 0.1445 | 0.4350 | 0.0168 | 0.0457 | -0.1196 | 0.9510 | 0.2486 | 0.2364 | 0.5326 | 0.7911 | 22455 |
| full_standard | original | 0.1484 | 0.4508 | 0.0187 | 0.0542 | -0.0038 | 0.9136 | 0.2252 | 0.2364 | 0.5060 | 0.7775 | 22506 |
| dummy_prior | original | 0.1812 | 0.5487 | 0.0259 | 0.0259 | NA | NA | 0.2623 | 0.2364 | 0.2364 | 0.5000 | 1 |
| top_20 | original | 0.1447 | 0.4366 | 0.0192 | 0.0469 | -0.0564 | 1.0719 | 0.2526 | 0.2364 | 0.5296 | 0.7898 | 21778 |
| l1_selected | original | 0.1445 | 0.4350 | 0.0176 | 0.0553 | -0.1054 | 0.9987 | 0.2517 | 0.2364 | 0.5321 | 0.7918 | 22246 |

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

| recipe | method | brier | log_loss | ece | mce | calibration_intercept | calibration_slope | mean_probability | positive_rate | average_precision | roc_auc | unique_scores |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost_full_standard_no_year | original | 0.1445 | 0.4350 | 0.0168 | 0.0457 | -0.1196 | 0.9510 | 0.2486 | 0.2364 | 0.5326 | 0.7911 | 22455 |
| full_standard | original | 0.1484 | 0.4508 | 0.0187 | 0.0542 | -0.0038 | 0.9136 | 0.2252 | 0.2364 | 0.5060 | 0.7775 | 22506 |
| dummy_prior | original | 0.1812 | 0.5487 | 0.0259 | 0.0259 | NA | NA | 0.2623 | 0.2364 | 0.2364 | 0.5000 | 1 |
| top_20 | original | 0.1447 | 0.4366 | 0.0192 | 0.0469 | -0.0564 | 1.0719 | 0.2526 | 0.2364 | 0.5296 | 0.7898 | 21778 |
| top_20 | platt | 0.1445 | 0.4355 | 0.0079 | 0.0588 | 0.0274 | 0.9847 | 0.2307 | 0.2364 | 0.5296 | 0.7898 | 21778 |
| top_20 | isotonic | 0.1447 | 0.4775 | 0.0122 | 0.0688 | -0.2849 | 0.6212 | 0.2321 | 0.2364 | 0.5138 | 0.7887 | 80 |
| l1_selected | original | 0.1445 | 0.4350 | 0.0176 | 0.0553 | -0.1054 | 0.9987 | 0.2517 | 0.2364 | 0.5321 | 0.7918 | 22246 |
| l1_selected | platt | 0.1442 | 0.4344 | 0.0073 | 0.0361 | 0.0135 | 0.9691 | 0.2308 | 0.2364 | 0.5321 | 0.7918 | 22246 |
| l1_selected | isotonic | 0.1443 | 0.4737 | 0.0105 | 0.0559 | -0.2640 | 0.6419 | 0.2322 | 0.2364 | 0.5202 | 0.7914 | 155 |

A mapping must improve Brier by at least 0.0005, avoid increasing log loss, lose
at most 0.002 AP, and worsen annual Brier by at most 0.001.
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

| model | strategy | feasible | threshold | precision | recall | f1 | f2 | balanced_accuracy | mcc | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top_20_original | default | True | 0.5000 | 0.6299 | 0.2342 | 0.3414 | 0.2678 | 0.5958 | 0.2875 | 742.0000 | 4130.0000 |
| top_20_original | f1 | True | 0.2912 | 0.4037 | 0.7797 | 0.5319 | 0.6573 | 0.7115 | 0.3609 | 6212.0000 | 1188.0000 |
| top_20_original | f2 | True | 0.1569 | 0.3560 | 0.9368 | 0.5160 | 0.7063 | 0.7061 | 0.3612 | 9138.0000 | 341.0000 |
| top_20_original | balanced_accuracy | True | 0.2535 | 0.3838 | 0.8522 | 0.5292 | 0.6850 | 0.7143 | 0.3646 | 7380.0000 | 797.0000 |
| top_20_original | mcc | True | 0.2535 | 0.3838 | 0.8522 | 0.5292 | 0.6850 | 0.7143 | 0.3646 | 7380.0000 | 797.0000 |
| top_20_original | recall_0.3 | True | 0.4625 | 0.5857 | 0.3004 | 0.3971 | 0.3328 | 0.6173 | 0.3054 | 1146.0000 | 3773.0000 |
| top_20_original | recall_0.5 | True | 0.3741 | 0.4772 | 0.5001 | 0.4884 | 0.4953 | 0.6652 | 0.3252 | 2955.0000 | 2696.0000 |
| top_20_original | recall_0.7 | True | 0.3232 | 0.4228 | 0.7002 | 0.5273 | 0.6190 | 0.7021 | 0.3519 | 5154.0000 | 1617.0000 |
| top_20_original | recall_0.8 | True | 0.2804 | 0.3958 | 0.8005 | 0.5297 | 0.6646 | 0.7111 | 0.3591 | 6589.0000 | 1076.0000 |
| top_20_original | recall_0.9 | True | 0.2116 | 0.3679 | 0.9001 | 0.5223 | 0.6981 | 0.7106 | 0.3625 | 8339.0000 | 539.0000 |
| top_20_original | precision_0.4 | True | 0.2860 | 0.4004 | 0.7901 | 0.5314 | 0.6613 | 0.7118 | 0.3609 | 6382.0000 | 1132.0000 |
| top_20_original | precision_0.5 | True | 0.3907 | 0.5002 | 0.4413 | 0.4689 | 0.4520 | 0.6524 | 0.3187 | 2378.0000 | 3013.0000 |
| top_20_original | precision_0.6 | True | 0.4799 | 0.6000 | 0.2698 | 0.3722 | 0.3032 | 0.6071 | 0.2951 | 970.0000 | 3938.0000 |
| l1_selected_original | default | True | 0.5000 | 0.6094 | 0.2577 | 0.3623 | 0.2914 | 0.6033 | 0.2926 | 891.0000 | 4003.0000 |
| l1_selected_original | f1 | True | 0.3028 | 0.4165 | 0.7419 | 0.5335 | 0.6416 | 0.7100 | 0.3615 | 5606.0000 | 1392.0000 |
| l1_selected_original | f2 | True | 0.1416 | 0.3539 | 0.9438 | 0.5147 | 0.7078 | 0.7051 | 0.3611 | 9294.0000 | 303.0000 |
| l1_selected_original | balanced_accuracy | True | 0.2645 | 0.3949 | 0.8151 | 0.5320 | 0.6721 | 0.7142 | 0.3641 | 6736.0000 | 997.0000 |
| l1_selected_original | mcc | True | 0.2129 | 0.3726 | 0.8886 | 0.5250 | 0.6958 | 0.7126 | 0.3643 | 8070.0000 | 601.0000 |
| l1_selected_original | recall_0.3 | True | 0.4726 | 0.5838 | 0.3009 | 0.3972 | 0.3332 | 0.6173 | 0.3046 | 1157.0000 | 3770.0000 |
| l1_selected_original | recall_0.5 | True | 0.3858 | 0.4831 | 0.5010 | 0.4919 | 0.4973 | 0.6675 | 0.3309 | 2891.0000 | 2691.0000 |
| l1_selected_original | recall_0.7 | True | 0.3199 | 0.4266 | 0.7002 | 0.5302 | 0.6206 | 0.7044 | 0.3564 | 5076.0000 | 1617.0000 |
| l1_selected_original | recall_0.8 | True | 0.2722 | 0.3981 | 0.8010 | 0.5319 | 0.6662 | 0.7130 | 0.3624 | 6532.0000 | 1073.0000 |
| l1_selected_original | recall_0.9 | True | 0.2007 | 0.3680 | 0.9001 | 0.5224 | 0.6982 | 0.7108 | 0.3627 | 8335.0000 | 539.0000 |
| l1_selected_original | precision_0.4 | True | 0.2755 | 0.4001 | 0.7949 | 0.5322 | 0.6639 | 0.7129 | 0.3625 | 6429.0000 | 1106.0000 |
| l1_selected_original | precision_0.5 | True | 0.3999 | 0.5004 | 0.4613 | 0.4801 | 0.4687 | 0.6594 | 0.3280 | 2484.0000 | 2905.0000 |
| l1_selected_original | precision_0.6 | True | 0.4918 | 0.6012 | 0.2715 | 0.3740 | 0.3049 | 0.6079 | 0.2968 | 971.0000 | 3929.0000 |

Metric maxima prefer higher cutoffs on ties. Recall floors maximize precision then recall and
cutoff. Precision floors maximize recall then precision and cutoff. Main-period F1 is the frozen
primary rule. The 0.5 cutoff and the 70% recall-floor rule are frozen secondary comparisons.

## 11. Financial Cost-sensitive Decision Analysis

| model | ratio | policy | threshold | fp | fn | total_cost | cost_per_filing |
| --- | --- | --- | --- | --- | --- | --- | --- |
| top_20_original | 1 | empirical | 0.5254 | 522 | 4313 | 4835 | 0.2120 |
| top_20_original | 1 | theoretical | 0.5000 | 742 | 4130 | 4872 | 0.2136 |
| top_20_original | 2 | empirical | 0.3496 | 4053 | 2089 | 8231 | 0.3608 |
| top_20_original | 2 | theoretical | 0.3333 | 4780 | 1776 | 8332 | 0.3653 |
| top_20_original | 5 | empirical | 0.1698 | 8953 | 378 | 10843 | 0.4753 |
| top_20_original | 5 | theoretical | 0.1667 | 9005 | 372 | 10865 | 0.4763 |
| top_20_original | 10 | empirical | 0.0893 | 10453 | 156 | 12013 | 0.5266 |
| top_20_original | 10 | theoretical | 0.0909 | 10409 | 165 | 12059 | 0.5286 |
| l1_selected_original | 1 | empirical | 0.5395 | 559 | 4283 | 4842 | 0.2123 |
| l1_selected_original | 1 | theoretical | 0.5000 | 891 | 4003 | 4894 | 0.2145 |
| l1_selected_original | 2 | empirical | 0.3568 | 3759 | 2186 | 8131 | 0.3565 |
| l1_selected_original | 2 | theoretical | 0.3333 | 4593 | 1799 | 8191 | 0.3591 |
| l1_selected_original | 5 | empirical | 0.1644 | 8930 | 375 | 10805 | 0.4737 |
| l1_selected_original | 5 | theoretical | 0.1667 | 8897 | 390 | 10847 | 0.4755 |
| l1_selected_original | 10 | empirical | 0.0860 | 10388 | 157 | 11958 | 0.5242 |
| l1_selected_original | 10 | theoretical | 0.0909 | 10276 | 180 | 12076 | 0.5294 |

Costs use FP cost one and FN cost equal to the specified ratio. The analytic threshold
1/(1+ratio) assumes calibrated probabilities, constant additive error costs, and independent
decisions without a capacity constraint. Empirical minima use this validation itself.
These are hypothetical loss units and do not estimate actual financial losses.

## 12. Precision@K and Lift Analysis

| budget | filings | unique_issuers | detected | false_alerts | precision_at_k | recall_at_k | lift | model |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0100 | 229 | 66 | 207 | 22 | 0.9039 | 0.0384 | 3.8234 | top_20_original |
| 0.0500 | 1141 | 563 | 820 | 321 | 0.7187 | 0.1520 | 3.0398 | top_20_original |
| 0.1000 | 2282 | 1386 | 1385 | 897 | 0.6069 | 0.2568 | 2.5671 | top_20_original |
| 0.2000 | 4563 | 3165 | 2307 | 2256 | 0.5056 | 0.4278 | 2.1385 | top_20_original |
| 0.3000 | 6844 | 5034 | 3122 | 3722 | 0.4562 | 0.5789 | 1.9295 | top_20_original |
| 0.0100 | 229 | 64 | 207 | 22 | 0.9039 | 0.0384 | 3.8234 | l1_selected_original |
| 0.0500 | 1141 | 587 | 808 | 333 | 0.7082 | 0.1498 | 2.9953 | l1_selected_original |
| 0.1000 | 2282 | 1385 | 1390 | 892 | 0.6091 | 0.2577 | 2.5764 | l1_selected_original |
| 0.2000 | 4563 | 3195 | 2331 | 2232 | 0.5108 | 0.4322 | 2.1608 | l1_selected_original |
| 0.3000 | 6844 | 5046 | 3156 | 3688 | 0.4611 | 0.5852 | 1.9505 | l1_selected_original |

Budgets round upward to whole filings. Accession breaks score ties without using labels.
Precision@K equals detected filings divided by selected filings. Lift divides precision
by the cohort prevalence. The number of distinct issuers is reported separately.

## 13. Temporal Generalization

| recipe | method | period | n | positive_rate | mean_probability | brier | average_precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| top_20 | original | 2020 | 9824 | 0.2629 | 0.2606 | 0.1507 | 0.5763 |
| top_20 | original | 2021 | 12987 | 0.2164 | 0.2465 | 0.1402 | 0.4898 |
| top_20 | platt | 2020 | 9824 | 0.2629 | 0.2387 | 0.1514 | 0.5763 |
| top_20 | platt | 2021 | 12987 | 0.2164 | 0.2246 | 0.1393 | 0.4898 |
| top_20 | isotonic | 2020 | 9824 | 0.2629 | 0.2403 | 0.1520 | 0.5602 |
| top_20 | isotonic | 2021 | 12987 | 0.2164 | 0.2259 | 0.1392 | 0.4746 |
| l1_selected | original | 2020 | 9824 | 0.2629 | 0.2601 | 0.1498 | 0.5809 |
| l1_selected | original | 2021 | 12987 | 0.2164 | 0.2453 | 0.1405 | 0.4898 |
| l1_selected | platt | 2020 | 9824 | 0.2629 | 0.2391 | 0.1506 | 0.5809 |
| l1_selected | platt | 2021 | 12987 | 0.2164 | 0.2246 | 0.1394 | 0.4898 |
| l1_selected | isotonic | 2020 | 9824 | 0.2629 | 0.2406 | 0.1510 | 0.5681 |
| l1_selected | isotonic | 2021 | 12987 | 0.2164 | 0.2259 | 0.1392 | 0.4790 |

Annual reoptimizations are descriptive and available in the threshold table. No 2020-to-2021
prospective recalibration is claimed because 2020 outcomes were not mature by January 2021.

## 14. Subgroup Performance

| model | segment | group | n | positive_rate | mean_probability | brier | average_precision | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| top_20_original | issuer_overlap | Seen in train | 3424 | 0.4001 | 0.4278 | 0.2056 | 0.6529 | 0.4648 | 0.8672 | 0.6052 |
| top_20_original | issuer_overlap | Absent from train | 19387 | 0.2075 | 0.2216 | 0.1340 | 0.4787 | 0.3838 | 0.7499 | 0.5077 |
| top_20_original | history | Prior observed funding | 7719 | 0.4081 | 0.4325 | 0.2158 | 0.6198 | 0.4450 | 0.9111 | 0.5980 |
| top_20_original | history | No prior observed funding | 15092 | 0.1486 | 0.1605 | 0.1084 | 0.3417 | 0.3364 | 0.5952 | 0.4299 |
| top_20_original | year | 2020 | 9824 | 0.2629 | 0.2606 | 0.1507 | 0.5763 | 0.4447 | 0.7995 | 0.5715 |
| top_20_original | year | 2021 | 12987 | 0.2164 | 0.2465 | 0.1402 | 0.4898 | 0.3707 | 0.7616 | 0.4987 |
| l1_selected_original | issuer_overlap | Seen in train | 3424 | 0.4001 | 0.4205 | 0.2040 | 0.6579 | 0.4909 | 0.8051 | 0.6099 |
| l1_selected_original | issuer_overlap | Absent from train | 19387 | 0.2075 | 0.2218 | 0.1340 | 0.4793 | 0.3937 | 0.7204 | 0.5092 |
| l1_selected_original | history | Prior observed funding | 7719 | 0.4081 | 0.4314 | 0.2154 | 0.6214 | 0.4630 | 0.8660 | 0.6034 |
| l1_selected_original | history | No prior observed funding | 15092 | 0.1486 | 0.1597 | 0.1082 | 0.3442 | 0.3427 | 0.5675 | 0.4273 |
| l1_selected_original | year | 2020 | 9824 | 0.2629 | 0.2601 | 0.1498 | 0.5809 | 0.4592 | 0.7611 | 0.5728 |
| l1_selected_original | year | 2021 | 12987 | 0.2164 | 0.2453 | 0.1405 | 0.4898 | 0.3821 | 0.7242 | 0.5002 |

The methodology also reports sufficiently supported sectors. A common frozen threshold is applied
within each rule, without sector-specific decisions.

## 15. Statistical Uncertainty

300 paired bootstrap samples resample CIKs with all their filings.
Thresholds and score transformations remain fixed. Intervals condition on prior development
selection and omit time-wide shocks and selection variability.

| contrast | metric | issuers | replicates | ci_lower | ci_upper |
| --- | --- | --- | --- | --- | --- |
| top_20_original f1 minus original default | f1 | 19833 | 300 | 0.1714 | 0.2097 |
| top_20_original f1 minus original default | precision | 19833 | 300 | -0.2478 | -0.2032 |
| top_20_original f1 minus original default | recall | 19833 | 300 | 0.5297 | 0.5615 |
| top_20_original f1 minus original default | cost_ratio_1 | 19833 | 300 | 0.1033 | 0.1214 |
| l1_selected_original f1 minus original default | f1 | 19833 | 300 | 0.1535 | 0.1880 |
| l1_selected_original f1 minus original default | precision | 19833 | 300 | -0.2131 | -0.1744 |
| l1_selected_original f1 minus original default | recall | 19833 | 300 | 0.4665 | 0.4996 |
| l1_selected_original f1 minus original default | cost_ratio_1 | 19833 | 300 | 0.0852 | 0.1003 |

## 16. Selected Calibration and Decision Rules

top_20 retains original with F1 cutoff 0.2911867201. l1_selected retains original with F1 cutoff 0.3027580380.

| model | strategy | average_precision | roc_auc | brier | precision | recall | f1 | tp | tn | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost_full_standard_no_year | default | 0.5326 | 0.7911 | 0.1445 | 0.6198 | 0.2590 | 0.3654 | 1397 | 16561 | 857 | 3996 |
| full_standard | default | 0.5060 | 0.7775 | 0.1484 | 0.6104 | 0.2092 | 0.3116 | 1128 | 16698 | 720 | 4265 |
| dummy_prior | default | 0.2364 | 0.5000 | 0.1812 | 0.0000 | 0.0000 | 0.0000 | 0 | 17418 | 0 | 5393 |
| top_20_original | default | 0.5296 | 0.7898 | 0.1447 | 0.6299 | 0.2342 | 0.3414 | 1263 | 16676 | 742 | 4130 |
| top_20_original | f1 | 0.5296 | 0.7898 | 0.1447 | 0.4037 | 0.7797 | 0.5319 | 4205 | 11206 | 6212 | 1188 |
| top_20_original | recall_0.7 | 0.5296 | 0.7898 | 0.1447 | 0.4228 | 0.7002 | 0.5273 | 3776 | 12264 | 5154 | 1617 |
| top_20_platt | default | 0.5296 | 0.7898 | 0.1445 | 0.6607 | 0.2066 | 0.3147 | 1114 | 16846 | 572 | 4279 |
| top_20_isotonic | default | 0.5138 | 0.7887 | 0.1447 | 0.6160 | 0.2481 | 0.3537 | 1338 | 16584 | 834 | 4055 |
| l1_selected_original | default | 0.5321 | 0.7918 | 0.1445 | 0.6094 | 0.2577 | 0.3623 | 1390 | 16527 | 891 | 4003 |
| l1_selected_original | f1 | 0.5321 | 0.7918 | 0.1445 | 0.4165 | 0.7419 | 0.5335 | 4001 | 11812 | 5606 | 1392 |
| l1_selected_original | recall_0.7 | 0.5321 | 0.7918 | 0.1445 | 0.4266 | 0.7002 | 0.5302 | 3776 | 12342 | 5076 | 1617 |
| l1_selected_platt | default | 0.5321 | 0.7918 | 0.1442 | 0.6501 | 0.2153 | 0.3234 | 1161 | 16793 | 625 | 4232 |
| l1_selected_isotonic | default | 0.5202 | 0.7914 | 0.1443 | 0.6294 | 0.2336 | 0.3408 | 1260 | 16676 | 742 | 4133 |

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

top_20 retains original with F1 cutoff 0.2911867201. l1_selected retains original with F1 cutoff 0.3027580380.
Ranking metrics remain attached to probabilities. Threshold changes alter operational precision
and coverage at a fixed ranking. Final evaluation should apply these exact serialized rules.

- [Probability scores and calibration](tables/calibration_comparison.csv)
- [Thresholds and confusion matrices](tables/optimal_thresholds.csv)
- [Cost scenarios](tables/cost_scenarios.csv)
- [CI for all contrasts](tables/confidence_intervals.csv)
- [Lift and gains](tables/lift_analysis.csv)
