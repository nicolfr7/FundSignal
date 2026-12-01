# Class imbalance in subsequent SEC Form D funding

## 1. Introduction

The positive outcome is a subsequent eligible SEC financing declaration within 24 calendar months.
This records observable filings and does not capture all economic fundraising.

## 2. Class Imbalance Assessment

| scope | rows | positives | negatives | positive_rate | negative_to_positive |
| --- | --- | --- | --- | --- | --- |
| fold_2016_train | 8661 | 2555 | 6106 | 0.2950 | 2.3898 |
| fold_2016_purge | 19362 | 5004 | 14358 | 0.2584 | 2.8693 |
| fold_2016_validation | 9588 | 2469 | 7119 | 0.2575 | 2.8834 |
| fold_2017_train | 18323 | 5161 | 13162 | 0.2817 | 2.5503 |
| fold_2017_purge | 19288 | 4867 | 14421 | 0.2523 | 2.9630 |
| fold_2017_validation | 10324 | 2544 | 7780 | 0.2464 | 3.0582 |
| train | 47935 | 12572 | 35363 | 0.2623 | 2.8128 |
| train_2013 | 8661 | 2555 | 6106 | 0.2950 | 2.3898 |
| train_2014 | 9662 | 2606 | 7056 | 0.2697 | 2.7076 |
| train_2015 | 9700 | 2398 | 7302 | 0.2472 | 3.0450 |
| train_2016 | 9588 | 2469 | 7119 | 0.2575 | 2.8834 |
| train_2017 | 10324 | 2544 | 7780 | 0.2464 | 3.0582 |
| validation | 22811 | 5393 | 17418 | 0.2364 | 3.2297 |
| validation_2020 | 9824 | 2583 | 7241 | 0.2629 | 2.8033 |
| validation_2021 | 12987 | 2810 | 10177 | 0.2164 | 3.6217 |

## 3. Temporal Validation Methodology

The train is 2013–2017 and the main validation is 2020–2021. The 2018–2019 and 2022–2023 outer
purges are preserved. The internal validations use the previously verified 2016 and 2017 windows.
Fold-local feature lists come from the signed tuning artifacts and preprocessing is refit on the
original fold train. The evaluation cohorts retain their original prevalence. The 2024 outcomes
stay sealed. The standard fits reproduce the saved tuned internal AP. Explicit numeric zeros are
preserved in dense float32 matrices.

| recipe | fold | ap | prior_ap | explicit_train_zeros |
| --- | --- | --- | --- | --- |
| top_20 | 2016 | 0.5415 | 0.5415 | 1112251 |
| top_20 | 2017 | 0.5463 | 0.5463 | 2895759 |
| l1_selected | 2016 | 0.5409 | 0.5409 | 1267081 |
| l1_selected | 2017 | 0.5453 | 0.5453 | 3464698 |

## 4. Class Weighting

Weights are 1, 1.25, 1.5, 2, 2.5, 3, 4 and the train-only negative-to-positive ratio.
Duplicate realized weights are skipped. Weighting changes split and leaf optimization while
keeping each original training row.

| recipe | experiment | average_precision | recall | precision | fpr | brier |
| --- | --- | --- | --- | --- | --- | --- |
| l1_selected | standard | 0.5431 | 0.3114 | 0.5919 | 0.0734 | 0.1515 |
| l1_selected | weight_1.25 | 0.5411 | 0.4305 | 0.5273 | 0.1310 | 0.1552 |
| l1_selected | weight_1.5 | 0.5395 | 0.5330 | 0.4909 | 0.1866 | 0.1601 |
| l1_selected | weight_2 | 0.5390 | 0.6618 | 0.4467 | 0.2763 | 0.1717 |
| l1_selected | weight_2.5 | 0.5357 | 0.7341 | 0.4245 | 0.3353 | 0.1837 |
| l1_selected | weight_3 | 0.5358 | 0.7879 | 0.4150 | 0.3740 | 0.1941 |
| l1_selected | weight_4 | 0.5324 | 0.8507 | 0.4006 | 0.4286 | 0.2140 |
| l1_selected | weight_train_ratio | 0.5379 | 0.7292 | 0.4270 | 0.3295 | 0.1825 |
| top_20 | standard | 0.5439 | 0.2895 | 0.6107 | 0.0632 | 0.1516 |
| top_20 | weight_1.25 | 0.5441 | 0.4147 | 0.5400 | 0.1202 | 0.1548 |
| top_20 | weight_1.5 | 0.5433 | 0.5311 | 0.4978 | 0.1810 | 0.1599 |
| top_20 | weight_2 | 0.5429 | 0.6812 | 0.4394 | 0.2927 | 0.1725 |
| top_20 | weight_2.5 | 0.5429 | 0.7767 | 0.4201 | 0.3610 | 0.1859 |
| top_20 | weight_3 | 0.5422 | 0.8344 | 0.4042 | 0.4142 | 0.1991 |
| top_20 | weight_4 | 0.5421 | 0.8864 | 0.3887 | 0.4694 | 0.2226 |
| top_20 | weight_train_ratio | 0.5430 | 0.7746 | 0.4193 | 0.3614 | 0.1850 |

## 5. Random Oversampling

The random oversampler duplicates original positive rows at target positive-to-negative ratios
0.5, 0.75 and 1. Data transformations are already fitted on the natural training distribution.
Training AP is always measured on the original rows. The duplicate counts and timings are shown
with undersampling below. The most promising ratios for each method are additionally evaluated
with two fixed alternate seeds. Sampling is isolated from class weighting.

## 6. Random Undersampling

Random undersampling removes original negative rows without replacement. Issuers are counted once
per sector after sampling. The sector audit reports both unique issuers and filings, including the
negative cohort separately. The rows below show the lowest retention among negative sectors with
at least 50 original filings. Means in the sampling table are over both recipes and both folds.

| method | setting | train_before | train_after | duplicated | removed | fit_seconds |
| --- | --- | --- | --- | --- | --- | --- |
| over | 0.5000 | 13492.0000 | 14451.0000 | 959.0000 | 0.0000 | 1.0936 |
| over | 0.7500 | 13492.0000 | 16859.0000 | 3367.0000 | 0.0000 | 1.1941 |
| over | 1.0000 | 13492.0000 | 19268.0000 | 5776.0000 | 0.0000 | 1.3201 |
| under | 0.5000 | 13492.0000 | 11574.0000 | 0.0000 | 1918.0000 | 0.9508 |
| under | 0.7500 | 13492.0000 | 9001.5000 | 0.0000 | 4490.5000 | 0.8276 |
| under | 1.0000 | 13492.0000 | 7716.0000 | 0.0000 | 5776.0000 | 0.7505 |

| recipe | fold | experiment | industry | rows_before | rows_after | issuers_before | issuers_after |
| --- | --- | --- | --- | --- | --- | --- | --- |
| top_20 | 2016 | under_1 | Business Services | 88 | 28 | 88 | 28 |
| l1_selected | 2016 | under_1 | Business Services | 88 | 28 | 88 | 28 |
| top_20 | 2017 | under_1 | Telecommunications | 124 | 40 | 124 | 40 |
| l1_selected | 2017 | under_1 | Telecommunications | 124 | 40 | 124 | 40 |
| top_20 | 2016 | under_1 | Retailing | 132 | 47 | 132 | 47 |
| l1_selected | 2016 | under_1 | Retailing | 132 | 47 | 132 | 47 |

- [Seed sensitivity](tables/seed_sensitivity.csv)
- [Full sector and issuer retention audit](tables/undersampling_coverage.csv)

## 7. Synthetic Minority Oversampling Assessment

The one-hot matrix contains binary indicators, integer investor and round counts, and related
financial values. Ordinary interpolation can create fractional indicators or counts.
SMOTENC handles nominal categories before encoding but does not enforce chronological consistency,
structural missingness, integer accounting or matching monetary ratios with their source amounts.
The historical inputs are aggregates of prior issuer filings. Reconstructing a coherent synthetic
issuer trajectory would require a separately validated generative model. No synthetic rows were
generated. Minority counts are sufficient for five neighbors, so data integrity is the constraint.
[SMOTENC documentation](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html)

## 8. Experimental Results

There are 56 primary internal fits,
16 seed-sensitivity fits and
two new full-train fits. AP is the primary ranking metric. F2 gives recall four times the weight
of precision in their weighted harmonic mean. Confusion and threshold metrics use 0.5.

| model | experiment | average_precision | roc_auc | precision | recall | f1 | f2 | brier | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost_full_standard_no_year | standard | 0.5326 | 0.7911 | 0.6198 | 0.2590 | 0.3654 | 0.2932 | 0.1445 | 857 | 3996 |
| l1_selected_tuned | standard | 0.5321 | 0.7918 | 0.6094 | 0.2577 | 0.3623 | 0.2914 | 0.1445 | 891 | 4003 |
| l1_selected_rebalanced | under_0.75 | 0.5297 | 0.7896 | 0.4217 | 0.7024 | 0.5270 | 0.6199 | 0.1698 | 5194 | 1605 |
| top_20_tuned | standard | 0.5296 | 0.7898 | 0.6299 | 0.2342 | 0.3414 | 0.2678 | 0.1447 | 742 | 4130 |
| top_20_rebalanced | weight_1.25 | 0.5294 | 0.7898 | 0.5657 | 0.3289 | 0.4160 | 0.3590 | 0.1476 | 1362 | 3619 |
| full_standard | standard | 0.5060 | 0.7775 | 0.6104 | 0.2092 | 0.3116 | 0.2408 | 0.1484 | 720 | 4265 |
| dummy_prior | standard | 0.2364 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1812 | 0 | 5393 |

## 9. Precision-Recall Trade-off

top_20_rebalanced changes validation AP by -0.0002, Brier by +0.0029, and false positives by +620. l1_selected_rebalanced changes validation AP by -0.0024, Brier by +0.0253, and false positives by +4,303. Changes at a fixed threshold combine movement of the score scale and changes in
ranking. A higher recall from weighting or resampling alone does not establish a useful ranking gain.

## 10. Matched Operating Point Analysis

For each recall floor, the cutoff is the highest observed score threshold attaining it. Ties remain
intact. Precision matching minimizes the absolute discrepancy, then favors higher recall and
higher cutoff. There is no interpolation between attainable decisions. Actual achieved levels and
departures from targets are reported. These points are exploratory on the main validation.

| model | target | threshold | recall | precision | fpr | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- |
| top_20_tuned | 0.3000 | 0.4626 | 0.3000 | 0.5856 | 0.0657 | 1145.0000 | 3775.0000 |
| top_20_tuned | 0.5000 | 0.3741 | 0.5001 | 0.4772 | 0.1697 | 2955.0000 | 2696.0000 |
| top_20_tuned | 0.7000 | 0.3232 | 0.7002 | 0.4228 | 0.2959 | 5154.0000 | 1617.0000 |
| top_20_tuned | 0.8000 | 0.2804 | 0.8001 | 0.3958 | 0.3782 | 6587.0000 | 1078.0000 |
| top_20_tuned | 0.9000 | 0.2116 | 0.9001 | 0.3679 | 0.4788 | 8339.0000 | 539.0000 |
| l1_selected_tuned | 0.3000 | 0.4729 | 0.3000 | 0.5831 | 0.0664 | 1157.0000 | 3775.0000 |
| l1_selected_tuned | 0.5000 | 0.3859 | 0.5001 | 0.4830 | 0.1657 | 2887.0000 | 2696.0000 |
| l1_selected_tuned | 0.7000 | 0.3199 | 0.7002 | 0.4266 | 0.2914 | 5076.0000 | 1617.0000 |
| l1_selected_tuned | 0.8000 | 0.2724 | 0.8001 | 0.3980 | 0.3747 | 6527.0000 | 1078.0000 |
| l1_selected_tuned | 0.9000 | 0.2007 | 0.9001 | 0.3680 | 0.4785 | 8335.0000 | 539.0000 |
| l1_selected_rebalanced | 0.3000 | 0.6611 | 0.3000 | 0.5852 | 0.0659 | 1147.0000 | 3775.0000 |
| l1_selected_rebalanced | 0.5000 | 0.5767 | 0.5001 | 0.4762 | 0.1703 | 2967.0000 | 2696.0000 |
| l1_selected_rebalanced | 0.7000 | 0.5015 | 0.7002 | 0.4230 | 0.2957 | 5151.0000 | 1617.0000 |
| l1_selected_rebalanced | 0.8000 | 0.4367 | 0.8001 | 0.3955 | 0.3786 | 6595.0000 | 1078.0000 |
| l1_selected_rebalanced | 0.9000 | 0.3388 | 0.9001 | 0.3674 | 0.4798 | 8357.0000 | 539.0000 |
| top_20_rebalanced | 0.3000 | 0.5170 | 0.3000 | 0.5841 | 0.0661 | 1152.0000 | 3775.0000 |
| top_20_rebalanced | 0.5000 | 0.4268 | 0.5001 | 0.4804 | 0.1675 | 2917.0000 | 2696.0000 |
| top_20_rebalanced | 0.7000 | 0.3737 | 0.7002 | 0.4222 | 0.2967 | 5168.0000 | 1617.0000 |
| top_20_rebalanced | 0.8000 | 0.3285 | 0.8001 | 0.3975 | 0.3754 | 6539.0000 | 1078.0000 |
| top_20_rebalanced | 0.9000 | 0.2476 | 0.9001 | 0.3670 | 0.4806 | 8371.0000 | 539.0000 |

| model | target | delta_precision | delta_fpr | delta_fp | delta_fn |
| --- | --- | --- | --- | --- | --- |
| top_20_rebalanced | 0.3000 | -0.0015 | 0.0004 | 7.0000 | 0.0000 |
| top_20_rebalanced | 0.5000 | 0.0032 | -0.0022 | -38.0000 | 0.0000 |
| top_20_rebalanced | 0.7000 | -0.0007 | 0.0008 | 14.0000 | 0.0000 |
| top_20_rebalanced | 0.8000 | 0.0018 | -0.0028 | -48.0000 | 0.0000 |
| top_20_rebalanced | 0.9000 | -0.0009 | 0.0018 | 32.0000 | 0.0000 |
| l1_selected_rebalanced | 0.3000 | 0.0021 | -0.0006 | -10.0000 | 0.0000 |
| l1_selected_rebalanced | 0.5000 | -0.0068 | 0.0046 | 80.0000 | 0.0000 |
| l1_selected_rebalanced | 0.7000 | -0.0036 | 0.0043 | 75.0000 | 0.0000 |
| l1_selected_rebalanced | 0.8000 | -0.0025 | 0.0039 | 68.0000 | 0.0000 |
| l1_selected_rebalanced | 0.9000 | -0.0006 | 0.0013 | 22.0000 | 0.0000 |

top_20_tuned reaches the intervention's recall at cutoff 0.4461, with 1,351 false positives versus 1,362. l1_selected_tuned reaches the intervention's recall at cutoff 0.3188, with 5,113 false positives versus 5,194. The full internal operating points cover each primary intervention.

- [Internal matched operating points](tables/internal_matched_points.csv)
- [Standard scores at the intervention's 0.5 recall](tables/fixed_recall_comparison.csv)

## 11. Probability Calibration

| model | positive_rate | mean_probability | brier | log_loss |
| --- | --- | --- | --- | --- |
| xgboost_full_standard_no_year | 0.2364 | 0.2486 | 0.1445 | 0.4350 |
| l1_selected_tuned | 0.2364 | 0.2517 | 0.1445 | 0.4350 |
| l1_selected_rebalanced | 0.2364 | 0.3739 | 0.1698 | 0.4936 |
| top_20_tuned | 0.2364 | 0.2526 | 0.1447 | 0.4366 |
| top_20_rebalanced | 0.2364 | 0.2865 | 0.1476 | 0.4436 |
| full_standard | 0.2364 | 0.2252 | 0.1484 | 0.4508 |
| dummy_prior | 0.2364 | 0.2623 | 0.1812 | 0.5487 |

Reliability diagrams and approximate quantile bins compare predicted and observed filing rates.
Sampling changes the training prior and weighting changes the loss, so raw candidate scores require
calibration assessment. No calibration mapping was fitted.

## 12. Financial Decision Cost Analysis

A false positive is a flagged issuer without an observed eligible filing. A false negative is
an observed eligible filing that the decision rule missed. Each illustrative loss is
(FP + r × FN) divided by validation filings, where r is the assumed FN-to-FP cost ratio.
Costs are hypothetical and do not represent measured investment losses. Each entry below is
the best observed cost on this validation across attainable thresholds. The threshold optimizer
uses the same validation and the minima are descriptive.

| model | 1 | 2 | 5 | 10 |
| --- | --- | --- | --- | --- |
| l1_selected_rebalanced | 0.2110 | 0.3602 | 0.4724 | 0.5269 |
| l1_selected_tuned | 0.2123 | 0.3565 | 0.4737 | 0.5242 |
| top_20_rebalanced | 0.2122 | 0.3613 | 0.4741 | 0.5274 |
| top_20_tuned | 0.2120 | 0.3608 | 0.4753 | 0.5266 |

## 13. Temporal Generalization

| model | group | n | positive_rate | average_precision | recall | precision | brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| top_20_tuned | 2020 | 9824 | 0.2629 | 0.5763 | 0.2482 | 0.6848 | 0.1507 |
| l1_selected_tuned | 2020 | 9824 | 0.2629 | 0.5809 | 0.2787 | 0.6660 | 0.1498 |
| l1_selected_rebalanced | 2020 | 9824 | 0.2629 | 0.5759 | 0.7259 | 0.4696 | 0.1693 |
| top_20_rebalanced | 2020 | 9824 | 0.2629 | 0.5763 | 0.3453 | 0.6186 | 0.1517 |
| top_20_tuned | 2021 | 12987 | 0.2164 | 0.4898 | 0.2214 | 0.5819 | 0.1402 |
| l1_selected_tuned | 2021 | 12987 | 0.2164 | 0.4898 | 0.2384 | 0.5583 | 0.1405 |
| l1_selected_rebalanced | 2021 | 12987 | 0.2164 | 0.4898 | 0.6808 | 0.3834 | 0.1702 |
| top_20_rebalanced | 2021 | 12987 | 0.2164 | 0.4896 | 0.3139 | 0.5207 | 0.1445 |

The complete subgroup table reports issuer overlap, prior observable history and sectors with
sufficient class counts. Year-to-year AP reflects prevalence and ranking changes jointly.

## 14. Statistical Uncertainty

300 paired CIK bootstrap draws retain all observations of a sampled issuer.
Matched-recall thresholds are recomputed inside each draw. The intervals condition on the fixed
models and on a validation set already used in development. They omit refitting and time-wide
shocks. Zero-crossing does not establish equivalence.

| model_or_contrast | metric | ci_lower | ci_upper |
| --- | --- | --- | --- |
| top_20_rebalanced minus top_20_tuned | roc_auc | -0.0003 | 0.0004 |
| top_20_rebalanced minus top_20_tuned | average_precision | -0.0010 | 0.0006 |
| top_20_rebalanced minus top_20_tuned | f1 | 0.0655 | 0.0843 |
| top_20_rebalanced minus top_20_tuned | brier | 0.0025 | 0.0034 |
| l1_selected_rebalanced minus l1_selected_tuned | roc_auc | -0.0035 | -0.0008 |
| l1_selected_rebalanced minus l1_selected_tuned | average_precision | -0.0053 | 0.0003 |
| l1_selected_rebalanced minus l1_selected_tuned | f1 | 0.1471 | 0.1800 |
| l1_selected_rebalanced minus l1_selected_tuned | brier | 0.0236 | 0.0271 |
| top_20_rebalanced minus top_20_tuned | precision_at_recall_0.3 | -0.0060 | 0.0067 |
| top_20_rebalanced minus top_20_tuned | precision_at_recall_0.5 | -0.0016 | 0.0072 |
| top_20_rebalanced minus top_20_tuned | precision_at_recall_0.7 | -0.0031 | 0.0019 |
| top_20_rebalanced minus top_20_tuned | precision_at_recall_0.8 | -0.0010 | 0.0034 |
| top_20_rebalanced minus top_20_tuned | precision_at_recall_0.9 | -0.0023 | 0.0011 |
| l1_selected_rebalanced minus l1_selected_tuned | precision_at_recall_0.3 | -0.0134 | 0.0155 |
| l1_selected_rebalanced minus l1_selected_tuned | precision_at_recall_0.5 | -0.0181 | 0.0015 |
| l1_selected_rebalanced minus l1_selected_tuned | precision_at_recall_0.7 | -0.0093 | 0.0018 |
| l1_selected_rebalanced minus l1_selected_tuned | precision_at_recall_0.8 | -0.0071 | 0.0017 |
| l1_selected_rebalanced minus l1_selected_tuned | precision_at_recall_0.9 | -0.0032 | 0.0020 |

## 15. Computational Efficiency

| model | fit_seconds | prediction_seconds | leaves |
| --- | --- | --- | --- |
| xgboost_full_standard_no_year | 6.4287 | 0.0727 | 8443.0000 |
| l1_selected_tuned | 2.5670 | 0.0415 | 2514.0000 |
| l1_selected_rebalanced | 1.8974 | 0.0325 | 2207.0000 |
| top_20_tuned | 2.5796 | 0.0337 | 3651.0000 |
| top_20_rebalanced | 2.5705 | 0.0395 | 4022.0000 |
| full_standard | NA | NA | NA |
| dummy_prior | 0.0027 | 0.0012 | NA |

Training times concern the estimator on encoded data. Resampling time is reported separately.
Oversampling adds duplicates and undersampling trades computation for reduced coverage.

## 16. Selected Models

The selected intervention for each recipe maximizes internal mean AP within a predeclared
0.001 tolerance. Within the band, lower Brier, lower fold AP variability,
fewer leaves, shorter training time and name order resolve ties. The standard remains a fixed
reference. Candidate recipes were frozen before evaluating the main validation.

| recipe | method | experiment | average_precision | brier | recall | precision |
| --- | --- | --- | --- | --- | --- | --- |
| l1_selected | over | over_0.5 | 0.5412 | 0.1551 | 0.4246 | 0.5309 |
| l1_selected | under | under_0.75 | 0.5444 | 0.1696 | 0.6486 | 0.4536 |
| l1_selected | weight | weight_1.25 | 0.5411 | 0.1552 | 0.4305 | 0.5273 |
| top_20 | over | over_0.5 | 0.5418 | 0.1550 | 0.4023 | 0.5368 |
| top_20 | under | under_0.5 | 0.5436 | 0.1548 | 0.4056 | 0.5401 |
| top_20 | weight | weight_1.25 | 0.5441 | 0.1548 | 0.4147 | 0.5400 |

## 17. Limitations

Only two internal windows and two main validation years are available. Sector and firm mix vary
with time. Matched thresholds and hypothetical costs were assessed on the reused main validation.
Point differences around score ties and finite-support boundaries can be noisy.

## 18. Recommendations for Calibration and Threshold Optimization

Use the standard tuned L1 and compact Top-20 as the primary probability candidates unless the
paired matched-recall results show a consistent advantage for an intervention. Estimate any
calibration mapping or operational threshold with a purged chronological design. Keep the
2024 reserve untouched until the full decision rule is fixed.

## 19. Conclusion

The point estimates do not show an AP gain from the selected interventions. top_20_rebalanced changes validation AP by -0.0002, Brier by +0.0029, and false positives by +620. l1_selected_rebalanced changes validation AP by -0.0024, Brier by +0.0253, and false positives by +4,303. Matched operating points determine whether a different threshold on the
standard scorer can reproduce the practical precision–recall trade-off.

- [Internal experiments](tables/internal_cv_results.csv)
- [Model comparison](tables/model_comparison.csv)
- [Matched operating points](tables/matched_operating_points.csv)
- [Cost scenarios](tables/cost_scenarios.csv)
- [Grouped confidence intervals](tables/confidence_intervals.csv)
