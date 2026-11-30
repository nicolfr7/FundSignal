# Data cleaning and preprocessing

## Builder verification and split

The restored builder was replayed in memory from merged SEC filings and the checked archive manifest.
It matched all 61 comparisons. The target comparison covered 70,746 development rows.
The restricted replay generated labels only for train and validation anchor windows. The existing test
labels were excluded at ingestion. The source CSV and raw SEC files were read-only.

The builder filters initial non-amended equity filings with positive sales, an eligible first-sale date,
a primary CIK and an offering file number. It excludes funds and business combinations. It deduplicates
by CIK and file number using the earliest filing, with accession as a same-day tie-breaker. The seven
historical fields use preceding issuer-days. Multiple offerings on the previous day make the individual
last amount and growth undefined. Same-day multi-offering anchors are excluded while their filings still
contribute to later histories. The label is the next eligible issuer-day within 24 calendar months,
inclusive, with full follow-up. Offerings during purge periods can contribute to later anchors if already filed.

- train | 47,935 rows | 2013-01-02 to 2017-12-29 | latest horizon ends 2019-12-29
- purge_before_validation | 21,325 rows | 2018-01-02 to 2019-12-31 | latest horizon ends 2021-12-31
- validation | 22,811 rows | 2020-01-02 to 2021-12-30 | latest horizon ends 2023-12-30
- purge_before_test | 22,225 rows | 2022-01-03 to 2023-12-29 | latest horizon ends 2025-12-29
- test | 7,006 rows | 2024-01-02 to 2024-09-27 | latest horizon ends 2026-09-27

The last train horizon precedes the first validation boundary. The last validation horizon precedes
the test boundary. Duplicate full inputs, accessions, CIK and file-number pairs, and CIK and anchor-day
pairs were checked. Each check found zero duplicates.

## Domain rules

- investor_counts_inconsistent | 114 rows.
- positive_sales_zero_investors | 1,085 rows.
- commission_share_above_one | 695 rows.
- amounts_inconsistent | 0 rows.
- invalid_current_value | 114 rows.
- invalid_history_value | 0 rows.
- previous_day_ambiguous | 777 rows.

Counts are across all chronological groups, including purges, and can overlap. Detailed counts are
available by split and rule. Negative domain values, non-finite inputs, non-integral counts, invalid
flags, ages over 200 and inconsistent dependent counts become missing before imputation.
The growth ratio can be negative down to -1. Numeric shares are recalculated from cleaned inputs.
For inconsistent investor totals the nonaccredited count and derived share are treated as unknown.
The total investor count is retained as reported. If the count contradicts the disclosure flag,
the flag is also treated as unknown. A positive flag with a count of zero is valid because the flag
also covers prospective sales and the count concerns investors who have already invested.
There is no independent accredited-investor-count field.
[SEC Form D, items 14 and 15](https://www.sec.gov/about/forms/formd.pdf)

Reported positive sales with zero investors, commissions above the sold amount and conflicting offer
amounts receive indicators. A zero investor denominator makes per-investor ratios inapplicable.
Commissions above sales can reflect timing, so the reported commission and ratio remain available.
An inconsistent amount balance masks the remaining amount, while a sale above the offered amount
masks the completion ratio. Reported financial extremes are retained. Train P99 and split maxima
are reported for review. Maximum sold and offered amounts reach USD 104,999,999,994
and USD 640,000,790,000. They match the replayed filing values and are retained as reported.
SEC filings measure reported capital at filing time and the economic identity
of offerings spread across distinct file numbers remains unverified.

## Missing values and transforms

Where a denominator is zero or preceding financing is absent, an inapplicable numeric field receives
a deterministic zero and an applicability indicator. The history configuration distinguishes no observed
prior funding, ambiguity in the last day, and otherwise unknown inputs. The previous-day ambiguity
flag relies on the verified builder convention. Unknown numerical values use the training median on the
working representation, including structural zeros where present. An all-missing train column receives
zero. Unknown binary flags use a dedicated -1 value. Selected numeric fields have unknown indicators.
Missing categories, explicit revenue refusals, pooled rare categories, and previously unseen categories
remain distinct. Categories are normalized for whitespace and case. Variants at 1, 10, the configured
30, and 100 training rows were assessed by category counts. The configured
threshold is fixed using training counts and introduces no validation or outcome tuning.

Linear pipelines substitute log1p for the two previously logged amounts and six assessed non-negative
financial variables. Days since the previous round remains on its original scale because log1p did not
reduce absolute skew on the training observations where the delay applies. The raw and log representations never coexist. Linear continuous
features receive standardization after imputation. Indicators and encoded categories remain unscaled.
Tree pipelines keep raw numerical values and omit scaling. The signed growth ratio is retained in its
original representation. No winsorization, resampling, classifier training, or definitive selection was applied.

## Configurations and outputs

- full, linear | 44 candidates to 66 engineered fields to 248 encoded columns.
- full, tree | 44 candidates to 66 engineered fields to 248 encoded columns.
- reduced, linear | 44 candidates to 60 engineered fields to 242 encoded columns.
- reduced, tree | 44 candidates to 60 engineered fields to 242 encoded columns.
- no_history, linear | 44 candidates to 49 engineered fields to 231 encoded columns.
- no_history, tree | 44 candidates to 49 engineered fields to 231 encoded columns.

With filing year enabled, full uses 42 source representations after consolidating two raw/log pairs. Added indicators capture quality and missingness.
Reduced also drops commission share, nonaccredited investor share, and days since first observed round.
No-history excludes all seven historical source variables and all history-derived indicators, while
retaining current-filing signals. Filing year is included.
All configurations exclude accession, CIK, file number, filing date and target from model inputs.

Each saved matrix is sparse and row-aligned to its split metadata. Test receives matrices and identifier
metadata only. Development labels are separate from identifiers and predictors. Fit the unfitted factory
inside each future chronological cross-validation fold. The saved artifacts use a single 2013–2017 fit
for the declared development and test splits.

- [Per-feature decisions](feature_configurations.csv)
- [Ordered encoded columns](encoded_features.csv)
- [Matrix dimensions](dimensions.csv)
- [Cleaning rule counts](cleaning_summary.csv)
- [Filing replay comparisons](builder_verification.csv)
- [Extreme values by split](financial_extremes.csv)
- [Training transformation diagnostics](feature_transformations.csv)
- [Training-only rarity analysis](rare_categories.csv)
