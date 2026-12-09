"""Verify the SEC builder and create leakage-safe preprocessing artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

import research.data_preparation.build_ml_dataset as builder
from research.data_preparation.preprocessing import (
    CANDIDATES, CATEGORICAL, CONFIGURATIONS,
    EXISTING_LOGS, HISTORY, LOG_CANDIDATES, LOG_LINEAR, MODES, REDUCED_REMOVALS, FundingCategories,
    clean_frame, feature_plan, make_preprocessor,
)

ROOT = Path(__file__).resolve().parents[2]
SEC = ROOT / "sec_form_d"
CONFIG = ROOT / "configs" / "preprocessing_config.json"
REPORTS = ROOT / "reports" / "preprocessing"
ARTIFACTS = ROOT / "artifacts" / "preprocessing"
DEVELOPMENT = ("train", "validation")
MODEL_SPLITS = (*DEVELOPMENT, "test")
ID, TARGET = builder.ID, builder.TARGET


def load_config(path=CONFIG):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def split_rows(dates, config, coverage):
    """Use label maturity strictly before the next evaluation anchor."""
    validation = pd.Timestamp(config["validation_start"])
    test = pd.Timestamp(config["test_start"])
    deadline = dates + pd.DateOffset(months=config["horizon_months"])
    if dates.isna().any() or deadline.gt(coverage).any():
        raise ValueError("Missing anchor dates or insufficient observed follow-up.")
    labels = np.select(
        [dates.ge(test), dates.ge(validation) & deadline.lt(test), dates.ge(validation), deadline.lt(validation)],
        ["test", "validation", "purge_before_test", "train"],
        default="purge_before_validation",
    )
    return pd.Series(labels, index=dates.index, name="split")


def load_model_data(dataset, config, coverage):
    """Read test features and identifiers, then read labels for development only."""
    schema = set(pd.read_csv(dataset, nrows=0).columns)
    if schema != {*ID, *CANDIDATES, TARGET}:
        raise ValueError("Unexpected dataset schema.")
    frame = pd.read_csv(dataset, usecols=lambda c: c != TARGET,
                        dtype={c: "string" for c in [*ID[:3], *CATEGORICAL]}, parse_dates=["filing_date"])
    ids = frame.loc[:, ID].copy()
    if ids.isna().any().any() or ids.accession_number.duplicated().any():
        raise ValueError("Missing identifiers or duplicated accession numbers.")
    if frame.duplicated().any() or ids.duplicated(["cik", "file_number"]).any() or ids.duplicated(["cik", "filing_date"]).any():
        raise ValueError("Duplicate filing, offering or issuer-day found.")
    if not ids.filing_date.is_monotonic_increasing:
        raise ValueError("The source rows must be in chronological order.")
    ids["split"] = split_rows(ids.filing_date, config, coverage)
    counts = ids.split.value_counts().to_dict()
    if counts != config["expected_rows"]:
        raise ValueError(f"Unexpected split sizes: {counts}")
    for name, boundary in [("train", config["validation_start"]), ("validation", config["test_start"])]:
        dates = ids.loc[ids.split.eq(name), "filing_date"]
        if (dates + pd.DateOffset(months=config["horizon_months"])).max() >= pd.Timestamp(boundary):
            raise ValueError(f"Label purge failed for {name}.")
    developed = ids.split.isin(DEVELOPMENT).to_numpy()
    selected = pd.read_csv(
        dataset, usecols=["accession_number", TARGET], dtype={"accession_number": "string"},
        nrows=int(developed.sum()), skiprows=lambda row: row > 0 and (row > len(developed) or not developed[row - 1]),
    )
    if not selected.accession_number.reset_index(drop=True).equals(ids.loc[developed, "accession_number"].reset_index(drop=True)):
        raise ValueError("Development labels and feature rows do not align.")
    if not selected[TARGET].isin([0, 1]).all():
        raise ValueError("Development contains invalid binary outcomes.")
    labels = pd.Series(selected[TARGET].to_numpy(), index=ids.index[developed], name=TARGET)
    return frame.loc[:, list(CANDIDATES)], ids, labels


def verify_builder(X, ids, labels, config, summary, report_dir):
    """Replay the restored production rules in memory with holdout labels disabled."""
    raw, start, coverage = builder.load(SEC / "output")
    validation = pd.Timestamp(config["validation_start"])
    test = pd.Timestamp(config["test_start"])
    horizon = pd.DateOffset(months=config["horizon_months"])
    windows = [(pd.Timestamp(summary["eligible_from"]), validation - horizon), (validation, test - horizon)]
    reconstructed, _, audit = builder.build(raw, start, coverage, summary["history_years"],
                                             summary["exclude_real_estate"], label_windows=windows)
    comparisons = []
    for key in ["raw_filings", "coverage_start", "conservative_coverage_end", "initial_filings",
                "new_nonfund_equity_filings", "positive_new_equity_filings_before_dedup",
                "distinct_observed_offerings", "eligible_from", "last_eligible_date", "ml_rows",
                "unique_ml_ciks", "feature_count"]:
        comparisons.append((key, "builder metadata", 1, int(audit[key] != summary[key])))
    if set(reconstructed.accession_number) != set(ids.accession_number):
        raise ValueError("The replayed filing set differs from the source dataset.")
    reconstructed = reconstructed.set_index("accession_number").reindex(ids.accession_number).reset_index()
    if reconstructed.loc[~ids.index.isin(labels.index), TARGET].notna().any():
        raise ValueError("Replay computed unauthorized labels.")
    for name in [*ID, *CANDIDATES, TARGET]:
        if name == TARGET:
            left, right = labels, reconstructed.loc[labels.index, TARGET]
        else:
            left = ids[name] if name in ID else X[name]
            right = reconstructed[name]
        if pd.api.types.is_numeric_dtype(left):
            equal = np.isclose(left.to_numpy(dtype=float, na_value=np.nan), right.to_numpy(dtype=float, na_value=np.nan),
                               rtol=1e-9, atol=1e-7, equal_nan=True)
        else:
            equal = (left.eq(right) | (left.isna() & right.isna())).fillna(False)
        comparisons.append((name, "development labels" if name == TARGET else "all anchors",
                            len(left), int((~equal).sum())))
    result = pd.DataFrame(comparisons, columns=["check", "scope", "compared", "mismatches"])
    result.to_csv(report_dir / "builder_verification.csv", index=False)
    if result.mismatches.any():
        raise ValueError("Builder replay found unexpected mismatches. See builder_verification.csv.")
    return result


def range_summary(X, ids):
    """Report extremes by split using train P99 as a descriptive reference."""
    train = ids.split.eq("train")
    variables = ["amount_sold", "offering_amount", "amount_remaining", "minimum_investment",
                 "average_investment", "previous_reported_funding", "investor_count", "sales_commission"]
    thresholds = X.loc[train, variables].replace([np.inf, -np.inf], np.nan).quantile(.99)
    rows = []
    for split, indexes in ids.groupby("split").groups.items():
        for name, threshold in thresholds.items():
            values = X.loc[indexes, name].replace([np.inf, -np.inf], np.nan)
            rows.append((split, name, threshold, values.max(), int(values.gt(threshold).sum())))
    return pd.DataFrame(rows, columns=["split", "feature", "train_p99", "maximum", "above_train_p99"])


def log_evaluation(clean_train):
    rows = []
    for name, log_name in LOG_CANDIDATES.items():
        valid = clean_train[name].dropna()
        # Exclude encoded structural zeros to describe applicable observations only.
        if name in ("days_since_last_round", "previous_average_round_amount", "previous_single_round_amount", "average_investment"):
            valid = valid.loc[valid.gt(0)]
        rows.append((name, log_name, len(valid), valid.skew(), np.log1p(valid).skew(), valid.max(), name in LOG_LINEAR))
    return pd.DataFrame(rows, columns=["raw_feature", "log_candidate", "train_n", "raw_skew", "log1p_skew", "raw_maximum", "use_log_in_linear"])


def split_overview(ids, horizon_months):
    summary = ids.groupby("split", sort=False).agg(
        rows=("cik", "size"), issuers=("cik", "nunique"), first_date=("filing_date", "min"),
        last_date=("filing_date", "max"),
    ).reset_index()
    summary["last_label_deadline"] = summary.last_date + pd.DateOffset(months=horizon_months)
    summary["model_labels_exported"] = summary.split.isin(DEVELOPMENT)
    return summary


def export_pipelines(X, ids, config, output):
    dimensions, feature_rows, rarity_rows, encoded_rows = [], [], [], []
    fit_rows = ids.split.eq("train")
    train = X.loc[fit_rows]
    for configuration in CONFIGURATIONS:
        for mode in MODES:
            identifier = f"{configuration}_{mode}"
            pipeline = make_preprocessor(configuration, mode, min_count=config["rare_min_count"],
                                         include_filing_year=config["include_filing_year"])
            pipeline.fit(train)
            names = pipeline.get_feature_names_out()
            if len(names) != len(set(names)) or any(name.split("__", 1)[-1] in {*ID, TARGET} for name in names):
                raise ValueError(f"Invalid encoded feature names for {identifier}.")
            joblib.dump(pipeline, output / f"{identifier}.joblib", compress=3)
            loaded = joblib.load(output / f"{identifier}.joblib")
            sample = train.head(5)
            np.testing.assert_allclose(loaded.transform(sample).toarray(), pipeline.transform(sample).toarray())
            encoded_rows.extend((configuration, mode, i, name) for i, name in enumerate(names))
            plan = feature_plan(configuration, mode, config["include_filing_year"])
            for destination, source in plan.items():
                reason = ("log1p substitution" if destination != source else
                          "point-in-time derived quality or missingness indicator" if source not in CANDIDATES else
                          "retained source representation")
                feature_rows.append((configuration, mode, source, destination, "included", reason))
            for source in CANDIDATES:
                if source in plan.values():
                    continue
                reason = ("duplicate monotone transform; mode chooses a single representation" if source in EXISTING_LOGS else
                          REDUCED_REMOVALS[source] if configuration == "reduced" and source in REDUCED_REMOVALS else
                          "history ablation" if source in HISTORY else "optional filing-year exclusion")
                feature_rows.append((configuration, mode, source, "", "excluded", reason))
            for split in MODEL_SPLITS:
                subset = X.loc[ids.split.eq(split)]
                matrix = pipeline.transform(subset).tocsr()
                if matrix.shape != (len(subset), len(names)) or not np.isfinite(matrix.data).all():
                    raise ValueError(f"Invalid transformed matrix for {identifier}/{split}.")
                sparse.save_npz(output / f"{identifier}_{split}.npz", matrix)
                dimensions.append((configuration, mode, split, len(subset), subset.shape[1], len(plan), len(names)))
            if configuration == "full" and mode == "linear":
                encoder = pipeline.named_steps["encode"].named_transformers_["category"]
                normalized = encoder._normalize(train.loc[:, list(CATEGORICAL)])
                for name in CATEGORICAL:
                    counts = normalized[name].value_counts()
                    for threshold in [1, 10, config["rare_min_count"], 100]:
                        rare = counts.loc[counts.lt(threshold)]
                        if name == "revenue_range":
                            rare = rare.drop(FundingCategories.REFUSED, errors="ignore")
                        rarity_rows.append((name, threshold, len(counts), len(rare), int(rare.sum())))
                probe = train.iloc[[0]].copy()
                probe["industry"] = "unseen industry category for preprocessing check"
                mapped = encoder._encode_levels(probe.loc[:, list(CATEGORICAL)])
                if mapped.industry.item() != FundingCategories.UNKNOWN:
                    raise ValueError("Unseen category was not routed to the unknown bucket.")
                pipeline.transform(probe)
    return {
        "dimensions": pd.DataFrame(dimensions, columns=["configuration", "mode", "split", "rows", "raw_candidates",
                                                        "engineered_features", "encoded_features"]),
        "feature_configurations": pd.DataFrame(feature_rows, columns=["configuration", "mode", "source", "feature",
                                                                      "status", "reason"]),
        "rare_categories": pd.DataFrame(rarity_rows, columns=["feature", "train_min_count", "observed_levels",
                                                             "pooled_levels", "pooled_train_rows"]),
        "encoded_features": pd.DataFrame(encoded_rows, columns=["configuration", "mode", "column_index", "feature"]),
    }


def export_report(output, overview, tables, cleaning, replay, config):
    sizes = "\n".join(f"- {r.split} | {r.rows:,} rows | {r.first_date.date()} to {r.last_date.date()} | "
                      f"latest horizon ends {r.last_label_deadline.date()}" for r in overview.itertuples())
    widths = "\n".join(f"- {r.configuration}, {r.mode} | 44 candidates to {r.engineered_features} "
                        f"engineered fields to {r.encoded_features} encoded columns."
                        for r in tables["dimensions"].query("split == 'train'").itertuples())
    key_rules = [
        "indicator:investor_counts_inconsistent", "indicator:positive_sales_zero_investors",
        "indicator:commission_share_above_one", "indicator:amounts_inconsistent",
        "indicator:invalid_current_value", "indicator:invalid_history_value", "indicator:previous_day_ambiguous",
    ]
    totals = cleaning.groupby("rule").rows.sum()
    rule_lines = "\n".join(f"- {rule.partition(':')[2]} | {int(totals[rule]):,} rows." for rule in key_rules)
    maxima = tables["financial_extremes"].groupby("feature").maximum.max()
    target_n = replay.loc[replay.check.eq(TARGET), "compared"].item()
    report = f"""# Data cleaning and preprocessing

## Builder verification and split

The restored builder was replayed in memory from merged SEC filings and the checked archive manifest.
It matched all {len(replay)} comparisons. The target comparison covered {target_n:,} development rows.
The restricted replay generated labels only for train and validation anchor windows. The existing test
labels were excluded at ingestion. The source CSV and raw SEC files were read-only.

The builder filters initial non-amended equity filings with positive sales, an eligible first-sale date,
a primary CIK and an offering file number. It excludes funds and business combinations. It deduplicates
by CIK and file number using the earliest filing, with accession as a same-day tie-breaker. The seven
historical fields use preceding issuer-days. Multiple offerings on the previous day make the individual
last amount and growth undefined. Same-day multi-offering anchors are excluded while their filings still
contribute to later histories. The label is the next eligible issuer-day within 24 calendar months,
inclusive, with full follow-up. Offerings during purge periods can contribute to later anchors if already filed.

{sizes}

The last train horizon precedes the first validation boundary. The last validation horizon precedes
the test boundary. Duplicate full inputs, accessions, CIK and file-number pairs, and CIK and anchor-day
pairs were checked. Each check found zero duplicates.

## Domain rules

{rule_lines}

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
are reported for review. Maximum sold and offered amounts reach USD {maxima['amount_sold']:,.0f}
and USD {maxima['offering_amount']:,.0f}. They match the replayed filing values and are retained as reported.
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
{config['rare_min_count']}, and 100 training rows were assessed by category counts. The configured
threshold is fixed using training counts and introduces no validation or outcome tuning.

Linear pipelines substitute log1p for the two previously logged amounts and six assessed non-negative
financial variables. Days since the previous round remains on its original scale because log1p did not
reduce absolute skew on the training observations where the delay applies. The raw and log representations never coexist. Linear continuous
features receive standardization after imputation. Indicators and encoded categories remain unscaled.
Tree pipelines keep raw numerical values and omit scaling. The signed growth ratio is retained in its
original representation. No winsorization, resampling, classifier training, or definitive selection was applied.

## Configurations and outputs

{widths}

With filing year enabled, full uses 42 source representations after consolidating two raw/log pairs. Added indicators capture quality and missingness.
Reduced also drops commission share, nonaccredited investor share, and days since first observed round.
No-history excludes all seven historical source variables and all history-derived indicators, while
retaining current-filing signals. Filing year is {'included' if config['include_filing_year'] else 'excluded'}.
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
"""
    (output / "preprocessing_report.md").write_text(report, encoding="utf-8")


def run(*, config_path=CONFIG, report_dir=REPORTS, artifact_dir=ARTIFACTS, exclude_filing_year=False):
    config = load_config(config_path)
    if exclude_filing_year:
        config["include_filing_year"] = False
    summary = json.loads((SEC / "ml" / "ml_summary.json").read_text(encoding="utf-8"))
    coverage = pd.Timestamp(summary["conservative_coverage_end"])
    report_dir, artifact_dir = Path(report_dir), Path(artifact_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    X, ids, labels = load_model_data(SEC / "ml" / "funding_ml_dataset.csv.gz", config, coverage)
    replay = verify_builder(X, ids, labels, config, summary, report_dir)
    overview = split_overview(ids, config["horizon_months"])
    cleaning = []
    for split, indices in ids.groupby("split", sort=False).groups.items():
        cleaned, audit = clean_frame(X.loc[indices], history=True)
        cleaning.extend((split, key, count) for key, count in audit.items())
        if split == "train":
            transformations = log_evaluation(cleaned)
        metadata = ids.loc[indices].drop(columns="split")
        metadata.to_csv(artifact_dir / f"{split}_metadata.csv", index=False)
        if split in DEVELOPMENT:
            labels.loc[indices].to_csv(artifact_dir / f"{split}_labels.csv", index=False)
    cleaning = pd.DataFrame(cleaning, columns=["split", "rule", "rows"])
    tables = export_pipelines(X, ids, config, artifact_dir)
    tables.update(split_summary=overview, cleaning_summary=cleaning, feature_transformations=transformations,
                  financial_extremes=range_summary(X, ids))
    for name, table in tables.items():
        table.to_csv(report_dir / f"{name}.csv", index=False)
    (artifact_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    export_report(report_dir, overview, tables, cleaning, replay, config)
    return report_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--exclude-filing-year", action="store_true")
    args = parser.parse_args()
    print(run(config_path=args.config, report_dir=args.reports, artifact_dir=args.artifacts,
              exclude_filing_year=args.exclude_filing_year))


if __name__ == "__main__":
    main()
