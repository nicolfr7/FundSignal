"""Reusable point-in-time feature cleaning and sklearn preprocessing factories."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from research.data_preparation.build_ml_dataset import CAT, FLAGS, ID, NUM, TARGET

CATEGORICAL = tuple(CAT.values())
BINARY = (*FLAGS.values(), "offering_amount_unavailable")
HISTORY = (
    "previous_round_count", "previous_reported_funding", "previous_average_round_amount",
    "days_since_last_round", "days_since_first_observed_round", "previous_single_round_amount",
    "funding_growth_rate",
)
EXISTING_LOGS = ("log_amount_sold", "log_offering_amount")
CURRENT = (*CATEGORICAL, *NUM.values(), *BINARY, "filing_year", "filing_month", "company_age",
           "days_from_first_sale_to_filing", "funding_completion_rate", "average_investment",
           "nonaccredited_investor_share", "commission_share", *EXISTING_LOGS)
CANDIDATES = (*CURRENT, *HISTORY)
REDUCED_REMOVALS = {
    "commission_share": "Shares substantially overlap current commissions and are sensitive to sold-to-date denominators.",
    "nonaccredited_investor_share": "Shares closely track counts and totals are already included.",
    "days_since_first_observed_round": "Strong rank overlap with the round count and cumulative funding.",
}
LOG_CANDIDATES = {
    name: f"log_{name}" for name in (
        "amount_sold", "offering_amount", "minimum_investment", "investor_count", "average_investment",
        "previous_reported_funding", "previous_average_round_amount", "previous_single_round_amount",
        "days_since_last_round",
    )
}
# The training delay distribution already has a smaller absolute skew on the raw scale.
LOG_LINEAR = {name: log for name, log in LOG_CANDIDATES.items() if name != "days_since_last_round"}
CURRENT_INDICATORS = (
    "investor_counts_inconsistent", "positive_sales_zero_investors", "amounts_inconsistent",
    "commission_share_above_one", "invalid_current_value", "offering_amount_unavailable",
)
HISTORY_INDICATORS = ("has_previous_funding", "previous_day_ambiguous", "invalid_history_value")
MISSING_INDICATORS = (
    "amount_remaining", "minimum_investment", "investor_count", "nonaccredited_investor_count",
    "company_age", "average_investment", "funding_completion_rate", "nonaccredited_investor_share",
    "commission_share", "previous_round_count", "previous_reported_funding", "previous_average_round_amount",
    "previous_single_round_amount", "days_since_last_round", "days_since_first_observed_round", "funding_growth_rate",
)
CONFIGURATIONS = ("full", "reduced", "no_history")
MODES = ("linear", "tree")


def feature_plan(configuration, mode, include_filing_year=True):
    """Return model feature names before encoding and their raw representations."""
    if configuration not in CONFIGURATIONS or mode not in MODES:
        raise ValueError("Unknown preprocessing configuration or mode.")
    raw = [name for name in CANDIDATES if name not in EXISTING_LOGS]
    if configuration == "reduced":
        raw = [name for name in raw if name not in REDUCED_REMOVALS]
    if configuration == "no_history":
        raw = [name for name in raw if name not in HISTORY]
    if not include_filing_year:
        raw.remove("filing_year")
    raw += [name for name in CURRENT_INDICATORS if name not in raw]
    if configuration != "no_history":
        raw += list(HISTORY_INDICATORS)
    result = {LOG_LINEAR.get(name, name) if mode == "linear" else name: name for name in raw}
    result.update({f"{name}_unknown": f"{name}_unknown" for name in raw if name in MISSING_INDICATORS})
    if set(result) & {*ID, TARGET}:
        raise ValueError("An identifier or target entered the feature plan.")
    return result


def _ratio(numerator, denominator):
    return numerator.div(denominator.where(denominator.gt(0)))


def clean_frame(frame, *, history):
    """Apply deterministic domain rules and return cleaned values and rule counts."""
    inputs = [name for name in CURRENT if name not in EXISTING_LOGS]
    if history:
        inputs.extend(HISTORY)
    df = frame.loc[:, inputs].copy()
    audit = {}
    invalid_current = pd.Series(False, index=df.index)
    invalid_history = invalid_current.copy()

    def invalidate(name, condition, reason):
        condition = condition.fillna(False)
        audit[f"{reason}:{name}"] = int(condition.sum())
        df.loc[condition, name] = np.nan
        flag = invalid_history if name in HISTORY else invalid_current
        flag.loc[condition] = True

    for name in inputs:
        if name in CATEGORICAL:
            continue
        df[name] = pd.to_numeric(df[name], errors="raise").astype(float)
        invalidate(name, np.isinf(df[name]), "infinite_to_missing")
        bound = -1 if name == "funding_growth_rate" else 0
        invalidate(name, df[name].lt(bound), "below_domain_to_missing")
        if name.endswith("_count"):
            invalidate(name, df[name].mod(1).ne(0) & df[name].notna(), "fractional_count_to_missing")
    for name in BINARY:
        invalidate(name, ~df[name].isin([0, 1]) & df[name].notna(), "invalid_boolean_to_missing")
    invalidate("company_age", df.company_age.gt(200), "age_above_200_to_missing")
    invalidate("filing_month", ~df.filing_month.between(1, 12) & df.filing_month.notna(), "invalid_month_to_missing")

    investor_mismatch = df.nonaccredited_investor_count.gt(df.investor_count)
    # SEC Form D Item 14 covers past and possible future sales, so yes with zero is valid.
    flag_conflict = df.has_nonaccredited_investors.eq(0) & df.nonaccredited_investor_count.gt(0)
    audit["observation:nonaccredited_allowed_zero_already_invested"] = int(
        (df.has_nonaccredited_investors.eq(1) & df.nonaccredited_investor_count.eq(0)).sum())
    audit["observation:nonaccredited_above_total"] = int(investor_mismatch.sum())
    audit["observation:nonaccredited_disclosure_conflict"] = int(flag_conflict.sum())
    df["investor_counts_inconsistent"] = (investor_mismatch | flag_conflict).astype(float)
    invalidate("nonaccredited_investor_count", investor_mismatch | flag_conflict, "inconsistent_investors_to_missing")
    invalidate("has_nonaccredited_investors", flag_conflict, "inconsistent_investor_flag_to_missing")
    df["positive_sales_zero_investors"] = (df.amount_sold.gt(0) & df.investor_count.eq(0)).astype(float)

    sold_above = df.amount_sold.gt(df.offering_amount)
    imbalance = (df.offering_amount - df.amount_sold - df.amount_remaining).abs().gt(1)
    df["amounts_inconsistent"] = (sold_above | imbalance).astype(float)
    invalidate("amount_remaining", imbalance, "offering_balance_to_missing")
    df["offering_amount_unavailable"] = df.offering_amount.isna().astype(float)
    df["funding_completion_rate"] = _ratio(df.amount_sold, df.offering_amount)
    invalidate("funding_completion_rate", sold_above, "sold_above_offering_to_missing")
    df["average_investment"] = _ratio(df.amount_sold, df.investor_count)
    df["nonaccredited_investor_share"] = _ratio(df.nonaccredited_investor_count, df.investor_count)
    df["commission_share"] = _ratio(df.sales_commission, df.amount_sold)
    for name in ("funding_completion_rate", "average_investment", "nonaccredited_investor_share", "commission_share"):
        invalidate(name, np.isinf(df[name]), "derived_infinite_to_missing")
    df["commission_share_above_one"] = df.commission_share.gt(1).astype(float)

    structural = {
        "average_investment": df.investor_count.eq(0),
        "nonaccredited_investor_share": df.investor_count.eq(0) & df.investor_counts_inconsistent.eq(0),
        "funding_completion_rate": df.offering_amount.eq(0) & ~sold_above,
        "commission_share": df.amount_sold.eq(0),
    }
    if history:
        no_history = df.previous_round_count.eq(0)
        known_history = df.previous_round_count.gt(0)
        ambiguous = known_history & frame.previous_single_round_amount.isna() & df.days_since_last_round.gt(0)
        df["has_previous_funding"] = known_history.astype(float).where(df.previous_round_count.notna())
        df["previous_day_ambiguous"] = ambiguous.astype(float)
        structural.update({
            "previous_average_round_amount": no_history,
            "days_since_last_round": no_history,
            "previous_single_round_amount": no_history | ambiguous,
            "funding_growth_rate": no_history | ambiguous,
        })
        invalidate("days_since_last_round", known_history & df.days_since_last_round.eq(0), "same_day_history_to_missing")
        df["invalid_history_value"] = invalid_history.astype(float)
    for name in MISSING_INDICATORS:
        if name not in df:
            continue
        missing = df[name].isna()
        nonapplicable = structural.get(name, pd.Series(False, index=df.index)) & missing
        df[f"{name}_unknown"] = (missing & ~nonapplicable).astype(float)
        df.loc[nonapplicable, name] = 0
        audit[f"structural_zero:{name}"] = int(nonapplicable.sum())
        audit[f"unknown_before_imputation:{name}"] = int(df[f"{name}_unknown"].sum())
    df["invalid_current_value"] = invalid_current.astype(float)
    for name in CURRENT_INDICATORS + (HISTORY_INDICATORS if history else ()):
        audit[f"indicator:{name}"] = int(df[name].eq(1).sum())
    return df, audit


class FundingFeatures(TransformerMixin, BaseEstimator):
    """Select model inputs, apply domain rules and substitute log representations."""

    def __init__(self, configuration="full", mode="linear", include_filing_year=True):
        self.configuration = configuration
        self.mode = mode
        self.include_filing_year = include_filing_year

    def fit(self, X, y=None):
        self.plan_ = feature_plan(self.configuration, self.mode, self.include_filing_year)
        self._prepare(X)
        return self

    def _prepare(self, X):
        forbidden = set(X.columns) & {*ID, TARGET}
        if forbidden:
            raise ValueError(f"Remove identifiers and target before fitting or transforming: {sorted(forbidden)}")
        clean, _ = clean_frame(X, history=self.configuration != "no_history")
        result = clean.loc[:, list(self.plan_.values())].copy()
        for destination, source in self.plan_.items():
            if destination != source:
                result[source] = np.log1p(result[source])
        result.columns = list(self.plan_)
        return result

    def transform(self, X):
        check_is_fitted(self, "plan_")
        return self._prepare(X)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "plan_")
        return np.asarray(list(self.plan_), dtype=object)


class FundingCategories(TransformerMixin, BaseEstimator):
    """Map rare, unseen and missing categories independently within each fold."""

    MISSING = "__MISSING__"
    RARE = "__RARE__"
    UNKNOWN = "__UNKNOWN__"
    REFUSED = "decline to disclose"

    def __init__(self, min_count=30):
        self.min_count = min_count

    def _normalize(self, df):
        return df.astype("string").apply(lambda s: s.str.strip().str.casefold().replace("", pd.NA))

    def _encode_levels(self, frame):
        normalized = self._normalize(frame)
        result = {}
        for name in self.feature_names_in_:
            s = normalized[name]
            known = s.isin(self.seen_[name])
            frequent = s.isin(self.frequent_[name])
            result[name] = s.where(frequent, self.RARE).where(known, self.UNKNOWN).where(s.notna(), self.MISSING)
        return pd.DataFrame(result, index=frame.index)

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.seen_ = {}
        self.frequent_ = {}
        categories = []
        for name, series in self._normalize(X).items():
            counts = series.value_counts()
            protected = {self.REFUSED} if name == "revenue_range" else set()
            self.seen_[name] = set(counts.index) | protected
            self.frequent_[name] = set(counts[counts.ge(self.min_count)].index) | protected
            categories.append(sorted(self.frequent_[name] | {self.MISSING, self.RARE, self.UNKNOWN}))
        self.encoder_ = OneHotEncoder(categories=categories, handle_unknown="ignore", sparse_output=True)
        self.encoder_.fit(self._encode_levels(X))
        return self

    def transform(self, X):
        check_is_fitted(self, "encoder_")
        return self.encoder_.transform(self._encode_levels(X))

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "encoder_")
        return self.encoder_.get_feature_names_out(input_features)


def make_preprocessor(configuration="full", mode="linear", *, min_count=30, include_filing_year=True):
    """Create a fresh, cloneable pipeline for cross-validation or a final fit."""
    plan = feature_plan(configuration, mode, include_filing_year)
    flags = [name for name in plan if name in (*BINARY, *CURRENT_INDICATORS, *HISTORY_INDICATORS) or name.endswith("_unknown")]
    numeric = [name for name in plan if name not in flags and name not in CATEGORICAL]
    steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if mode == "linear":
        steps.append(("scale", StandardScaler()))
    encoder = ColumnTransformer([
        ("numeric", Pipeline(steps), numeric),
        ("indicator", SimpleImputer(strategy="constant", fill_value=-1, keep_empty_features=True), flags),
        ("category", FundingCategories(min_count), list(CATEGORICAL)),
    ], sparse_threshold=1.0)
    return Pipeline([
        ("features", FundingFeatures(configuration, mode, include_filing_year)),
        ("encode", encoder),
    ])
