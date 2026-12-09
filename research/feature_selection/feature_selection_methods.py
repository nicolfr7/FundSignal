"""Source grouping, dependency-safe selection and fold-local feature evidence."""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mutual_info_score

from research.advanced_models.advanced_models import feature_groups
from research.evaluation.model_evaluation import metrics
from research.data_preparation.preprocessing import CANDIDATES, CATEGORICAL, EXISTING_LOGS, HISTORY, ID, LOG_LINEAR, TARGET

ALIASES = {"log_amount_sold": "amount_sold", "log_offering_amount": "offering_amount",
           "offering_amount_unavailable": "offering_amount"}
GROUPS = tuple(c for c in CANDIDATES if c not in {*ALIASES, "filing_year"})
PARENTS = {
    "funding_completion_rate": ("amount_sold", "offering_amount"),
    "average_investment": ("amount_sold", "investor_count"),
    "nonaccredited_investor_share": ("nonaccredited_investor_count", "investor_count"),
    "commission_share": ("sales_commission", "amount_sold"),
    "previous_average_round_amount": ("previous_reported_funding", "previous_round_count"),
    "funding_growth_rate": ("amount_sold", "previous_single_round_amount", "previous_round_count"),
    "previous_single_round_amount": ("previous_round_count",),
    "days_since_last_round": ("previous_round_count",),
}
AGGREGATES = {
    "invalid_current_value": "retained current inputs",
    "invalid_history_value": "retained historical inputs",
}
INDICATORS = {
    "has_previous_funding": ("previous_round_count",),
    "previous_day_ambiguous": ("previous_round_count", "previous_single_round_amount", "days_since_last_round"),
    "investor_counts_inconsistent": ("investor_count", "nonaccredited_investor_count", "has_nonaccredited_investors"),
    "positive_sales_zero_investors": ("amount_sold", "investor_count"),
    "amounts_inconsistent": ("amount_sold", "offering_amount", "amount_remaining"),
    "commission_share_above_one": ("commission_share",),
}
LOG_SOURCE = {v: k for k, v in LOG_LINEAR.items()}


def closure(fields):
    available = set(fields)
    for parent in tuple(available):
        if parent in PARENTS:
            available.update(closure(PARENTS[parent]))
    return available


def choose_groups(order, size):
    """Add ranked groups and their prerequisites within a fixed atomic-group budget."""
    selected = set()
    for field in order:
        proposal = selected | closure([field])
        if len(proposal) <= size:
            selected = proposal
        if len(selected) == size:
            break
    return tuple(c for c in GROUPS if c in selected)


def group_mapping(names):
    rows = []
    for field, indices in feature_groups(names).items():
        base = field.removesuffix("_unknown")
        base = LOG_SOURCE.get(base, base)
        owner = ALIASES.get(base, base)
        deps = INDICATORS.get(owner, closure([owner]))
        if owner == "has_previous_funding":
            owner = "previous_round_count"
        for index in indices:
            rows.append((index, names[index], field, owner, "|".join(sorted(deps)), AGGREGATES.get(owner, "")))
    return pd.DataFrame(rows, columns=["index", "encoded_column", "encoded_field", "group", "dependencies", "scope"])


class SourceMask(TransformerMixin, BaseEstimator):
    """Hide excluded candidates before any cleaner or derived indicator can read them."""

    def __init__(self, groups, include_year=False):
        self.groups = groups
        self.include_year = include_year

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if set(X) & {*ID, TARGET}:
            raise ValueError("Only filing features may enter the pipeline.")
        out = X.copy()
        allowed = set(self.groups)
        for name in CANDIDATES:
            owner = ALIASES.get(name, name)
            if name == "filing_year" and not self.include_year:
                out[name] = 2013
            elif owner not in allowed and name != "filing_year":
                out[name] = np.nan
        return out


class EncodedColumns(TransformerMixin, BaseEstimator):
    def __init__(self, indices):
        self.indices = indices

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return X[:, list(self.indices)]


def retained_columns(mapping, groups):
    selected = set(groups)
    rows = []
    for row in mapping.itertuples(index=False):
        deps = set(row.dependencies.split("|"))
        if row.scope == "retained current inputs":
            use = bool(selected - set(HISTORY))
        elif row.scope == "retained historical inputs":
            use = bool(selected & set(HISTORY))
        elif row.encoded_field in INDICATORS:
            use = deps <= selected
        else:
            use = row.group in selected and deps <= selected
        if use:
            rows.append(row.index)
    return tuple(sorted(rows))


def fold_windows(dates, years):
    deadlines = dates + pd.DateOffset(months=24)
    for year in years:
        start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        train = np.flatnonzero(deadlines.lt(start))
        valid = np.flatnonzero(dates.ge(start) & dates.lt(end))
        purge = np.flatnonzero(dates.lt(start) & deadlines.ge(start))
        if not len(train) or not len(valid) or deadlines.iloc[train].max() >= dates.iloc[valid].min():
            raise ValueError(f"Invalid purged fold for {year}.")
        yield year, train, purge, valid


def filters(X, y, seed):
    y = np.asarray(y)
    results = []
    small = X.loc[:, list(GROUPS)]
    numeric = small.drop(columns=list(CATEGORICAL))
    for name in GROUPS:
        series = small[name]
        absent = series.isna()
        structural = absent & X.previous_round_count.eq(0) if name in HISTORY else pd.Series(False, index=X.index)
        if name in ("previous_single_round_amount", "funding_growth_rate"):
            structural |= absent & X.previous_round_count.gt(0) & X.previous_single_round_amount.isna()
        if name in ("average_investment", "nonaccredited_investor_share", "funding_completion_rate", "commission_share"):
            denominator = {"average_investment": "investor_count", "nonaccredited_investor_share": "investor_count",
                           "funding_completion_rate": "offering_amount", "commission_share": "amount_sold"}[name]
            structural |= absent & X[denominator].eq(0)
        variance, effect, p = np.nan, np.nan, np.nan
        discrete = name in CATEGORICAL or series.nunique() <= 10
        if discrete:
            categories = series.astype("string").fillna("__missing__")
            information = mutual_info_score(categories, y)
            cross = pd.crosstab(categories, y)
            if cross.shape[0] > 1:
                chi, p, _, _ = stats.chi2_contingency(cross, correction=False)
                effect = np.sqrt(chi / len(y))
            if name not in CATEGORICAL:
                variance = series.var()
        else:
            observed = series.notna().to_numpy()
            x = series[observed].to_numpy(float)
            nonmissing_y = y[observed]
            information = mutual_info_score(observed, y)
            if len(x) > 10 and np.unique(nonmissing_y).size == 2:
                information += observed.mean() * mutual_info_classif(x.reshape(-1, 1), nonmissing_y,
                                                                    random_state=seed)[0]
                effect, p = stats.pointbiserialr(nonmissing_y, x)
            variance = series.var()
        mode_share = series.value_counts(dropna=False, normalize=True).max()
        results.append((name, absent.mean(), structural.mean(), variance, mode_share, mode_share >= .99,
                        information, effect, p, "cramers_v" if discrete else "point_biserial"))
    columns = ["group", "missing_rate", "structural_missing_rate", "variance", "modal_fraction", "quasi_constant",
               "mutual_information", "association", "p_value_exploratory", "association_measure"]
    correlations = []
    for method in ("pearson", "spearman"):
        matrix = numeric.corr(method=method)
        correlations.extend((method, a, b, matrix.at[a, b]) for i, a in enumerate(matrix) for b in matrix.columns[i+1:])
    return pd.DataFrame(results, columns=columns), pd.DataFrame(correlations, columns=["method", "left", "right", "corr"])


def l1_fit(X, y, c, seed):
    model = LogisticRegression(solver="liblinear", l1_ratio=1., C=c, max_iter=4000, tol=1e-5, random_state=seed)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        model.fit(X, y)
    if any(issubclass(w.category, ConvergenceWarning) for w in captured):
        raise RuntimeError(f"L1 failed to converge for C={c}.")
    return model


def native_importance(model, mapping):
    booster = model.get_booster()
    result = mapping[["index", "group"]].copy()
    for method in ("gain", "total_gain", "weight", "cover"):
        counts = booster.get_score(importance_type=method)
        result[method] = result["index"].map(lambda i: counts.get(f"f{i}", 0.))
    result["total_cover"] = result.cover * result.weight
    aggregates = result.groupby("group", as_index=False)[["total_gain", "weight", "total_cover"]].sum()
    aggregates["gain"] = aggregates.total_gain.div(aggregates.weight.where(aggregates.weight.gt(0))).fillna(0)
    aggregates["cover"] = aggregates.total_cover.div(aggregates.weight.where(aggregates.weight.gt(0))).fillna(0)
    return aggregates.drop(columns="total_cover")


def shap_importance(model, X, mapping, count, seed):
    try:
        import shap
        rng = np.random.default_rng(seed)
        subset = X[rng.choice(X.shape[0], min(count, X.shape[0]), replace=False)]
        explainer = shap.TreeExplainer(model, model_output="raw", feature_perturbation="tree_path_dependent")
        contributions = np.asarray(explainer.shap_values(subset))
        np.testing.assert_allclose(contributions.sum(axis=1) + explainer.expected_value,
                                   model.predict(subset, output_margin=True), atol=2e-4, rtol=2e-4)
        return pd.DataFrame([(group, np.abs(contributions[:, rows["index"].to_numpy()].sum(axis=1)).mean())
                             for group, rows in mapping.groupby("group")], columns=["group", "mean_abs_shap"]), ""
    except (ImportError, ValueError, TypeError, AttributeError, AssertionError, RuntimeError, KeyError) as error:
        return pd.DataFrame(columns=["group", "mean_abs_shap"]), f"{type(error).__name__}: {error}"


def permutation_blocks():
    blocks = {"funding_history": tuple(c for c in HISTORY if c != "funding_growth_rate"),
              "offering_amounts": ("offering_amount", "amount_remaining", "amount_sold"),
              "investor_disclosures": ("investor_count", "nonaccredited_investor_count", "has_nonaccredited_investors")}
    excluded = {c for values in blocks.values() for c in values} | set(PARENTS) | {"funding_growth_rate"}
    blocks.update({c: (c,) for c in GROUPS if c not in excluded})
    return blocks


def permute_source(raw, columns, order):
    out = raw.copy()
    for c in columns:
        out[c] = raw[c].iloc[order].to_numpy()
    out["previous_average_round_amount"] = out.previous_reported_funding / out.previous_round_count.where(out.previous_round_count.gt(0))
    out["funding_growth_rate"] = out.amount_sold / out.previous_single_round_amount.where(out.previous_single_round_amount.gt(0)) - 1
    return out


def permutation(pipeline, X, y, config):
    rng = np.random.default_rng(config["seed"])
    rows = rng.choice(len(X), min(len(X), config["permutation_rows"]), replace=False)
    raw = X.iloc[rows].reset_index(drop=True)
    y = np.asarray(y)[rows]
    base = metrics(y, pipeline.predict_proba(raw)[:, 1])
    orders = [rng.permutation(len(raw)) for _ in range(config["permutation_repeats"])]
    values = []
    for block, columns in permutation_blocks().items():
        for i, order in enumerate(orders):
            m = metrics(y, pipeline.predict_proba(permute_source(raw, columns, order))[:, 1])
            values.append((block, "|".join(columns), i + 1, len(rows), base["average_precision"]-m["average_precision"],
                           base["roc_auc"]-m["roc_auc"], m["brier"]-base["brier"]))
    return pd.DataFrame(values, columns=["block", "sources", "repeat", "rows", "ap_loss", "auc_loss", "brier_increase"])
