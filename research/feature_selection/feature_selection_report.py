"""Render a reproducible English feature selection report from saved results."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from research.baseline.baseline_report import markdown
from research.feature_selection.feature_selection_methods import GROUPS
from research.data_preparation.preprocessing import HISTORY


def native_stability(tables):
    rows = []
    for year_feature, frame in tables["native_importance"].groupby("filing_year"):
        for metric in ["gain", "total_gain", "weight", "cover"]:
            matrix = frame.pivot(index="group", columns="fold", values=metric)
            rho = spearmanr(matrix.iloc[:, 0], matrix.iloc[:, 1], nan_policy="omit").statistic
            rows.append((year_feature, metric, rho))
    return pd.DataFrame(rows, columns=["filing_year", "importance", "fold_spearman"])


def economic_group(name):
    if name in HISTORY:
        return "Funding History"
    if any(term in name for term in ("director", "executive", "promoter", "related_person", "issuer_count")):
        return "Governance"
    if name in ("industry", "state_or_country", "incorporation_jurisdiction"):
        return "Geographic and Sector Characteristics"
    if name in ("entity_type", "company_age", "incorporation_age_category", "revenue_range"):
        return "Company Characteristics"
    if name.startswith("includes_") or name in ("filing_month", "offering_over_one_year", "days_from_first_sale_to_filing"):
        return "Offering Characteristics"
    return "Financial Characteristics"


def write_report(folder, tables, manifest, config):
    folds = tables["fold_windows"]
    cv = tables["internal_cv_results"]
    final = tables["model_comparison"]
    pareto = tables["pareto_frontier"]
    shortlist = manifest["shortlist"]
    full_rank = tables["feature_rankings"].loc[lambda x: x.fold.eq("full_train")].sort_values("rank_top_k")
    rank = full_rank.group.tolist()
    metrics_cols = ["configuration", "groups", "encoded", "average_precision", "roc_auc", "brier",
                    "fit_seconds", "leaves", "fold_ap_range", "gap", "pareto"]
    final_cols = ["model", "group_count", "encoded_count", "train_average_precision", "average_precision",
                  "delta_average_precision", "roc_auc", "brier", "ap_gap"]
    history = pareto.set_index("configuration")
    ap_history = history.at["full", "average_precision"]-history.at["no_history", "average_precision"]
    p = tables["permutation_summary"]
    dominant = p.sort_values("ap_loss", ascending=False).groupby("fold").head(5)
    shap_status = tables["shap_status"]
    errors = shap_status.loc[shap_status.error.fillna("").ne(""), "error"].drop_duplicates()
    if len(errors):
        shap_text = "Some TreeExplainer runs reported the following issues: " + " | ".join(errors.astype(str)) + "."
    else:
        shap_text = (f"TreeExplainer explained up to {config['shap_rows']} rows per model and partition. "
                     "Per-row additivity was verified against the XGBoost raw margin.")
    similarities = tables["stability_similarities"]
    focus = ["previous_round_count", "previous_reported_funding", "previous_average_round_amount",
             "days_since_last_round", "company_age", "industry", "investor_count", "amount_sold",
             "director_count", "funding_completion_rate"]
    focused = tables["selection_stability"].query("group in @focus")
    n_stats = native_stability(tables)
    n_stats.to_csv(folder / "tables" / "native_rank_stability.csv", index=False)
    selections = tables["selected_features"].copy()
    selections["economic_category"] = selections.group.map(economic_group)
    dropped_reason = np.where(selections.configuration.eq("l1_selected"),
                              "No nonzero coefficient at fixed C and no prerequisite role",
                              "Outside the dependency-closed gain ranking budget")
    selections["reason"] = np.where(selections.selected, "Retained by frozen fold-selected recipe", dropped_reason)
    selections.to_csv(folder/"tables"/"selected_features.csv", index=False)
    selected_lines = []
    for name in shortlist:
        groups = tuple(manifest["configurations"][name])
        selected_lines.append(f"### {name}")
        for category, frame in selections.query("configuration == @name and selected").groupby("economic_category"):
            selected_lines.append(f"- **{category}** — " + ", ".join(frame.group) + ".")
        rejected = sorted(set(GROUPS) - set(groups))
        selected_lines.extend([
            "- **Missingness and Data Quality Indicators** — indicators depend on the retained source fields and the documented preprocessor.",
            "- **Excluded canonical groups** — " + (", ".join(rejected) if rejected else "none") + ".",
            "",
        ])
    paired = tables["confidence_intervals"].loc[lambda x: x.model_or_contrast.str.contains("minus") &
                                                x.metric.isin(["average_precision", "roc_auc", "brier"])]
    cv_separate = cv[["fold", "configuration", "group_count", "encoded_count", "average_precision", "roc_auc", "brier", "ap_gap"]]
    shrinkage = tables["l1_path_metrics"][["fold", "C", "nonzero_coefficients", "selected_groups", "average_precision", "iterations"]]
    correlations = tables["correlations"].assign(absolute=lambda x: x["corr"].abs()).sort_values("absolute", ascending=False)
    correlations = correlations.drop_duplicates(["method","left","right"]).head(12)
    reference = final.query("model == 'xgboost_full'").iloc[0]
    short_summary = ", ".join(shortlist)
    compact_name = min(shortlist, key=lambda name: final.set_index("model").at[f"xgboost_{name}", "group_count"])
    compact = final.set_index("model").loc[f"xgboost_{compact_name}"]
    leader = final.set_index("model").loc[f"xgboost_{shortlist[0]}"]
    computation = cv.fit_seconds.sum()
    report = f"""# Feature selection for subsequent SEC Form D funding

## 1. Introduction

The task is to estimate whether a qualifying issuer will report another eligible equity financing within 24 calendar months. This is a filing outcome. It can miss private financings outside SEC Form D coverage or represent separate filings within one economic financing.

## 2. Feature Selection Objectives

The analysis tests whether a smaller source design preserves validation average precision (AP), improves probability quality, or reduces computation and the train–validation gap. AP is the primary ranking criterion. ROC-AUC and Brier score provide complementary evidence. Classification metrics use 0.5.

## 3. Temporal Validation Methodology

{markdown(folds)}

For each fold, the last training label deadline precedes the first validation filing. Source masking, imputation, scaling and category encoding are fit using only fold training records. All ranking inputs used to evaluate a recipe in a fold came from its training rows. Held-out permutation and validation SHAP describe stability and do not feed the candidate evaluated in that window. The selected recipe is applied again using the full 2013–2017 train. The 2020–2021 outcomes enter only after the shortlisting decision. The 2024 labels remain sealed. A validation AP mean weights the two years equally.

## 4. Feature Group Definition

The 44 candidate columns map to {len(GROUPS)} admissible canonical groups. Filing year is excluded from subset experiments. Two existing log columns and the offering-availability indicator are grouped with their underlying amount fields. All levels of a selected categorical variable travel together. Prior-financing presence maps to prior-round count. The mapping explicitly records additional sources for ratios and joint quality indicators. Ranking budgets add prerequisite groups together when they fit. In reduced experiments excluded sources are masked before cleaning, and residual dependent columns are omitted. Aggregate quality flags are computed on the available inputs. Counts of original groups and encoded columns are reported independently.

## 5. Filter Methods

Each fold reports numeric variance, dominant share, raw and structural missingness, Pearson and Spearman correlations, mutual information and point-biserial or Cramer's V associations. Numeric MI combines missingness MI with the observed-data nearest-neighbor estimate. Discrete MI is empirical and can favor higher cardinality. P-values are descriptive and ignore within-issuer dependence. High correlation or structural absence is not a deletion rule.

{markdown(correlations[['fold','method','left','right','corr']])}

## 6. L1 Regularization

Sparse standardized designs use liblinear with L1 penalty, a fixed seed and five C values. The predeclared L1 candidate uses C={config['l1_selection_c']:g}. The path assesses stability and sparsity within the folds. The final ranking refits only the fixed C on the full training window. Across folds, encoded levels and coefficients are compared by name.

{markdown(shrinkage)}

## 7. XGBoost Feature Importance

The standard model is fitted with and without filing year on each fold. Total gain and split count are additive over encoded columns. Gain and cover are averaged with split-count weights. Correlated substitutes and multiple split opportunities can affect native importance.

{markdown(n_stats)}

## 8. Grouped Permutation Importance

Each held-out year uses up to {config['permutation_rows']:,} rows and {config['permutation_repeats']} fixed-seed repetitions per block. Financial amounts, investor disclosure fields and historical source records are shuffled in coherent blocks. The preprocessor recalculates current derived ratios and indicators, and historical mean and growth are rebuilt from their source fields. Individual rankings inside a joint block are therefore assessed using other evidence. Negative effects can arise from sampling variation, redundancy or an unstable signal.

{markdown(dominant[['fold','block','ap_loss','ap_sd','auc_loss','brier_increase']])}

## 9. SHAP-based Analysis

{shap_text} Group values are summed across encoded columns for each row before computing their mean absolute magnitude. They describe the raw log-odds margin under the tree-path-dependent formulation. The method is sensitive to correlations and does not establish causality. [TreeExplainer documentation](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)

## 10. Feature Selection Experiments

There are {len(cv)} chronological XGBoost recipe evaluations across two folds. Full, Reduced, No-history, six Top-K sizes, L1 support and consensus are compared. Top-K uses training total gain. Consensus averages training-only MI, L1, total-gain and available training SHAP ranks. Chronological held-out permutation is a diagnostic. The budget was limited to eleven recipes per fold with fixed XGBoost settings. Their measured classifier fit time totals {computation:.1f} seconds. The Top-K series replaces a sequential elimination search in this protocol.

{markdown(cv_separate)}

## 11. Feature Stability

The stability table shows funding-history and filing characteristics by mean consensus rank, rank standard deviation, two-fold L1 selection frequency and Top-20 frequency. The prior-funding flag shares the prior-round-count group. Two windows give only three possible selection-frequency values. Correlation of ranks, Jaccard overlap and sign agreement provide complementary checks.

{markdown(focused)}

{markdown(similarities.loc[similarities.measure.isin(['rank_spearman','group_jaccard','l1_surviving_sign_agreement'])])}

## 12. Model Performance Comparison

The reproduced Full model yields AP {reference.average_precision:.4f} on the main validation. Only the shortlisted recipes and the Full references were fitted for this comparison. Remaining configurations are reported on the internal windows. Logistic regression uses the same group list with its original linear preprocessor.

{markdown(final[final_cols])}

## 13. Complexity and Pareto Analysis

The nondominated set maximizes mean internal AP while minimizing source groups, Brier, total leaves, fit time and AP range across folds. Among nondominated fits within the AP tolerance, the simpler option must also have fold AP range within {config['max_fold_ap_range_increase']:.3f} of the leader's range. The tolerances are operational limits and do not establish statistical equivalence.

{markdown(pareto[metrics_cols])}

{markdown(tables['tolerance_analysis'])}

## 14. Statistical Uncertainty

There are {config['bootstrap_replicates']} paired bootstrap replicates at the issuer level. Each draw retains all records of a sampled CIK. These percentile intervals condition on the fixed predictions and model choices. They do not account for common time shocks, refitting, or prior development use of 2020–2021. An interval covering zero does not establish equivalence.

{markdown(paired[['model_or_contrast','metric','ci_lower','ci_upper']])}

## 15. Financial Interpretation

The difference between Full and No-history in mean internal AP is {ap_history:+.4f}. Recurrence of earlier financings can reflect repeat issuer activity or a propensity to report. Current amounts, amounts already sold and investor counts describe the transaction at the filing date. Issuer age, legal form, governance, sector and jurisdiction characterize capacity, registration context and cohort composition. Missing values can describe whether a financial measure is applicable or whether a detail was disclosed. Co-movement between these fields limits interpretation of any isolated importance.

## 16. Selected Feature Configurations

The frozen recipes are **{short_summary}**. The full-train Top-10, Top-15 and Top-20 unadjusted rankings are nested in the list below. Dependency-closed recipe membership is recorded separately.

- Ranks 1–10 — {', '.join(rank[:10])}.
- Ranks 11–15 — {', '.join(rank[10:15])}.
- Ranks 16–20 — {', '.join(rank[15:20])}.

{chr(10).join(selected_lines)}

## 17. Limitations

Fold training sizes are modest and limited to the earliest years. The AP range is sensitive to base rates and temporal composition. Structural historical absence differs from a true first fundraising event. Hard group constraints can retain related fields jointly. Measured fit time depends on load and hardware. The SEC outcome and earlier validation comparisons limit claims about generalization.

## 18. Recommendations for Hyperparameter Tuning

Carry forward only the frozen recipes in section 16. Use purged forward validation to tune a limited parameter grid and evaluate probability quality on a later authorized window. Keep threshold choice separate from ranking. Revisit correlated attributions before any definitive removal.

## 19. Conclusion

The shortlisting rule chose **{short_summary}** using internal temporal validation. The compact {compact_name} design retains {int(compact.group_count)} of {int(reference.group_count)} groups and
{int(compact.encoded_count)} of {int(reference.encoded_count)} encoded columns. On the main validation,
its AP changes by {compact.delta_average_precision:+.4f}, Brier by {compact.delta_brier:+.4f}, and the AP gap
moves from {reference.ap_gap:.4f} to {compact.ap_gap:.4f}. The internal leader retains {int(leader.group_count)}
groups and yields validation AP {leader.average_precision:.4f}. The compact design is the useful complexity
comparison, while the internal leader preserves a higher-capacity comparator. Final assessment remains reserved for 2024 after the specification is fixed.

- [Internal fold results](tables/internal_cv_results.csv)
- [Selected features](tables/selected_features.csv)
- [Model comparison](tables/model_comparison.csv)
- [Paired confidence intervals](tables/confidence_intervals.csv)
- [Pareto frontier](figures/pareto_frontier.png)
"""
    (folder/"feature_selection_report.md").write_text(report, encoding="utf-8")
