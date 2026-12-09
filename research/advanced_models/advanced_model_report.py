"""Analyze the completed tree experiments and write the academic report."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from research.baseline.baseline_models import subgroup_metrics
from research.baseline.baseline_report import markdown
from research.evaluation.model_evaluation import calibration, grouped_bootstrap, metrics

REFERENCE = "full_standard"
FAMILIES = ("decision_tree", "random_forest", "xgboost")
KEYS = ("roc_auc", "average_precision", "f1", "recall", "precision", "brier", "log_loss", "fp")


def difference(kind, left, right, lookup):
    return {"comparison": kind, "model": left, "reference": right,
            **{f"delta_{key}": lookup.at[left, key] - lookup.at[right, key] for key in KEYS}}


def comparisons(lookup):
    rows = []
    for family in FAMILIES:
        for weighting in ("standard", "balanced"):
            full = f"{family}_full_{weighting}"
            for cfg in ("reduced", "no_history"):
                rows.append(difference("features", full, f"{family}_{cfg}_{weighting}", lookup))
            rows.append(difference("filing_year", full + "_no_year", full, lookup))
        for cfg in ("full", "reduced", "no_history"):
            rows.append(difference("class_weight", f"{family}_{cfg}_balanced", f"{family}_{cfg}_standard", lookup))
    return pd.DataFrame(rows)


def matched_operating_points(y, probabilities):
    rows = []
    for family in FAMILIES:
        for cfg in ("full", "reduced", "no_history"):
            names = [f"{family}_{cfg}_{weight}" for weight in ("standard", "balanced")]
            for measure in ("recall", "precision"):
                for target in (.3, .5, .7):
                    for name in names:
                        p = probabilities[name]
                        precision, recall, cuts = precision_recall_curve(y, p)
                        series = recall[:-1] if measure == "recall" else precision[:-1]
                        # Precision is nonmonotone. Break ties in favor of greater recall.
                        index = np.lexsort((-recall[:-1], abs(series-target)))[0]
                        rows.append({"family": family, "configuration": cfg, "model": name, "match": measure,
                                     "target": target, "achieved": series[index], "threshold": cuts[index],
                                     **metrics(y, p, cuts[index], ranking=False)})
    return pd.DataFrame(rows)


def permutation_importance(artifact_dir, selected, raw, y, mapping, config):
    """Permute entire encoded groups with identical draws and keep no duplicated matrices."""
    rng = np.random.default_rng(config["seed"])
    idx = np.sort(rng.choice(len(y), size=min(config["permutation_rows"], len(y)), replace=False))
    permutations = [rng.permutation(len(idx)) for _ in range(config["permutation_repeats"])]
    subset = raw.iloc[idx]
    rows = []
    for name in selected:
        pipeline = joblib.load(artifact_dir / f"{name}.joblib")["pipeline"]
        estimator = pipeline.named_steps["classifier"]
        # A small dense validation subset permits in-place group swaps, including one-hot levels.
        X = pipeline.named_steps["preprocessor"].transform(subset).astype(np.float32).toarray()
        baseline = average_precision_score(y[idx], estimator.predict_proba(X)[:, 1])
        for group, frame in mapping.loc[mapping.model.eq(name)].groupby("source_feature", sort=False):
            columns = frame.column_index.to_numpy()
            original = X[:, columns].copy()
            losses = []
            for order in permutations:
                X[:, columns] = original[order]
                score = average_precision_score(y[idx], estimator.predict_proba(X)[:, 1])
                losses.append(baseline - score)
            X[:, columns] = original
            rows.append((name, group, len(columns), len(idx), len(losses), baseline,
                         np.mean(losses), np.std(losses, ddof=1)))
        print(f"Permutation importance complete for {name}", flush=True)
    return pd.DataFrame(rows, columns=["model", "source_feature", "columns", "rows", "repeats", "unpermuted_ap",
                                       "mean_ap_loss", "std_ap_loss"])


def extract_rules(artifact_dir, name, mapping):
    estimator = joblib.load(artifact_dir / f"{name}.joblib")["pipeline"].named_steps["classifier"]
    tree = estimator.tree_
    names = mapping.loc[mapping.model.eq(name)].set_index("column_index").encoded_feature
    rows, leaves = [], []

    def visit(node, depth, path):
        feature = tree.feature[node]
        if feature < 0:
            leaves.append({"model": name, "node": node, "depth": depth, "train_rows": tree.n_node_samples[node],
                           "weighted_model_score": tree.value[node].ravel()[1] / tree.value[node].sum(),
                           "conditions": " AND ".join(path)})
            return
        value, cut = names[feature], tree.threshold[node]
        if depth <= 2:
            rows.append((name, node, depth, value, cut, tree.n_node_samples[node]))
        visit(tree.children_left[node], depth+1, [*path, f"{value} <= {cut:.5g}"])
        visit(tree.children_right[node], depth+1, [*path, f"{value} > {cut:.5g}"])

    visit(0, 0, [])
    return (pd.DataFrame(rows, columns=["model", "node", "depth", "feature", "threshold", "train_rows"]),
            pd.DataFrame(leaves).sort_values("train_rows", ascending=False))


def analyze(report_dir, artifact_dir, config, baseline_cfg, metadata, y, overview, raw, validation_p,
            reference_tables, reference_p, rows, benchmarks, native, mapping):
    from research.advanced_models.advanced_figures import plot_all
    table_dir = report_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    threshold = baseline_cfg["threshold"]
    tables = {}
    for split in ("train", "validation"):
        reference = reference_tables[split].copy()
        reference["family"] = np.where(reference.configuration.eq("dummy"), "dummy", "logistic")
        tables[f"{split}_metrics"] = pd.concat([reference, pd.DataFrame(rows[split])], ignore_index=True)
    val = tables["validation_metrics"]
    train = tables["train_metrics"].set_index("model")
    lookup = val.set_index("model")
    primary = val.loc[val.family.isin(FAMILIES) & val.filing_year]
    selected = primary.loc[primary.groupby("family").average_precision.idxmax(), "model"].tolist()
    # The main shortlist is selected by AP on the same validation set.
    shortlist = ["dummy_prior", REFERENCE, *selected]
    all_p = {**reference_p, **validation_p}
    combined = val.copy()
    for key in KEYS:
        ref = lookup.at[REFERENCE, key]
        combined[f"delta_{key}"] = combined[key] - ref
        combined[f"relative_{key}"] = (combined[key]-ref) / abs(ref) if ref else np.nan
    for key in ("roc_auc", "average_precision", "f1", "brier"):
        combined[f"train_{key}"] = combined.model.map(train[key])
        combined[f"train_minus_validation_{key}"] = combined[f"train_{key}"] - combined[key]
    tables["model_comparison"] = combined.sort_values("average_precision", ascending=False)
    tables["shortlist"] = combined.set_index("model").loc[shortlist].reset_index()
    tables["ablation_results"] = comparisons(lookup)
    tables["benchmark_results"] = pd.DataFrame(benchmarks).merge(
        combined[["model", "train_minus_validation_roc_auc", "train_minus_validation_average_precision", "train_minus_validation_f1", "train_minus_validation_brier"]],
        on="model")
    cols = ["model", "family", "method", "encoded_feature", "source_feature", "native_value", "normalized_importance"]
    tables["feature_importance"] = pd.DataFrame(native, columns=cols)
    tables["grouped_native_importance"] = (tables["feature_importance"]
        .groupby(["model", "family", "method", "source_feature"], as_index=False).normalized_importance.sum())
    maps = pd.DataFrame(mapping, columns=["model", "column_index", "encoded_feature", "source_feature"])
    tables["encoded_feature_mapping"] = maps
    tables["temporal_split"] = overview
    y_val = y["validation"]
    grid = np.round(np.arange(.05, .951, .025), 4)
    evaluated = {name: all_p[name] for name in [REFERENCE, *validation_p]}
    tables["threshold_analysis"] = pd.DataFrame([
        {"model": name, "threshold": cut, **metrics(y_val, p, cut, ranking=False)}
        for name, p in evaluated.items() for cut in grid])
    tables["matched_operating_points"] = matched_operating_points(y_val, evaluated)
    tables["calibration_results"] = pd.concat([calibration(y_val, p).assign(model=name) for name, p in evaluated.items()],
                                              ignore_index=True)
    tables["subgroup_performance"] = subgroup_metrics(y_val, evaluated, metadata, raw, baseline_cfg)
    tree_names = [name for name in selected if name.startswith("decision_tree")]
    tables["decision_tree_top_rules"], tables["decision_tree_leaf_rules"] = extract_rules(artifact_dir, tree_names[0], maps)
    for name, frame in tables.items():
        frame.to_csv(table_dir / f"{name}.csv", index=False)

    pred = metadata["validation"].assign(target_24m=y_val, **validation_p)
    pred.to_csv(artifact_dir / "validation_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    all_tree_fits = val.loc[val.family.isin(FAMILIES)]
    sensitivity_leaders = all_tree_fits.loc[all_tree_fits.groupby("family").average_precision.idxmax(), "model"]
    uncertainty_models = list(dict.fromkeys([*selected, *sensitivity_leaders]))
    tables["confidence_intervals"] = grouped_bootstrap(
        y_val, {name: all_p[name] for name in [REFERENCE, *uncertainty_models]}, metadata["validation"].cik,
        config["bootstrap_replicates"], config["seed"], threshold,
        [(name, REFERENCE) for name in uncertainty_models])
    tables["confidence_intervals"].to_csv(table_dir / "confidence_intervals.csv", index=False)
    print("Grouped bootstrap complete", flush=True)
    tables["permutation_importance"] = permutation_importance(artifact_dir, selected, raw["validation"], y_val, maps, config)
    tables["permutation_importance"].to_csv(table_dir / "permutation_importance.csv", index=False)
    plot_all(report_dir / "figures", artifact_dir, tables, y_val, all_p, shortlist, tree_names[0])
    write_report(report_dir, tables, config, selected)
    return report_dir


def write_report(folder, tables, config, selected):
    val = tables["model_comparison"].set_index("model")
    shortlist = tables["shortlist"]
    advanced = val.loc[val.family.isin(FAMILIES)]
    primary = advanced.loc[advanced.filing_year]
    best = primary.average_precision.idxmax()
    ref = val.loc[REFERENCE]
    winner = val.loc[best]
    benchmark = tables["benchmark_results"].set_index("model")
    tree = next(name for name in selected if name.startswith("decision_tree"))
    forest = next(name for name in selected if name.startswith("random_forest"))
    boost = next(name for name in selected if name.startswith("xgboost"))
    bakeoff = tables["ablation_results"]
    history = bakeoff.loc[bakeoff.reference.str.contains("no_history") & bakeoff.comparison.eq("features")]
    intervals = tables["confidence_intervals"]
    contrasts = intervals.loc[intervals.model_or_contrast.str.contains("minus") & intervals.metric.isin(["roc_auc", "average_precision"])]
    comparison_cols = ["model", "roc_auc", "average_precision", "precision", "recall", "f1", "brier", "log_loss"]
    deltas = ["model", "reference", "delta_roc_auc", "delta_average_precision", "delta_f1", "delta_recall", "delta_brier"]
    top_importance = (tables["permutation_importance"].sort_values("mean_ap_loss", ascending=False)
                      .groupby("model", sort=False).head(7))
    finance_fields = ["previous_round_count", "has_previous_funding", "previous_reported_funding",
                      "days_since_last_round", "company_age", "amount_sold", "investor_count", "director_count", "industry"]
    focused_importance = (tables["permutation_importance"].pivot(
        index="source_feature", columns="model", values="mean_ap_loss").reindex(finance_fields).reset_index())
    groups = tables["subgroup_performance"].query("model == @best")
    operating = tables["matched_operating_points"].query(
        "configuration == 'full' and match == 'recall' and target == 0.5")
    operating_cols = ["model", "threshold", "recall", "precision", "fp", "fn"]
    root = tables["decision_tree_top_rules"].iloc[0]
    leaves = tables["decision_tree_leaf_rules"].head(3)
    descriptions = {"previous_round_count": "prior observed offering count", "director_count": "number of directors",
                    "company_age": "company age in years", "days_since_last_round": "days since the last observed round",
                    "amount_sold": "amount sold at filing in USD", "filing_year": "filing year",
                    "has_previous_funding": "prior funding indicator", "offering_amount": "offering amount in USD"}
    rule_lines = []
    for leaf in leaves.itertuples():
        conditions = []
        for condition in leaf.conditions.split(" AND "):
            name, operator, cut = condition.split("__", 1)[-1].rsplit(" ", 2)
            conditions.append(f"{descriptions.get(name, name.replace('_', ' '))} {operator} {cut}")
        rule_lines.append(f"- {leaf.train_rows:,} train rows, fitted score {leaf.weighted_model_score:.1%}. " + " and ".join(conditions) + ".")
    rules = "\n".join(rule_lines)
    two_years = groups.query("segment == 'year'").set_index("group")
    best_by_metric = []
    for metric in ["average_precision", "roc_auc", "f1", "brier"]:
        for scope, frame in [("Primary advanced", primary), ("All models and sensitivity fits", val)]:
            optimum = frame[metric].idxmin() if metric == "brier" else frame[metric].idxmax()
            best_by_metric.append((scope, metric, optimum, frame.at[optimum, metric]))
    leader_table = pd.DataFrame(best_by_metric, columns=["scope", "metric", "model", "value"])
    gain_ci = contrasts.loc[contrasts.model_or_contrast.eq(f"{best} minus {REFERENCE}") &
                            contrasts.metric.eq("average_precision")].iloc[0]
    decision = (
        "The leading nonlinear model is worth carrying forward for ranking, given the positive paired validation contrast."
        if gain_ci.ci_lower > 0 else
        "The paired validation contrast leaves uncertainty about the ranking benefit, so retain the logistic benchmark."
    )
    probability_choice = ("It also improves the observed Brier score." if winner.delta_brier < 0 else
                          "Retain Full Standard Logistic Regression as a probability benchmark given its lower observed Brier score.")
    report = f"""# Advanced machine learning for subsequent SEC Form D funding

## 1. Introduction

This experiment evaluates whether nonlinear tree models improve prediction of a subsequent eligible SEC Form D financing declaration within 24 calendar months. An outcome is a qualifying observed filing. Economic financings outside the dataset and rounds split across multiple filing numbers remain limitations.

## 2. Experimental Methodology

The experiment fits 18 primary combinations of family, feature configuration and weighting. Six paired Full fits omit filing year, covering both weighting schemes in each family. Dummy Prior provides a constant probabilistic baseline. Existing logistic and dummy results are read from baseline artifacts after verifying validation identifiers, outcomes and metrics. The externally defined cutoff is 0.5. AP is the recall-weighted precision score, while ROC-AUC measures discrimination and Brier measures squared probability error.

{markdown(tables['temporal_split'])}

The training and validation label deadlines precede their next evaluation dates. Purge rows and the 2024 reserve contribute no supervised examples. The baseline row alignment and source digests were verified. The tree preprocessor preserves train-fitted imputations and one-hot levels. Full, Reduced and No-history contain 248, 242 and 231 encoded columns, and Full without year contains 247.

## 3. Decision Tree

The Gini tree uses depth at most 8, a minimum split size of 50 and a minimum leaf size of 25. The AP-leading tree is {tree}, with actual depth {int(benchmark.at[tree, 'depth'])} and {int(benchmark.at[tree, 'leaves'])} leaves. Its AP is {val.at[tree, 'train_average_precision']:.4f} on train and {val.at[tree, 'average_precision']:.4f} on validation. The root uses `{root.feature}` at {root.threshold:.5g}. The figure and rules table expose the first three levels and the training counts.

## 4. Random Forest

The forest averages 300 bootstrapped trees with depth at most 15 and square-root feature sampling. The AP-leading forest is {forest}. Its validation AP differs from the leading single tree by {val.at[forest, 'average_precision']-val.at[tree, 'average_precision']:+.4f}. Its train–validation AP gap is {val.at[forest, 'train_minus_validation_average_precision']:+.4f}. Stability is examined across validation years and issuer-cluster bootstrap draws. This fixed-seed experiment does not estimate variability from refitting with other forest seeds.

## 5. XGBoost

The histogram booster uses 400 trees and the prescribed learning rate, depth, sampling and regularization. It uses CPU with at most {config['n_jobs']} threads and no validation-driven early stopping. The balanced positive weight is {tables['train_metrics'].negatives.iloc[0] / tables['train_metrics'].positives.iloc[0]:.4f}, calculated from the negative-to-positive ratio on train. Dense float32 inputs preserve meaningful zeros, including indicators and structural zeros. A sparse matrix is retained for the other tree estimators. [XGBoost documentation on sparse inputs](https://xgboost.readthedocs.io/en/stable/faq.html)

The AP-leading boosted model is {boost}. Its train AP is {val.at[boost, 'train_average_precision']:.4f} and validation AP is {val.at[boost, 'average_precision']:.4f}.

## 6. Model Comparison

{markdown(shortlist[comparison_cols])}

{markdown(leader_table)}

The leading primary tree model by AP is **{best}**. Versus Full Standard Logistic Regression, its AP changes by {winner.delta_average_precision:+.4f} ({winner.relative_average_precision:+.2%}), ROC-AUC by {winner.delta_roc_auc:+.4f}, precision by {winner.delta_precision:+.4f}, and Brier by {winner.delta_brier:+.4f}. Model choice depends on whether the use case prioritizes ranking, probability estimates or classification under an explicit operating constraint. See the global table for all designs and relative changes.

## 7. Class Imbalance Analysis

The positive prevalence is {tables['train_metrics'].positive_rate.iloc[0]:.2%} in train and {ref.positive_rate:.2%} in validation. Weighting shifts the classification operating point and can change ranking and calibration. The differences below subtract the matching standard fit from its balanced counterpart.

{markdown(bakeoff.query("comparison == 'class_weight'")[deltas + ['delta_precision', 'delta_fp']])}

## 8. Historical Funding Ablation Study

{markdown(history[deltas])}

For comparison, Full Standard Logistic Regression gains {val.at[REFERENCE, 'average_precision']-val.at['no_history_standard', 'average_precision']:.4f} AP over its no-history design. Tree contrasts use matched weights and the same validation filings. A difference measures incremental information for the specified model and encoded design.

## 9. Temporal Feature Sensitivity

The Full preprocessor is refit using train with year removed. Differences subtract the corresponding model with year. The tree comparisons use the same seeds and hyperparameters after removal. A single change in available columns can also affect which variables are sampled at a split.

{markdown(bakeoff.query("comparison == 'filing_year'")[deltas])}

## 10. Feature Importance

Native importance is reported for every tree fit. Decision Tree and Random Forest report impurity reduction. XGBoost reports mean gain among splits using the feature. Summed normalized values permit within-model grouping, with different definitions across families. Impurity scores can favor high-cardinality inputs. Correlated signals can share or substitute for each other's importance.

The AP-loss estimates permute each encoded field as a group, including all one-hot columns for a source category. They use the same {config['permutation_rows']:,} validation rows and {config['permutation_repeats']} permutations per field for the AP leader of each family. Standard deviations reflect permutation variability only. Field mappings and saved estimators support a future SHAP analysis.

{markdown(top_importance[['model', 'source_feature', 'mean_ap_loss', 'std_ap_loss']])}

For the financing and issuer fields of interest, groupwise mean AP losses are:

{markdown(focused_importance)}

## 11. Probability Calibration

{markdown(shortlist[['model', 'positive_rate', 'mean_probability', 'brier', 'log_loss']])}

Probability bins are approximately deciles subject to score ties. The prior dummy uses train prevalence. Balanced scores reflect altered training weights, so they can depart from the observed validation filing rate. The calibration table contains bin counts, score ranges and observed outcomes. No probability recalibration was fitted.

## 12. Threshold Analysis

The primary cutoff remains 0.5. The threshold sweeps report recall, precision, F1, specificity, balanced accuracy and error counts. The comparison below finds the attainable recall closest to 0.5. Exact matching may be unavailable with tied scores. These points use validation labels and are descriptive.

{markdown(operating[operating_cols])}

## 13. Generalization and Subgroup Analysis

The table shows {best} by year, train issuer overlap, funding history and sufficiently represented industry. Issuers absent from train can still have pre-filing history. In 2020 and 2021 the AP is {two_years.at['2020','average_precision']:.4f} and {two_years.at['2021','average_precision']:.4f}. Class prevalence changes from {two_years.at['2020','positive_rate']:.2%} to {two_years.at['2021','positive_rate']:.2%}. Compare ranking and prevalence jointly.

{markdown(groups[['segment', 'group', 'n', 'positive_rate', 'roc_auc', 'average_precision', 'brier']])}

## 14. Statistical Uncertainty

Intervals use {config['bootstrap_replicates']} paired issuer-level bootstrap replicates with fixed seed {config['seed']}. The resampling unit is CIK, with all its validation records retained together. These intervals condition on fitted and selected models and do not incorporate time-wide shocks or model-refitting uncertainty. They describe the shared validation set after the family leaders were identified.

{markdown(contrasts[['model_or_contrast', 'metric', 'issuers', 'replicates', 'ci_lower', 'ci_upper']])}

The following are individual model intervals, before taking paired differences.

{markdown(intervals.loc[~intervals.model_or_contrast.str.contains('minus') & intervals.metric.isin(['roc_auc', 'average_precision', 'f1', 'brier']), ['model_or_contrast', 'metric', 'ci_lower', 'ci_upper']])}

## 15. Computational Efficiency

{markdown(benchmark.loc[selected, ['fit_seconds', 'validation_predict_seconds', 'artifact_bytes', 'trees', 'leaves']].reset_index())}

Fit timings are classifier-only wall seconds. Prediction timings are the median of three warmed validation passes on the transformed representation. Artifact size includes the fitted preprocessor and classifier and uses compressed serialization. Times depend on CPU and process load. Existing logistic fits are referenced without retroactively assigning unmeasured training times.

## 16. Financial Interpretation

The largest leaves of the leading standalone tree illustrate the combinations of financing history, amounts, timing and issuer attributes associated with its fitted score. The score reflects its weighting scheme. Encoded thresholds are on the tree preprocessing scale. A split near 0.5 for a binary variable separates presence from absence. A prior-round count split below one separates issuers with no observed earlier operations. The paths are conditional descriptions of filing behavior.

{rules}

## 17. Limitations

This is an observational target defined by eligible filings. Strong histories may reflect recurrence in filing behavior, reporting coverage and issuer composition. Temporal validation spans two years. Training-to-validation gaps are compatible with overfitting and distribution change, and neither source is isolated here. Matched operating points and family leader intervals are exploratory. The final holdout remains sealed.

## 18. Recommendations for Hyperparameter Optimization

Carry the AP-leading nonlinear candidate, Full Standard Logistic Regression and the best probability candidate into purged forward validation. Compare shallow or more regularized variants using AP and Brier, and retain the history ablation. Set any class weight or operational threshold using only earlier splits, with a separate forward calibration window. Examine grouped feature attribution before final feature selection.

## 19. Conclusion

{best} leads the primary nonlinear experiments in validation AP. Its AP gain over the logistic reference is {winner.delta_average_precision:+.4f}. {decision} {probability_choice} The 2024 reserve remains necessary for an independent comparison of the final specification.

- [All model metrics and baseline gains](tables/model_comparison.csv)
- [Train metrics](tables/train_metrics.csv)
- [Paired ablations](tables/ablation_results.csv)
- [Uncertainty intervals](tables/confidence_intervals.csv)
- [Calibration bins](tables/calibration_results.csv)
- [ROC curves](figures/global_roc.png)
- [Precision–recall curves](figures/global_precision_recall.png)
- [Decision tree](figures/decision_tree.png)
"""
    (folder / "advanced_models_report.md").write_text(report, encoding="utf-8")
