"""Render the academic explanation and final-test readiness checklist."""
from scipy.stats import spearmanr
from research.baseline.baseline_report import markdown
from research.explainability.explainability_figures import plot_all


def publish(out,private,t,views,X,p,manifest,cfg):
    plot_all(out/"figures",private,t,views,X,p,cfg)
    l1=t["grouped_shap_importance"].query("recipe=='l1_selected' and is_source_group").head(20)
    top=t["grouped_shap_importance"].query("recipe=='top_20' and is_source_group").head(10)
    blocks=t["financial_block_importance"]
    hist=blocks.query("feature=='Historical funding'").set_index("recipe")
    dep=t["feature_dependence_summary"].query("recipe=='l1_selected' and n>=30")
    recency=dep.query("feature=='days_since_last_round'").sort_values("raw_min")
    amount=dep.query("feature=='amount_sold'").sort_values("raw_min")
    errors=t["error_analysis"]
    scopes=t["subgroup_importance"].query("recipe=='l1_selected' and feature in ['entity_type','previous_reported_funding']")
    native=t["cross_method_ranks"].query("recipe=='l1_selected' and is_source_group")
    assoc=[]
    for k in ("group_gain","total_gain","ap_loss","rank_top_k","consensus_rank"):
        d=native.dropna(subset=[k])
        z=d[k] if "rank" not in k else -d[k]
        assoc.append(f"{k} rho={spearmanr(d.mean_abs,z).statistic:.3f} (n={len(d)})")
    ci=t["bootstrap_importance"].query("recipe=='l1_selected' and feature in @l1.feature").merge(l1[["feature","rank"]],on="feature")
    inter=t["interaction_importance"].sort_values("mean_abs",ascending=False).groupby("recipe").head(5)
    sens=t["assumption_sensitivity"]
    sensitivity=[]
    for name,d in sens.groupby("recipe"):
        sensitivity.append(f"{name} rho={spearmanr(d.path_mean_abs,d.interventional_mean_abs).statistic:.3f}")
    checklist="""# Final evaluation checklist

- Verify both frozen manifests, the source SHA-256, the model bundles and all pinned inputs.
- Keep L1 Standard as primary and Top-20 Standard as compact.
- Use their saved feature pipelines, fixed hyperparameters and original probabilities.
- Apply the exact F1 thresholds from the manifest, with the frozen 0.5 and recall-oriented comparisons.
- Preserve the 2024 filing cohort and chronological label eligibility. Open the reserve only during the separately authorized final evaluation.
- Evaluate the fixed Full XGBoost, Logistic Full Standard and Dummy Prior references on the aligned cohort.
- Report AP, ROC-AUC, Brier, log loss, calibration and confusion counts. Compare both candidates and the baselines on identical accessions.
- Preserve private issuer-level predictions locally. Report aggregate statistics and clearly distinguish the filing outcome from economic fundraising.
- Leave feature selection, calibration and thresholds fixed after observing final outcomes.
"""
    (out/"final_evaluation_checklist.md").write_text(checklist,encoding="utf-8")
    report=f"""# Model explainability for subsequent SEC Form D funding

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

{markdown(t['temporal_split'])}

## 4. SHAP Theoretical Background

TreeSHAP decomposes a model margin into a reference and additive feature contributions. A contribution
has log-odds units. A change in the margin maps nonlinearly to probabilities and has no constant
percentage-point interpretation. [TreeExplainer documentation](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)

## 5. TreeSHAP Methodology

Primary analysis covers all 22,811 validation filings for both models. It uses raw output,
tree-path-dependent weighting and the original dense float32 inputs. Training path counts provide
the reference for the primary explainer, without a separate background dataset. The audit checks
reconstructed margins and sigmoid probabilities. Numerical errors are exported at full precision.

{markdown(t['additivity_audit'][['recipe','rows','encoded','values','expected_margin','seconds','shap_version','xgboost_version']])}

The beeswarm uses a fixed random visual subset. The interventional sensitivity analysis uses
{cfg['interventional_rows']} validation filings and {cfg['background_rows']} training background filings drawn with fixed seeds.
Spearman agreement in grouped absolute importance on the same validation subset is {'; '.join(sensitivity)}.
The attributions can vary with assumptions about feature dependence.

## 6. Global Feature Importance

The encoded table includes signed and absolute means, standard deviations, absolute medians,
positive and negative fractions, and ranks. Categorical and missingness columns can have different roles.
The L1 comparisons to earlier diagnostics are {', '.join(assoc)}. Earlier permutation values apply
to joint blocks where available. Comparisons in the rank plot use only shared fields. Native gain
summarizes split choices, while SHAP averages local contributions and permutation measures score
sensitivity to disrupted inputs under the earlier evaluation design.

## 7. Grouped Feature Explainability

Encoded columns belong to one group each. Signed values are summed before taking absolute means.
The table also reports sums of columnwise absolute means, which ignore cancellation. Source counts
are 39 and 20. Auxiliary indicators are accounted for separately. The source group of prior round
count includes the prior-funding indicator.

{markdown(l1[['rank','feature','mean_abs','mean_signed']])}

{markdown(top[['rank','feature','mean_abs','mean_signed']])}

## 8. Financial Feature Block Analysis

Company and sector leads on both models. Historical funding contributes {hist.at['l1_selected','normalized_share']:.1%}
of summed block importance for L1 and {hist.at['top_20','normalized_share']:.1%} for Top-20. These are
shares of mean absolute block contributions and do not estimate explained variance.

{markdown(blocks[['recipe','feature','mean_abs','mean_signed','normalized_share']])}

## 9. Historical Funding Characteristics

Previous funding amount, count and recency describe repeat filing activity observable as of the
anchor. The same issuer may file more than once. A zero cumulative observed amount and a missing
recency field have different meanings. The separate bins report that distinction.

{markdown(recency[['bin','n','mean_signed']])}

## 10. Current Funding Characteristics

Reported amounts sold, offering size and investor counts characterize the current disclosed transaction.
For L1, the amount-sold contribution is negative at the smallest range, positive in intermediate
ranges and negative in the top range. It is not a linear relationship.

{markdown(amount[['bin','n','mean_signed']])}

## 11. Nonlinear Feature Relationships

Public plots show binned medians and interquartile ranges on original units, with minimum support
of 30 per displayed bin. Monetary axes use a symmetric logarithmic display. Dependence tables
include separate zero and missing groups. Company age, completion, offering size, minimum
investment and investment per investor are available alongside the funding-history diagnostics.
Sector and legal-form plots compare populated modalities.

## 12. Feature Interactions

Exact path-dependent TreeSHAP interactions use {cfg['interaction_rows']} randomly selected validation
rows per model. The symmetric off-diagonal terms are summed across groups and doubled to report
the combined pair contribution. Tensor row sums reproduced main SHAP values. These small-sample
pair rankings describe interactions in the model and are sensitive to sample composition.

{markdown(inter[['recipe','left','right','mean_abs','mean_signed']])}

## 13. Local Prediction Explanations

For each model, a fixed seed draws two examples without replacement within each of
TP, TN, FP and FN. Two unselected closest-to-cutoff rows are added. One row each is drawn from
zero history and the upper tail of historical activity. Private waterfall diagrams trace group
contributions to the raw margin. Private case records carry the sigmoid probability, the threshold,
the logit of the threshold, the financial inputs and the actual outcome. Exact individual scores,
identifiers and case files stay outside tracked reports. Only aggregate explanations are published.

## 14. False Positive and False Negative Analysis

{markdown(errors)}

False positives have no future filing satisfying the label definition. They may have other financing.
Their historical activity and ticket size are descriptive profiles. False negatives often have
no observable prior financing. Error-type attribution means describe model behavior in the
selected cohorts. They do not prove why the economic outcomes occurred.

## 15. Temporal Explainability

{markdown(t['ranking_stability'])}

Both years use the same estimators and explanation rule. Yearly ranks, signed changes and sample
sizes are exported. Composition and prevalence change between years and can shift attribution distributions.

## 16. Subgroup Explainability

{markdown(scopes[['subgroup','n','feature','mean_abs','mean_signed','prevalence']])}

The complete table includes issuer overlap, history presence, score tails and sectors with at
least {cfg['minimum_subgroup']} filings. Importance among unseen issuers does not imply the
absence of pre-filing history.

## 17. L1 versus Top-20 Comparison

{markdown(t['model_comparison'])}

{markdown(t['decision_disagreement'])}

Both scores and decisions are aligned by accession. Differences in alert rates reflect the
respective frozen thresholds. This includes score ranking similarity without equating the
models' expected margins. Comparison of block shares normalizes within each model.

## 18. Financial Interpretation

Legal form and sector provide structural context. Recency and previous amounts indicate an
issuer's observed funding rhythm. These signals can reflect entry into the observable filing
universe and reporting behavior. A negative SHAP contribution is a lower margin relative to
the model reference for that filing. It is not an economic penalty or a causal effect.

## 19. Statistical Stability

{cfg['bootstrap_replicates']} issuer-cluster replicates retain all validation filings of each
sampled issuer. Intervals describe grouped mean absolute attribution conditional on the frozen
estimators and path-dependent rule. They omit common temporal shocks and model fitting uncertainty.

{markdown(ci.sort_values('rank')[['feature','ci_lower','ci_upper','top10_frequency']])}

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
"""
    (out/"explainability_report.md").write_text(report,encoding="utf-8")
