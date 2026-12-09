"""Plot compact, publication-ready feature-selection diagnostics."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_all(folder, tables, shortlist):
    folder.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    cv = tables["internal_cv_results"]
    pareto = tables["pareto_frontier"]
    ranking = tables["feature_rankings"]
    stability = tables["selection_stability"]
    color = "#23627d"
    secondary = "#b36435"

    def save(fig, name):
        fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), layout="constrained")
    for column, label, ax in zip(("average_precision", "roc_auc", "brier"),
                                 ("Average precision", "ROC-AUC", "Brier score"), axes):
        for year, data in cv.loc[cv.configuration.str.startswith("top_")].groupby("fold"):
            data = data.sort_values("group_count")
            ax.plot(data.group_count, data[column], "o-", label=str(year), linewidth=1.7)
        ax.set(xlabel="Source groups", ylabel=label, title=f"{label} by Top-K budget")
    axes[0].legend(title="Fold validation")
    save(fig, "feature_selection_curves")

    fig, ax = plt.subplots(figsize=(9, 5))
    ordered = pareto.sort_values("gap")
    ax.barh(ordered.configuration, ordered.gap, color=color)
    ax.set(xlabel="Training AP minus validation AP", title="Average train–validation gap across folds")
    save(fig, "train_validation_gap")

    top = stability.head(16).group
    comparison = (ranking.loc[ranking.group.isin(top) & ranking.fold.isin(["2016", "2017"])]
                  .pivot(index="group", columns="fold", values="consensus_rank").reindex(top))
    ax = comparison.iloc[::-1].plot.barh(figsize=(10, 7), color=[color, secondary])
    ax.set(xlabel="Consensus rank (smaller is stronger)", ylabel="", title="Ranking across internal years")
    save(ax.figure, "ranking_stability")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    p = tables["permutation_summary"]
    names = p.groupby("block").ap_loss.mean().nlargest(12).sort_values().index
    for k, (year, data) in enumerate(p.groupby("fold")):
        values = data.set_index("block").reindex(names)
        ax.errorbar(values.ap_loss, np.arange(len(values)) + (.12 if k else -.12), xerr=values.ap_sd,
                    fmt="o", color=[color, secondary][k], label=year, capsize=2)
    ax.axvline(0, color="gray", linewidth=1)
    ax.set(yticks=np.arange(len(names)), yticklabels=names, xlabel="Average precision lost after permutation",
           title="Held-out grouped permutation importance")
    ax.legend(title="Fold validation")
    save(fig, "grouped_permutation_importance")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, layout="constrained")
    paths = tables["l1_coefficients"]
    for ax, (year, rows) in zip(axes, paths.groupby("fold")):
        top = rows.loc[rows.C.eq(.1)].assign(magnitude=lambda x: x.coefficient.abs()).nlargest(7, "magnitude").encoded_column
        for name, group in rows.loc[rows.encoded_column.isin(top)].groupby("encoded_column"):
            ax.plot(group.C, group.coefficient, marker="o", label=name.split("__", 1)[-1], markersize=3)
        ax.set(xscale="log", xlabel="C", ylabel="Log-odds coefficient", title=f"L1 path · validation {year}")
        ax.legend(fontsize=7)
    save(fig, "l1_path")

    shap = tables["shap_importance"]
    if not shap.empty:
        data = shap.loc[~shap.filing_year & shap["sample"].eq("validation")]
        order = data.groupby("group").mean_abs_shap.mean().nlargest(12).sort_values().index
        plot = data.pivot(index="group", columns="fold", values="mean_abs_shap").reindex(order)
        ax = plot.plot.barh(figsize=(9, 6), color=[color, secondary])
        ax.set(xlabel="Mean absolute grouped SHAP value (log-odds)", ylabel="", title="Validation Tree SHAP")
        save(ax.figure, "shap_summary")

    top = stability.head(18).set_index("group")
    ax = top[["l1_selection_frequency", "top_20_frequency"]].iloc[::-1].plot.barh(figsize=(9, 7),
                                                                                  color=[color, secondary])
    ax.set(xlabel="Fraction of internal folds", ylabel="", xlim=(0,1.05), title="Frequency of selection")
    ax.legend(["L1 nonzero", "Top-20 gain rank"])
    save(ax.figure, "selection_frequency")

    fig, ax = plt.subplots(figsize=(10, 5))
    label_offsets = {"consensus": (6, -14), "top_35": (7, -16),
                     "l1_selected": (-55, 18), "reduced": (6, 14)}
    for row in pareto.itertuples():
        marker = "D" if row.pareto else "o"
        ax.scatter(row.groups, row.average_precision, c=color if row.pareto else "#a1a1a1", marker=marker, s=55)
        ax.annotate(row.configuration, (row.groups, row.average_precision), xytext=label_offsets.get(row.configuration, (6, 5)),
                    textcoords="offset points", fontsize=8)
    ax.set(xlabel="Mean source-group count", ylabel="Mean internal AP",
           title="Pareto-efficient designs (diamonds include six objectives)")
    ax.margins(x=.13, y=.16)
    save(fig, "pareto_frontier")

    selected = tables["selected_features"]
    plot = selected.pivot(index="group", columns="configuration", values="selected").astype(int)
    order = stability.set_index("group").index.intersection(plot.index, sort=False)
    fig, ax = plt.subplots(figsize=(max(5, 2.4*len(shortlist)), 11), layout="constrained")
    ax.imshow(plot.loc[order], cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set(yticks=np.arange(len(order)), yticklabels=order, xticks=np.arange(len(plot.columns)),
           xticklabels=plot.columns, title="Frozen source designs")
    ax.tick_params(axis="y", labelsize=8)
    save(fig, "selected_feature_groups")

    ref = cv.query("configuration in ['full','no_history']")
    ax = ref.pivot(index="fold", columns="configuration", values="average_precision").plot.bar(
        figsize=(8, 4.5), rot=0, color=[color, secondary])
    ax.set(xlabel="Validation year", ylabel="Average precision", ylim=(0, 1),
           title="Historical funding versus current filing inputs")
    ax.legend(["Full", "Current filing only"])
    save(ax.figure, "financial_history_ablation")
