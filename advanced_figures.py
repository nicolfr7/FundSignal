"""Figures for chronological development experiments."""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.tree import plot_tree


def plot_all(folder, artifacts, tables, y, probabilities, names, tree_name):
    folder.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    comparison = tables["model_comparison"]
    best = comparison.set_index("model").loc[names]
    colors = dict(zip(names, ["#777777", "#284e80", "#c56329", "#51875a", "#8c4c73"]))

    def save(fig, name):
        fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    for key, classifier_curve in [("roc", roc_curve), ("precision_recall", precision_recall_curve)]:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for name in names:
            a, b, _ = classifier_curve(y, probabilities[name])
            x, yy = (a, b) if key == "roc" else (b, a)
            value = best.at[name, "roc_auc" if key == "roc" else "average_precision"]
            ax.plot(x, yy, color=colors[name], label=f"{name} ({value:.3f})")
        if key == "roc":
            ax.plot([0, 1], [0, 1], "--", color="gray", label="Random ranking")
            ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Validation ROC by model family")
        else:
            ax.axhline(y.mean(), linestyle="--", color="gray", label="Validation prevalence")
            ax.set(xlabel="Recall", ylabel="Precision", title="Validation precision–recall by model family")
        ax.legend(fontsize=8)
        save(fig, f"global_{key}")

    fig, ax = plt.subplots(figsize=(10, 5))
    best[["roc_auc", "average_precision", "f1"]].plot.bar(ax=ax, rot=20)
    ax.set(ylabel="Score", xlabel="", ylim=(0, 1), title="Validation model comparison")
    save(fig, "model_comparison")

    fig, axes = plt.subplots(1, len(names), figsize=(16, 3.4), layout="constrained")
    for ax, name in zip(axes, names):
        row = best.loc[name]
        cells = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
        ax.imshow(cells, cmap="Blues", vmin=0, vmax=len(y))
        for (i, j), count in np.ndenumerate(cells):
            ax.text(j, i, f"{count:,}", ha="center", va="center", color="white" if count > len(y)/2 else "black")
        ax.set(title=name.replace("_", "\n", 1), xlabel="Predicted", ylabel="Actual", xticks=[0, 1], yticks=[0, 1])
    save(fig, "confusion_matrices")

    fig, ax = plt.subplots(figsize=(10, 5))
    best[["train_average_precision", "average_precision"]].rename(
        columns={"train_average_precision": "Train", "average_precision": "Validation"}).plot.bar(ax=ax, rot=20)
    ax.set(ylabel="Average precision", xlabel="", title="Train versus validation", ylim=(0, 1))
    save(fig, "train_vs_validation")

    permutation = tables["permutation_importance"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), layout="constrained")
    for ax, (model, rows) in zip(axes, permutation.groupby("model", sort=False)):
        top = rows.nlargest(9, "mean_ap_loss").sort_values("mean_ap_loss")
        ax.barh(top.source_feature, top.mean_ap_loss, xerr=top.std_ap_loss, color="#326f83")
        ax.set(title=model, xlabel="Average precision lost after permutation")
    save(fig, "feature_importance")

    primary = comparison.loc[comparison.family.isin(["decision_tree", "random_forest", "xgboost"]) & comparison.filing_year]
    for kind, dimensions, title in [
        ("ablation_study", ["family", "configuration"], "Historical feature ablation"),
        ("standard_vs_balanced", ["family", "weighting"], "Full designs by class weighting"),
    ]:
        data = primary.query("weighting == 'standard'") if kind == "ablation_study" else primary.query("configuration == 'full'")
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        plot_metrics = ["average_precision", "brier"] if kind == "ablation_study" else ["recall", "precision"]
        for ax, key in zip(axes, plot_metrics):
            data.pivot(index=dimensions[0], columns=dimensions[1], values=key).plot.bar(ax=ax, rot=15)
            ax.set(title=key.replace("_", " ").title(), xlabel="", ylim=(0, 1) if key != "brier" else None)
        fig.suptitle(title)
        save(fig, kind)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for name in names:
        rows = tables["calibration_results"].loc[lambda x: x.model.eq(name)]
        ax.plot(rows.mean_probability, rows.observed_rate, "o-", label=name, color=colors[name])
    ax.set(title="Validation calibration by predicted probability bin", xlabel="Mean predicted probability",
           ylabel="Observed rate", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    save(fig, "calibration")

    fig, axes = plt.subplots(1, len(names), figsize=(15, 4), layout="constrained")
    for ax, name in zip(axes, names):
        for label, color in [(0, "#246b8c"), (1, "#b65f31")]:
            p = probabilities[name][y == label]
            ax.hist(p, bins=np.linspace(0, 1, 25), weights=np.full(len(p), 1/len(p)),
                    color=color, histtype="step", label=f"Observed {label}", linewidth=1.6)
        ax.set(title=name.replace("_", "\n", 1), xlabel="Probability", ylabel="Within-class fraction")
    axes[0].legend(fontsize=8)
    save(fig, "probability_distributions")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for ax, name in zip(axes.ravel(), names[1:]):
        rows = tables["threshold_analysis"].loc[lambda x: x.model.eq(name)]
        ax.plot(rows.threshold, rows.recall, label="Recall")
        ax.plot(rows.threshold, rows.precision.where(rows.precision_defined), label="Precision")
        ax.plot(rows.threshold, rows.f1, label="F1")
        ax.axvline(.5, linestyle="--", color="gray")
        ax.set(title=name, xlabel="Threshold", ylabel="Score", ylim=(0, 1))
    axes[0, 0].legend(fontsize=8)
    save(fig, "threshold_analysis")

    for label, segment in [("performance_by_year", ["year"]), ("subgroup_performance", ["issuer_overlap", "history"])]:
        rows = tables["subgroup_performance"].loc[lambda x: x.segment.isin(segment) & x.model.isin(names[1:])]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
        for ax, key in zip(axes, ["roc_auc", "average_precision"]):
            rows.pivot(index="group", columns="model", values=key).plot.bar(ax=ax, rot=18, color=[colors[n] for n in sorted(names[1:])])
            ax.set(title=key.replace("_", " ").title(), xlabel="", ylim=(0, 1))
            ax.legend(fontsize=7)
        save(fig, label)

    benchmark = tables["benchmark_results"].query("family != 'dummy' and filing_year")
    fig, ax = plt.subplots(figsize=(9, 5))
    benchmark.query("configuration == 'full'").pivot(
        index="family", columns="weighting", values="fit_seconds").plot.bar(ax=ax, rot=15, logy=True)
    ax.set(title="Full model training time", xlabel="", ylabel="Wall seconds (log scale)")
    save(fig, "training_time")

    fig, ax = plt.subplots(figsize=(9, 5))
    merged = benchmark.merge(comparison[["model", "average_precision"]], on="model")
    for family, group in merged.groupby("family"):
        ax.scatter(group.artifact_bytes / (1024**2), group.average_precision, label=family, alpha=.75)
    ax.set(xscale="log", xlabel="Compressed pipeline size (MiB)", ylabel="Validation average precision",
           title="Performance and deployment size")
    ax.legend()
    save(fig, "performance_vs_complexity")

    artifact = joblib.load(artifacts / f"{tree_name}.joblib")["pipeline"]
    fig, ax = plt.subplots(figsize=(19, 8))
    feature_names = list(artifact.named_steps["preprocessor"].get_feature_names_out())
    plot_tree(artifact.named_steps["classifier"], feature_names=[v.split("__", 1)[-1] for v in feature_names],
              max_depth=2, filled=True, rounded=True, precision=3, fontsize=9, ax=ax)
    ax.set_title(f"Decision tree first three levels · {tree_name}")
    save(fig, "decision_tree")
