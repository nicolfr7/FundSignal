"""Binary evaluation, grouped uncertainty, diagnostics and baseline figures."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import xlogy
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

RANK_METRICS = ("roc_auc", "average_precision")
BOOT_METRICS = (*RANK_METRICS, "f1", "recall", "brier", "balanced_accuracy")


def metrics(y, p, threshold=.5, weights=None, *, ranking=True):
    y, p = np.asarray(y), np.asarray(p)
    if y.ndim != 1 or y.shape != p.shape or not len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected aligned nonempty binary targets and probabilities.")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be finite and lie in [0, 1].")
    w = np.ones(len(y), dtype=int) if weights is None else np.asarray(weights)
    pred = p >= threshold
    tp, fn, tn, fp = [w[condition].sum() for condition in (pred & (y == 1), ~pred & (y == 1),
                                                           ~pred & (y == 0), pred & (y == 0))]
    positive, negative = tp + fn, tn + fp

    def ratio(n, d, fallback=np.nan):
        return n / d if d else fallback

    precision = ratio(tp, tp + fp, 0.)
    recall, specificity = ratio(tp, positive), ratio(tn, negative)
    clipped = p.clip(np.finfo(float).eps, 1 - np.finfo(float).eps)
    denominator = np.sqrt(float(tp + fp) * positive * negative * (tn + fn))
    result = {
        "n": int(w.sum()), "positives": int(positive), "negatives": int(negative),
        "positive_rate": ratio(positive, positive + negative), "mean_probability": np.average(p, weights=w),
        "accuracy": ratio(tp + tn, positive + negative), "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision, "precision_defined": bool(tp + fp), "recall": recall,
        "specificity": specificity, "f1": ratio(2 * tp, 2 * tp + fp + fn, 0.),
        "log_loss": -np.average(xlogy(y, clipped) + xlogy(1-y, 1-clipped), weights=w),
        "brier": np.average((p-y)**2, weights=w), "mcc": ratio(tp * tn - fp * fn, denominator, 0.),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }
    if ranking:
        result.update(roc_auc=roc_auc_score(y, p, sample_weight=weights) if positive and negative else np.nan,
                      average_precision=average_precision_score(y, p, sample_weight=weights) if positive else np.nan)
    return result


def calibration(y, p):
    """Group ranked probabilities without splitting ties into artificial deciles."""
    data = pd.DataFrame({"target": y, "probability": p})
    if data.probability.nunique() == 1:
        data["bin"] = "constant"
    else:
        data["bin"] = pd.qcut(data.probability, q=10, duplicates="drop").astype("string")
        # Large point masses can collapse all quantile edges to one boundary.
        if data.bin.isna().any() or data.bin.nunique() < 2:
            data["bin"] = data.probability.map(lambda v: f"score={v:g}") if data.probability.nunique() <= 10 else (
                pd.cut(data.probability, 10, include_lowest=True).astype("string"))
    return (data.sort_values("probability").groupby("bin", sort=False)
            .agg(n=("target", "size"), positives=("target", "sum"), observed_rate=("target", "mean"),
                 mean_probability=("probability", "mean"), min_probability=("probability", "min"),
                 max_probability=("probability", "max")).reset_index())


def grouped_bootstrap(y, probabilities, cik, replicates, seed, threshold, contrasts=()):
    """Resample entire issuers with replacement and reuse draws across models."""
    codes, groups = pd.factorize(cik)
    rng = np.random.default_rng(seed)
    samples = {name: [] for name in probabilities}
    for _ in range(replicates):
        draws = rng.integers(len(groups), size=len(groups))
        weights = np.bincount(draws, minlength=len(groups))[codes]
        for name, p in probabilities.items():
            result = metrics(y, p, threshold, weights)
            samples[name].append([result[key] for key in BOOT_METRICS])
    arrays = {name: np.asarray(values) for name, values in samples.items()}
    rows = []
    for name, values in [*arrays.items(), *((f"{a} minus {b}", arrays[a] - arrays[b]) for a, b in contrasts)]:
        for key, series in zip(BOOT_METRICS, values.T):
            low, high = np.nanquantile(series, [.025, .975])
            rows.append((name, key, len(groups), int(np.isfinite(series).sum()), low, high))
    return pd.DataFrame(rows, columns=["model_or_contrast", "metric", "issuers", "replicates", "ci_lower", "ci_upper"])


def make_figures(folder, y, probabilities, tables, main_names):
    """Render validation diagnostics and comparisons at 300 DPI."""
    folder.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    palette = dict(zip(main_names, plt.get_cmap("tab10").colors))
    validation = tables["validation_metrics"].set_index("model").loc[main_names]
    train = tables["train_metrics"].set_index("model").loc[main_names]
    prevalence = np.mean(y)

    def save(fig, name):
        fig.savefig(folder / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    for kind in ["roc", "precision_recall"]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for name in main_names:
            p = probabilities[name]
            if kind == "roc":
                x, yy, _ = roc_curve(y, p)
                value = validation.at[name, "roc_auc"]
            else:
                yy, x, _ = precision_recall_curve(y, p)
                value = validation.at[name, "average_precision"]
            ax.plot(x, yy, label=f"{name} ({value:.3f})", color=palette[name], alpha=.83)
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "--", color="gray", label="Random ranking")
            ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Validation ROC curves")
        else:
            ax.axhline(prevalence, linestyle="--", color="gray", label=f"Prevalence ({prevalence:.3f})")
            ax.set(xlabel="Recall", ylabel="Precision", title="Validation precision–recall curves")
        ax.legend(fontsize=8)
        save(fig, kind)

    fig, axes = plt.subplots(2, 4, figsize=(13, 7), layout="constrained")
    for ax, name in zip(axes.ravel(), main_names):
        row = validation.loc[name]
        cells = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
        ax.imshow(cells, cmap="Blues", vmin=0, vmax=len(y))
        for (i, j), count in np.ndenumerate(cells):
            ax.text(j, i, f"{count:,}", ha="center", va="center", color="white" if count > len(y)/2 else "#192c39")
        ax.set(title=name, xlabel="Predicted", ylabel="Actual", xticks=[0, 1], yticks=[0, 1])
    save(fig, "confusion_matrices")

    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, layout="constrained")
    for ax, name in zip(axes.ravel(), main_names):
        for label, color in [(0, "#246a8d"), (1, "#be591d")]:
            weights = np.full(np.sum(y == label), 1 / np.sum(y == label))
            ax.hist(probabilities[name][y == label], bins=np.linspace(0, 1, 26), weights=weights,
                    histtype="step", linewidth=1.6, label=f"Actual {label}", color=color)
        ax.set(title=name, xlabel="Predicted probability", ylabel="Within-class fraction")
    axes[0, 0].legend(fontsize=8)
    save(fig, "probability_distributions")

    for comparison, columns, title in [
        ("model_performance", ["roc_auc", "average_precision", "f1", "balanced_accuracy"], "Validation performance"),
        ("feature_configuration", ["roc_auc", "average_precision", "f1"], "Feature configurations by weighting"),
        ("standard_vs_balanced", ["precision", "recall", "f1", "brier"], "Standard and balanced logistic regression"),
    ]:
        subset = validation if comparison == "model_performance" else validation.loc[main_names[2:]]
        ax = subset[columns].plot.bar(figsize=(11, 5), rot=25, color=["#176683", "#c35f24", "#457657", "#7a526f"][:len(columns)])
        ax.set(ylabel="Metric value", xlabel="", title=title, ylim=(0, 1))
        ax.legend([c.replace("_", " ").title() for c in columns], fontsize=8)
        save(ax.figure, comparison)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for key, ax in zip(RANK_METRICS, axes):
        pd.DataFrame({"Train": train[key], "Validation": validation[key]}).plot.bar(ax=ax, rot=45)
        ax.set(title=key.replace("_", " ").upper(), xlabel="", ylim=(0, 1))
    save(fig, "train_vs_validation")

    cal = tables["calibration_results"]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for name in main_names:
        rows = cal.loc[cal.model.eq(name)]
        ax.plot(rows.mean_probability, rows.observed_rate, "o-", color=palette[name], label=name, ms=4)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed positive rate", title="Validation calibration", xlim=(-.02, 1.02), ylim=(-.02, 1.02))
    ax.legend(fontsize=8)
    save(fig, "calibration")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True, layout="constrained")
    for ax, name in zip(axes.ravel(), main_names[2:]):
        rows = cal.loc[cal.model.eq(name)]
        x = np.arange(1, len(rows)+1)
        ax.bar(x, rows.observed_rate, label="Observed", color="#83b0c2")
        ax.plot(x, rows.mean_probability, "o-", label="Predicted", color="#9e481e", ms=3)
        ax.set(title=name, xlabel="Probability bin (ascending)", ylabel="Rate", xticks=x, ylim=(0, 1))
    axes[0, 0].legend(fontsize=8)
    save(fig, "calibration_deciles")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True, layout="constrained")
    thresholds = tables["threshold_analysis"]
    for ax, name in zip(axes.ravel(), main_names[2:]):
        rows = thresholds.loc[thresholds.model.eq(name)]
        ax.plot(rows.threshold, rows.precision.where(rows.precision_defined), label="Precision")
        ax.plot(rows.threshold, rows.recall, label="Recall")
        ax.axvline(.5, linestyle="--", color="gray")
        ax.set(title=name, xlabel="Threshold", ylabel="Rate", ylim=(0, 1))
    axes[0, 0].legend(fontsize=8)
    save(fig, "precision_recall_by_threshold")

    rows = tables["subgroup_performance"].query("segment == 'year' and model in @main_names")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, key in zip(axes, RANK_METRICS):
        rows.pivot(index="model", columns="group", values=key).reindex(main_names).plot.bar(ax=ax, rot=40)
        ax.set(title=key.replace("_", " ").upper(), xlabel="", ylim=(0, 1))
    save(fig, "validation_year")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    coefficients = tables["feature_coefficients"]
    for ax, name in zip(axes, [main_names[2], main_names[3]]):
        coef = coefficients.loc[coefficients.model.eq(name)].sort_values("coefficient")
        top = pd.concat([coef.head(7), coef.tail(7)])
        ax.barh(top.feature.str.split("__", n=1).str[-1], top.coefficient,
                color=np.where(top.coefficient.gt(0), "#176683", "#ad532d"))
        ax.set(title=name, xlabel="Log-odds coefficient")
    save(fig, "feature_coefficients")
