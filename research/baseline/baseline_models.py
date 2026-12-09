"""Train and evaluate temporal SEC Form D baseline models on development only."""

from __future__ import annotations

import argparse
import json
import platform
import warnings
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from research.evaluation.model_evaluation import calibration, grouped_bootstrap, make_figures, metrics
from research.data_preparation.prepare_training_data import ARTIFACTS as PREPROCESSING_ARTIFACTS
from research.data_preparation.prepare_training_data import ROOT, SEC, load_config
from research.data_preparation.preprocessing import CANDIDATES, CATEGORICAL, HISTORY, HISTORY_INDICATORS, ID, LOG_LINEAR, TARGET, make_preprocessor

CONFIG = ROOT / "configs" / "baseline_config.json"
REPORTS = ROOT / "reports" / "baseline"
ARTIFACTS = ROOT / "artifacts" / "baseline"
SPLITS = ("train", "validation")
MODES = ("standard", "balanced")
COMPARISON_KEYS = ("roc_auc", "average_precision", "f1", "recall", "brier", "precision", "fp", "log_loss")


def split_contract(artifacts):
    """Load only development outcomes and verify the fixed temporal contract."""
    config = load_config(artifacts / "run_config.json")
    expected = {"train": 47935, "purge_before_validation": 21325, "validation": 22811,
                "purge_before_test": 22225, "test": 7006}
    starts = ["2013-01-01", "2018-01-01", "2020-01-01", "2022-01-01", "2024-01-01", "2024-10-01"]
    if (config["expected_rows"] != expected or config["horizon_months"] != 24 or
            config["validation_start"] != starts[2] or config["test_start"] != starts[4] or
            not config["include_filing_year"]):
        raise ValueError("The preprocessing artifacts do not match the required baseline protocol.")
    metadata, labels, overview = {}, {}, []
    all_accessions = set()
    for i, (name, n) in enumerate(expected.items()):
        frame = pd.read_csv(artifacts / f"{name}_metadata.csv", dtype={c: str for c in ID[:3]},
                            parse_dates=["filing_date"])
        dates = frame.filing_date
        if (len(frame) != n or list(frame.columns) != ID or frame.isna().any().any() or
                not dates.is_monotonic_increasing or not dates.between(starts[i], starts[i+1], inclusive="left").all()):
            raise ValueError(f"Unexpected metadata for {name}.")
        accessions = set(frame.accession_number)
        if len(accessions) != n or all_accessions.intersection(accessions):
            raise ValueError("An accession appears multiple times across split rows.")
        all_accessions.update(accessions)
        deadline = (dates + pd.DateOffset(months=24)).max()
        if name in SPLITS:
            if deadline >= pd.Timestamp(starts[i+2]):
                raise ValueError(f"The 24-month purge failed for {name}.")
            target = pd.read_csv(artifacts / f"{name}_labels.csv")
            if list(target.columns) != [TARGET] or len(target) != n or set(target[TARGET]) != {0, 1}:
                raise ValueError(f"Invalid development labels for {name}.")
            metadata[name] = frame
            labels[name] = target[TARGET].to_numpy()
        overview.append((name, n, dates.min(), dates.max(), deadline))
    return config, metadata, labels, pd.DataFrame(overview, columns=["split", "rows", "first_date", "last_date", "last_deadline"])


def raw_development(metadata, config, path):
    """Read only candidate values for train and validation, aligned by accession."""
    train_rows = len(metadata["train"])
    skipped = config["expected_rows"]["purge_before_validation"]
    raw = pd.read_csv(path, usecols=["accession_number", *CANDIDATES], dtype={c: str for c in CATEGORICAL},
                      skiprows=range(train_rows + 1, train_rows + skipped + 1),
                      nrows=train_rows + len(metadata["validation"]))
    result = {}
    for name, offset in [("train", 0), ("validation", train_rows)]:
        selected = raw.iloc[offset:offset+len(metadata[name])]
        if not np.array_equal(selected.accession_number, metadata[name].accession_number):
            raise ValueError(f"Raw development rows do not align for {name}.")
        result[name] = selected.loc[:, list(CANDIDATES)].reset_index(drop=True)
    return result


def validate_design(preprocessor, configuration, widths, include_year, matrices, metadata):
    names = preprocessor.get_feature_names_out()
    tokens = {name.split("__", 1)[1] for name in names}
    if tokens.intersection([*ID, TARGET]) or len(set(names)) != len(names):
        raise ValueError("Forbidden or duplicated encoded feature.")
    if ("filing_year" in tokens) != include_year or len(names) != widths[configuration] - int(not include_year):
        raise ValueError(f"Unexpected encoded width for {configuration}.")
    if configuration == "no_history":
        forbidden = {*HISTORY, *HISTORY_INDICATORS, *(LOG_LINEAR.get(h, h) for h in HISTORY)}
        if any(t.removesuffix("_unknown") in forbidden for t in tokens):
            raise ValueError("Historical signal leaked into the no-history design.")
    for name, X in matrices.items():
        if X.shape != (len(metadata[name]), len(names)) or not np.isfinite(X.data).all():
            raise ValueError(f"Invalid sparse design for {configuration}/{name}.")
    return names


def fit_logistic(X, y, weighting, config):
    """Use explicit l1_ratio=0 with the pinned sklearn API for pure L2."""
    estimator = LogisticRegression(C=1., l1_ratio=0., solver="lbfgs", max_iter=config["max_iter"],
                                   tol=config["tolerance"], class_weight=None if weighting == "standard" else "balanced",
                                   random_state=config["seed"])
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        estimator.fit(X, y)
    iterations = int(estimator.n_iter_.max())
    if iterations >= estimator.max_iter or any(issubclass(w.category, ConvergenceWarning) for w in found):
        raise RuntimeError(f"Logistic regression failed to converge in {iterations} iterations.")
    return estimator, iterations, " | ".join(str(w.message) for w in found)


def dataframe_metrics(probabilities, labels, experiments, threshold):
    rows = {split: [] for split in SPLITS}
    for model, experiment in experiments.items():
        for split in SPLITS:
            rows[split].append({"model": model, **experiment, **metrics(labels[split], probabilities[split][model], threshold)})
    return {f"{split}_metrics": pd.DataFrame(results) for split, results in rows.items()}


def compare_experiments(validation):
    lookup = validation.set_index("model")
    comparisons = []
    for weight in MODES:
        for left, right in [("full", "no_history"), ("full", "reduced"), ("reduced", "no_history")]:
            comparisons.append(("feature_ablation", f"{left}_{weight}", f"{right}_{weight}"))
    for feature in ["full", "reduced", "no_history"]:
        comparisons.append(("class_weight", f"{feature}_balanced", f"{feature}_standard"))
        for weight in MODES:
            original = f"{feature}_{weight}"
            comparisons.append(("filing_year", f"{original}_no_year", original))
    return pd.DataFrame([{"comparison": kind, "model": a, "reference": b,
                          **{f"delta_{k}": lookup.at[a, k] - lookup.at[b, k] for k in COMPARISON_KEYS}}
                         for kind, a, b in comparisons])


def subgroup_metrics(y, probabilities, metadata, raw, config):
    val = metadata["validation"]
    history = raw["validation"].previous_round_count.fillna(-1)
    known = val.cik.isin(metadata["train"].cik)
    groups = [
        ("issuer_overlap", "Seen in train", known), ("issuer_overlap", "Absent from train", ~known),
        ("history", "Prior observed funding", history.gt(0)), ("history", "No prior observed funding", history.eq(0)),
    ]
    if history.lt(0).any():
        groups.append(("history", "Unknown prior funding", history.lt(0)))
    years = val.filing_date.dt.year
    groups.extend(("year", str(year), years.eq(year)) for year in sorted(years.unique()))
    industry = raw["validation"].industry.astype("string").str.strip()
    for name, count in industry.value_counts().items():
        mask = industry.eq(name).fillna(False)
        positives = int(y[mask].sum())
        if count >= config["sector_min_rows"] and min(positives, count - positives) >= config["sector_min_per_class"]:
            groups.append(("industry", name, mask))
    results = []
    for segment, group, mask in groups:
        mask = mask.to_numpy(dtype=bool)
        if mask.any():
            for model, p in probabilities.items():
                results.append({"model": model, "segment": segment, "group": group,
                                **metrics(y[mask], p[mask], config["threshold"])})
    return pd.DataFrame(results)


def export_coefficients(model, names, estimator):
    values = estimator.coef_[0]
    return pd.DataFrame({"model": model, "feature": names, "coefficient": values, "odds_ratio": np.exp(values),
                         "absolute_rank": pd.Series(abs(values)).rank(ascending=False, method="min").astype(int),
                         "scale": ["one training SD on the working scale" if n.startswith("numeric__") else
                                   "one-unit indicator change" if n.startswith("indicator__") else
                                   "one-hot coefficient; compare within field" for n in names]})


def run(config_path=CONFIG, report_dir=REPORTS, artifact_dir=ARTIFACTS, preprocessing_dir=PREPROCESSING_ARTIFACTS):
    from research.baseline.baseline_report import write_report

    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    report_dir, artifact_dir, preprocessing_dir = map(Path, [report_dir, artifact_dir, preprocessing_dir])
    table_dir = report_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    prep_config, metadata, labels, overview = split_contract(preprocessing_dir)
    raw = raw_development(metadata, prep_config, SEC / "ml" / "funding_ml_dataset.csv.gz")
    probs = {split: {} for split in SPLITS}
    experiments, coefficient_frames, fitted = {}, [], []

    def record(name, configuration, weighting, include_year, preprocessor, X, estimator, iterations=0, warning_text=""):
        experiments[name] = {"configuration": configuration, "weighting": weighting,
                             "filing_year": include_year, "features": X["train"].shape[1]}
        for split in SPLITS:
            probs[split][name] = estimator.predict_proba(X[split])[:, 1]
        artifact = Pipeline([("preprocessor", preprocessor), ("classifier", estimator)])
        file = artifact_dir / f"{name}.joblib"
        joblib.dump(artifact, file, compress=3)
        restored = joblib.load(file)
        np.testing.assert_allclose(restored.predict_proba(raw["validation"].head(12))[:, 1],
                                   probs["validation"][name][:12], rtol=1e-8, atol=1e-10)
        fitted.append({"model": name, "iterations": iterations, "converged": True,
                       "warnings": warning_text, "intercept": estimator.intercept_[0] if iterations else np.nan,
                       "parameters": json.dumps(estimator.get_params(), sort_keys=True)})

    majority = np.bincount(labels["train"]).argmax()
    if majority != np.bincount(labels["validation"]).argmax():
        raise ValueError("Train and validation do not share the majority class.")
    dummy_seeds = []
    widths = config["expected_widths"]
    for include_year in (True, False):
        for configuration in widths:
            if include_year:
                pre = joblib.load(preprocessing_dir / f"{configuration}_linear.joblib")
                X = {split: load_npz(preprocessing_dir / f"{configuration}_linear_{split}.npz").tocsr() for split in SPLITS}
                for split in SPLITS:
                    np.testing.assert_allclose(pre.transform(raw[split].head(12)).toarray(), X[split][:12].toarray())
            else:
                pre = make_preprocessor(configuration, "linear", min_count=prep_config["rare_min_count"],
                                        include_filing_year=False).fit(raw["train"])
                X = {split: pre.transform(raw[split]).tocsr() for split in SPLITS}
            names = validate_design(pre, configuration, widths, include_year, X, metadata)
            if include_year and configuration == "full":
                for strategy in ["most_frequent", "stratified"]:
                    dummy = DummyClassifier(strategy=strategy, random_state=config["seed"]).fit(X["train"], labels["train"])
                    record(f"dummy_{strategy}", "dummy", strategy, True, pre, X, dummy)
                baseline = metrics(labels["validation"], probs["validation"]["dummy_most_frequent"])
                np.testing.assert_allclose(baseline["accuracy"], np.mean(labels["validation"] == majority))
                for seed in range(config["seed"], config["seed"] + config["dummy_seeds"]):
                    dummy = DummyClassifier(strategy="stratified", random_state=seed).fit(X["train"], labels["train"])
                    p = dummy.predict_proba(X["validation"])[:, 1]
                    dummy_seeds.append({"seed": seed, **metrics(labels["validation"], p, config["threshold"])})
            for weighting in MODES:
                name = f"{configuration}_{weighting}" + ("" if include_year else "_no_year")
                estimator, iterations, warning_text = fit_logistic(X["train"], labels["train"], weighting, config)
                record(name, configuration, weighting, include_year, pre, X, estimator, iterations, warning_text)
                coefficient_frames.append(export_coefficients(name, names, estimator))

    result = dataframe_metrics(probs, labels, experiments, config["threshold"])
    result["model_comparison"] = result["validation_metrics"].merge(
        result["train_metrics"][["model", "roc_auc", "average_precision", "f1"]], on="model", suffixes=("", "_train"))
    result["ablation_results"] = compare_experiments(result["validation_metrics"])
    result["feature_coefficients"] = pd.concat(coefficient_frames, ignore_index=True)
    result["convergence"] = pd.DataFrame(fitted)
    result["stratified_seeds"] = pd.DataFrame(dummy_seeds)
    result["stratified_seed_summary"] = result["stratified_seeds"].drop(columns=["seed", "precision_defined"]).agg(
        ["mean", "std", "min", "max"]).T.rename_axis("metric").reset_index()
    result["temporal_split"] = overview
    y = labels["validation"]
    val = probs["validation"]
    main_names = [name for name in experiments if experiments[name]["filing_year"]]
    grid = np.arange(config["threshold_grid"][0], config["threshold_grid"][1] + 1e-9, config["threshold_grid"][2])
    result["threshold_analysis"] = pd.DataFrame([
        {"model": name, "threshold": cut, **metrics(y, p, cut, ranking=False)} for name, p in val.items() for cut in grid])
    result["calibration_results"] = pd.concat([calibration(y, p).assign(model=name) for name, p in val.items()], ignore_index=True)
    result["subgroup_performance"] = subgroup_metrics(y, val, metadata, raw, config)
    contrasts = [(f"full_{w}", f"no_history_{w}") for w in MODES] + [("full_balanced", "full_standard")]
    result["bootstrap_intervals"] = grouped_bootstrap(
        y, {name: val[name] for name in main_names}, metadata["validation"].cik,
        config["bootstrap_replicates"], config["seed"], config["threshold"], contrasts)
    for name, frame in result.items():
        frame.to_csv(table_dir / f"{name}.csv", index=False)
    predictions = metadata["validation"].assign(target_24m=y, **val)
    predictions.to_csv(artifact_dir / "validation_predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    details = {"config": config, "preprocessing_config": prep_config, "development_splits": list(SPLITS),
               "python": platform.python_version(), "packages": {p: version(p) for p in ["scikit-learn", "numpy", "scipy", "pandas", "joblib"]},
               "experiments": experiments}
    (artifact_dir / "run_metadata.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    make_figures(report_dir / "figures", y, val, result, main_names)
    write_report(report_dir, result, config, main_names)
    return report_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    print(run(args.config, args.reports, args.artifacts))


if __name__ == "__main__":
    main()
