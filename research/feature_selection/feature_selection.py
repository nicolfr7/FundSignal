"""Run chronological feature selection without opening the 2024 target reserve."""
from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from research.advanced_models.advanced_models import CONFIG as ADVANCED_CONFIG, ARTIFACTS as ADVANCED_ARTIFACTS
from research.advanced_models.advanced_models import PREP, SOURCE, atomic_joblib, dense_float32, make_classifier, sha256
from research.baseline.baseline_models import fit_logistic, raw_development, split_contract
from research.baseline.baseline_models import CONFIG as BASELINE_CONFIG
from research.feature_selection.feature_selection_methods import (
    ALIASES, GROUPS, EncodedColumns, SourceMask, choose_groups, closure, filters, fold_windows, group_mapping,
    l1_fit, native_importance, permutation, retained_columns, shap_importance,
)
from research.evaluation.model_evaluation import grouped_bootstrap, metrics
from research.data_preparation.prepare_training_data import ROOT, load_config
from research.data_preparation.preprocessing import CANDIDATES, HISTORY, REDUCED_REMOVALS, ID, TARGET, make_preprocessor

CONFIG = ROOT / "configs" / "feature_selection_config.json"
REPORTS = ROOT / "reports" / "feature_selection"
ARTIFACTS = ROOT / "artifacts" / "feature_selection"
REFERENCE = "xgboost_full_standard_no_year"
BASE = ("full", "reduced", "no_history")


def cached(folder, key, signature, calculate, with_status=False):
    path = folder / (key + ".joblib")
    if path.exists():
        old = joblib.load(path)
        if old["signature"] != signature:
            raise ValueError(f"Checkpoint {key} has a different signature. Use a fresh --artifacts directory.")
        value, reused = old["payload"], True
    else:
        value, reused = calculate(), False
        atomic_joblib({"signature": signature, "payload": value}, path)
    print(f"{'Resumed' if reused else 'Saved'} {key}", flush=True)
    return (value, reused) if with_status else value


def prepare(X, mode, groups, min_count, include_year=False):
    if set(X) & {*ID, TARGET}:
        raise ValueError("An identifier or the target entered preprocessing.")
    mask = SourceMask(tuple(groups), include_year)
    pre = make_preprocessor("full", mode, min_count=min_count, include_filing_year=include_year)
    working = pre.fit_transform(mask.transform(X))
    mapping = group_mapping(pre.get_feature_names_out())
    indices = tuple(range(working.shape[1])) if include_year else retained_columns(mapping, groups)
    if not indices:
        raise ValueError("No admissible encoded columns.")
    transformer = Pipeline([("source_mask", mask), ("preprocessor", pre), ("columns", EncodedColumns(indices).fit(working))])
    kept = mapping.set_index("index").loc[list(indices)].reset_index(drop=True)
    kept.index.name = "index"
    return transformer, working[:, list(indices)], kept.reset_index()


def configs(ranking, config):
    order = ranking.group.tolist()
    support = ranking.loc[ranking.l1_selected, "group"]
    return {
        "full": GROUPS,
        "reduced": tuple(g for g in GROUPS if g not in REDUCED_REMOVALS),
        "no_history": tuple(g for g in GROUPS if g not in HISTORY),
        **{f"top_{k}": choose_groups(order, k) for k in config["top_k"] if k < len(GROUPS)},
        "l1_selected": tuple(g for g in GROUPS if g in closure(support)),
        "consensus": choose_groups(ranking.sort_values(["consensus_rank", "group"]).group, config["consensus_groups"]),
    }


def model_fit(X, y, validation, y_val, groups, mode, prep, setup):
    transformer, train, mapping = prepare(X, mode, groups, prep["rare_min_count"])
    test = transformer.transform(validation)
    steps = list(transformer.steps)
    if mode == "tree":
        train, test = dense_float32(train), dense_float32(test)
        model = make_classifier("xgboost", "standard", y, setup["advanced"])
        steps.append(("dense", FunctionTransformer(dense_float32)))
        start = perf_counter()
        model.fit(train, y)
        duration = perf_counter() - start
        leaves = sum(tree.count("leaf=") for tree in model.get_booster().get_dump())
    else:
        start = perf_counter()
        model, _, _ = fit_logistic(train, y, "standard", setup["baseline"])
        duration = perf_counter() - start
        leaves = np.nan
    steps.append(("classifier", model))
    before = perf_counter()
    p_val = model.predict_proba(test)[:, 1].astype(float)
    prediction = perf_counter() - before
    p_train = model.predict_proba(train)[:, 1].astype(float)
    train_metrics = metrics(y, p_train)
    validation_metrics = metrics(y_val, p_val)
    result = {"groups": tuple(groups), "group_count": len(groups), "encoded_count": len(mapping),
              "fit_seconds": duration, "prediction_seconds": prediction, "leaves": leaves,
              "ap_gap": train_metrics["average_precision"] - validation_metrics["average_precision"],
              **validation_metrics,
              **{f"train_{k}": v for k,v in train_metrics.items()}}
    return {"pipeline": Pipeline(steps), "mapping": mapping, "metrics": result, "predictions": p_val}


def ranking_evidence(X, y, valid, y_val, prep, setup):
    config = setup["selection"]
    seed = config["seed"]
    summary, corr = filters(X, y, seed)
    linear, linear_train, linear_map = prepare(X, "linear", GROUPS, prep["rare_min_count"])
    linear_val = linear.transform(valid) if valid is not None else None
    paths, l1_scores = [], []
    c_grid = config["l1_c"] if valid is not None else [config["l1_selection_c"]]
    for c in c_grid:
        model = l1_fit(linear_train, y, c, seed)
        values = model.coef_[0]
        paths.append(linear_map.assign(C=c, coefficient=values, selected=np.abs(values) > 1e-8))
        result = {"C": c, "nonzero_coefficients": int((abs(values) > 1e-8).sum()),
                  "selected_groups": len(set(linear_map.loc[abs(values) > 1e-8, "group"]) & set(GROUPS)),
                  "iterations": int(model.n_iter_[0])}
        if valid is not None:
            result.update(metrics(y_val, model.predict_proba(linear_val)[:, 1]))
        l1_scores.append(result)
    paths = pd.concat(paths, ignore_index=True)
    l1_scores = pd.DataFrame(l1_scores)
    native, shap_rows, shap_errors = [], [], []
    trained_model = None
    for include_year in [False, True] if valid is not None else [False]:
        trans, matrix, mapping = prepare(X, "tree", GROUPS, prep["rare_min_count"], include_year)
        matrix = dense_float32(matrix)
        model = make_classifier("xgboost", "standard", y, setup["advanced"]).fit(matrix, y)
        native.append(native_importance(model, mapping).assign(filing_year=include_year))
        shap_frame, error = shap_importance(model, matrix, mapping, config["shap_rows"], seed)
        shap_errors.append({"filing_year": include_year, "sample": "train", "error": error})
        if not shap_frame.empty:
            shap_rows.append(shap_frame.assign(filing_year=include_year, sample="train"))
        if valid is not None:
            shap_v, error = shap_importance(model, dense_float32(trans.transform(valid)), mapping, config["shap_rows"], seed)
            shap_errors.append({"filing_year": include_year, "sample": "validation", "error": error})
            if not shap_v.empty:
                shap_rows.append(shap_v.assign(filing_year=include_year, sample="validation"))
        if not include_year:
            trained_model = Pipeline([*trans.steps, ("dense", FunctionTransformer(dense_float32)), ("classifier", model)])
    native = pd.concat(native, ignore_index=True)
    shap_results = (pd.concat(shap_rows, ignore_index=True) if shap_rows else
                    pd.DataFrame(columns=["group", "mean_abs_shap", "filing_year", "sample"]))
    ranked = summary[["group", "mutual_information"]].merge(
        native.loc[~native.filing_year, ["group", "total_gain"]], on="group", how="left")
    grouped = paths.loc[paths.C.eq(config["l1_selection_c"])].groupby("group").coefficient.apply(lambda a: abs(a).max())
    ranked["l1_strength"] = ranked.group.map(grouped).fillna(0)
    ranked["l1_selected"] = ranked.l1_strength.gt(1e-8)
    methods = ["mutual_information", "total_gain", "l1_strength"]
    shap_train = shap_results.loc[shap_results.filing_year.eq(False) & shap_results["sample"].eq("train")]
    if not shap_train.empty:
        ranked["mean_abs_shap"] = ranked.group.map(shap_train.set_index("group").mean_abs_shap)
        methods.append("mean_abs_shap")
    for method in methods:
        ranked[f"rank_{method}"] = ranked[method].fillna(0).rank(ascending=False, method="average")
    ranked["consensus_rank"] = ranked[[f"rank_{key}" for key in methods]].mean(axis=1)
    # The Top-K series uses XGBoost total gain. Consensus is a distinct multi-method recipe.
    ranked = ranked.sort_values(["total_gain", "consensus_rank", "group"], ascending=[False, True, True]).reset_index(drop=True)
    ranked["rank_top_k"] = np.arange(1, len(ranked)+1)
    return {"feature_rankings": ranked, "filters": summary, "correlations": corr, "l1_coefficients": paths,
            "l1_path_metrics": l1_scores, "native_importance": native, "shap_importance": shap_results,
            "shap_status": pd.DataFrame(shap_errors), "model": trained_model}


def pareto_table(internal, config):
    result = internal.groupby("configuration", as_index=False).agg(
        average_precision=("average_precision", "mean"), roc_auc=("roc_auc", "mean"),
        brier=("brier", "mean"), groups=("group_count", "mean"), encoded=("encoded_count", "mean"),
        fit_seconds=("fit_seconds", "mean"), leaves=("leaves", "mean"), gap=("ap_gap", "mean"),
        fold_ap_range=("average_precision", lambda s: s.max()-s.min()))
    objectives = result[["average_precision", "groups", "brier", "leaves", "fit_seconds", "fold_ap_range"]].to_numpy()
    objectives[:, 0] *= -1
    result["pareto"] = [not np.any(np.all(objectives <= row, axis=1) & np.any(objectives < row, axis=1)) for row in objectives]
    result = result.sort_values(["average_precision", "brier", "groups", "configuration"], ascending=[False, True, True, True])
    champion = result.iloc[0]
    choices = []
    for tolerance in config["ap_tolerances"]:
        eligible = result.loc[champion.average_precision - result.average_precision <= tolerance]
        stable = eligible.loc[eligible.fold_ap_range <= champion.fold_ap_range+config["max_fold_ap_range_increase"]]
        choice = stable.loc[stable.pareto].sort_values(["groups", "encoded", "brier", "configuration"]).iloc[0]
        choices.append((tolerance, champion.configuration, choice.configuration,
                        champion.average_precision - choice.average_precision))
    return result, pd.DataFrame(choices, columns=["tolerance", "ap_leader", "parsimonious_choice", "ap_difference"])


def stability(evidence, fold_groups):
    from scipy.stats import spearmanr
    years = sorted(evidence)
    a, b = (evidence[year]["feature_rankings"].set_index("group").sort_index() for year in years)
    ranks = [c for c in a if c.startswith("rank_") or c == "consensus_rank"]
    result = pd.DataFrame({"group": a.index, "mean_consensus_rank": (a.consensus_rank+b.consensus_rank).values/2,
                           "consensus_rank_sd": pd.concat([a.consensus_rank,b.consensus_rank], axis=1).std(axis=1).values,
                           "l1_selection_frequency": (a.l1_selected.astype(int)+b.l1_selected.astype(int)).values/2,
                           "top_20_frequency": (a.rank_top_k.le(20).astype(int)+b.rank_top_k.le(20).astype(int)).values/2})
    similarities = [("rank_spearman", method, spearmanr(a[method], b[method]).statistic) for method in ranks if method in b]
    for year, r in zip(years, (a,b)):
        available_ranks = [name for name in ranks if name in r]
        for i, method in enumerate(available_ranks):
            for other in available_ranks[i+1:]:
                similarities.append(("within_fold_rank_spearman", f"{year}:{method}/{other}", spearmanr(r[method], r[other]).statistic))
    for name, groups in fold_groups[years[0]].items():
        left, right = set(groups), set(fold_groups[years[1]][name])
        similarities.append(("group_jaccard", name, len(left & right)/len(left | right) if left | right else 1.))
    left, right = (evidence[year]["l1_coefficients"] for year in years)
    for c in sorted(left.C.unique()):
        left_c, right_c = (frame.loc[frame.C.eq(c)].set_index("encoded_column") for frame in (left, right))
        left_active, right_active = (set(frame.index[frame.selected]) for frame in (left_c,right_c))
        common = sorted(left_active & right_active)
        similarities.extend([
            ("l1_encoded_jaccard", f"C={c:g}", len(common)/len(left_active | right_active) if left_active | right_active else 1.),
            ("l1_surviving_sign_agreement", f"C={c:g}", np.mean(np.sign(left_c.loc[common,"coefficient"]) ==
                                                               np.sign(right_c.loc[common,"coefficient"])) if common else np.nan)])
    return result.sort_values("mean_consensus_rank"), pd.DataFrame(similarities, columns=["measure", "comparison", "value"])


def metadata_for_fold(year, arrays, dates, y):
    return [{"fold": year, "partition": name, "rows": len(idx),
             "first_date": dates.iloc[idx].min(), "last_date": dates.iloc[idx].max(),
             "last_label_end": (dates.iloc[idx]+pd.DateOffset(months=24)).max(), "positive_rate": y[idx].mean()}
            for name, idx in zip(("train", "purge", "validation"), arrays)]


def run(config_path=CONFIG, report_dir=REPORTS, artifact_dir=ARTIFACTS):
    config = load_config(config_path)
    setup = {"selection": config, "advanced": load_config(ADVANCED_CONFIG), "baseline": load_config(BASELINE_CONFIG)}
    prep, metadata, y, _ = split_contract(PREP)
    source_digest = sha256(SOURCE)
    fingerprints = {f"{name}_{kind}": sha256(PREP / f"{name}_{kind}.csv")
                    for name in ("train", "validation") for kind in ("labels", "metadata")}
    versions = {name: version(name) for name in ("scikit-learn", "xgboost", "pandas", "numpy", "scipy")}
    try:
        versions["shap"] = version("shap")
    except PackageNotFoundError:
        versions["shap"] = "unavailable"
    signature = hashlib.sha256(json.dumps([1, setup, prep, source_digest, fingerprints, versions], sort_keys=True).encode()).hexdigest()
    raw = raw_development(metadata, prep, SOURCE)
    # No 2020–21 probabilities or labels are used in any fold ranking or shortlist decision.
    table_dir = Path(report_dir)/"tables"
    checkpoint_dir = Path(artifact_dir)/"checkpoints"
    for path in [table_dir, checkpoint_dir]:
        path.mkdir(parents=True, exist_ok=True)
    table_lists, evidence, all_configs, cv, fold_rows = {}, {}, {}, [], []
    dates = metadata["train"].filing_date
    train, train_y = raw["train"], y["train"]
    for year, ti, pi, vi in fold_windows(dates, config["fold_years"]):
        fold_rows.extend(metadata_for_fold(year, (ti,pi,vi), dates, train_y))
        X_t, X_v = train.iloc[ti], train.iloc[vi]
        y_t, y_v = train_y[ti], train_y[vi]
        ev = cached(checkpoint_dir, f"evidence_{year}", signature,
                    lambda: ranking_evidence(X_t, y_t, X_v, y_v, prep, setup))
        evidence[year] = ev
        p = cached(checkpoint_dir, f"permutations_{year}", signature, lambda: permutation(ev["model"], X_v, y_v, config))
        table_lists.setdefault("permutation_importance", []).append(p.assign(fold=year))
        for name, frame in ev.items():
            if isinstance(frame, pd.DataFrame):
                table_lists.setdefault(name, []).append(frame.assign(fold=str(year)))
        groups = configs(ev["feature_rankings"], config)
        all_configs[year] = groups
        for name, fields in groups.items():
            if not fields:
                raise ValueError(f"No groups selected by {name}.")
            digest = hashlib.sha256("|".join(fields).encode()).hexdigest()[:12]
            fit = cached(checkpoint_dir, f"fold_{year}_{digest}", signature,
                         lambda: model_fit(X_t, y_t, X_v, y_v, fields, "tree", prep, setup))
            cv.append({"fold": year, "configuration": name, **fit["metrics"], "groups": "|".join(fields)})
    internal = pd.DataFrame(cv)
    pareto, choices = pareto_table(internal, config)
    main_choice = choices.loc[choices.tolerance.eq(config["primary_tolerance"])].iloc[0]
    shortlisted = list(dict.fromkeys([main_choice.ap_leader, main_choice.parsimonious_choice]))
    # Write the selection decision before evaluating against the main validation outcomes.
    final_evidence = cached(checkpoint_dir, "evidence_full_train", signature,
                            lambda: ranking_evidence(train, train_y, None, None, prep, setup))
    ranked = final_evidence["feature_rankings"]
    final_configs = configs(ranked, config)
    selected = {name: final_configs[name] for name in shortlisted}
    manifest = {"signature": signature, "shortlist": shortlisted, "configurations": selected,
                "rule": "Mean internal AP and Pareto simplicity among stable fits within the primary tolerance",
                "seed": config["seed"], "configs": setup, "versions": versions,
                "source_sha256": source_digest, "development_fingerprints": fingerprints}
    (Path(artifact_dir)/"selection_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    stable, similarities = stability(evidence, all_configs)
    # Compare held-out permuted blocks across years without using those labels to rank the evaluated folds.
    tables = {name: pd.concat(frames, ignore_index=True) for name, frames in table_lists.items()}
    tables["feature_rankings"] = pd.concat([tables["feature_rankings"],ranked.assign(fold="full_train")], ignore_index=True)
    p_summary = (tables["permutation_importance"].groupby(["fold","block","sources"], as_index=False)
                 .agg(ap_loss=("ap_loss","mean"), ap_sd=("ap_loss","std"), auc_loss=("auc_loss","mean"),
                      brier_increase=("brier_increase","mean")))
    perm_wide = p_summary.pivot(index="block", columns="fold", values="ap_loss")
    perm_rho = perm_wide.corr(method="spearman").iloc[0,1]
    similarities.loc[len(similarities)] = ["rank_spearman", "held_out_permutation_blocks", perm_rho]
    shap_val = tables["shap_importance"]
    if not shap_val.empty:
        sv = shap_val.loc[shap_val["sample"].eq("validation") & ~shap_val.filing_year]
        if sv.fold.nunique() >= 2:
            rho = sv.pivot(index="group", columns="fold", values="mean_abs_shap").corr(method="spearman").iloc[0,1]
            similarities.loc[len(similarities)] = ["rank_spearman", "held_out_grouped_shap", rho]
    tables.update(internal_cv_results=internal, pareto_frontier=pareto, tolerance_analysis=choices,
                  fold_windows=pd.DataFrame(fold_rows), selection_stability=stable, stability_similarities=similarities,
                  permutation_summary=p_summary)
    for name, frame in tables.items():
        frame.to_csv(table_dir / f"{name}.csv", index=False)
    print(f"Internal selection frozen: {shortlisted}", flush=True)
    final = {}
    pairs = [(name, "tree") for name in dict.fromkeys(["full", *shortlisted])]
    pairs += [(name, "linear") for name in dict.fromkeys(["full", *shortlisted])]
    for name, mode in pairs:
        label = f"{'xgboost' if mode == 'tree' else 'logistic'}_{name}"
        final[label] = cached(Path(artifact_dir), label, signature,
                              lambda: model_fit(train, train_y, raw["validation"], y["validation"],
                                                final_configs[name], mode, prep, setup))
    reference = pd.read_csv(ADVANCED_ARTIFACTS / "validation_predictions.csv.gz",
                            usecols=[*ID, TARGET, REFERENCE], dtype={c: str for c in ID[:3]}, parse_dates=["filing_date"])
    pd.testing.assert_frame_equal(reference[ID], metadata["validation"])
    np.testing.assert_array_equal(reference[TARGET], y["validation"])
    p = {REFERENCE: reference[REFERENCE].to_numpy(), **{n: f["predictions"] for n,f in final.items()}}
    np.testing.assert_allclose(p[REFERENCE], p["xgboost_full"], atol=2e-7, rtol=1e-7)
    comparison = []
    ref_stats = metrics(y["validation"], p[REFERENCE])
    for label, fit in final.items():
        data = fit["metrics"]
        comparison.append({"model": label, **data, "groups": "|".join(data["groups"]),
                           **{f"delta_{key}": data[key]-ref_stats[key] for key in ("average_precision","roc_auc","brier")}})
    tables["model_comparison"] = pd.DataFrame(comparison)
    final_map = pd.concat([fit["mapping"].assign(model=name) for name, fit in final.items()], ignore_index=True)
    full_map = final_map.loc[final_map.model.eq("xgboost_full")]
    users = pd.DataFrame({"original_candidate": CANDIDATES})
    users["group"] = users.original_candidate.map(lambda c: ALIASES.get(c,c))
    users["status"] = np.where(users.original_candidate.eq("filing_year"), "excluded calendar feature",
                               np.where(users.original_candidate.isin(ALIASES), "representation of existing group","original group"))
    tables["feature_group_mapping"] = users.merge(full_map.drop(columns="model"), on="group", how="outer")
    tables["selected_encoded_mapping"] = final_map
    tables["selected_features"] = pd.DataFrame([(name, group, group in chosen) for name,chosen in selected.items()
                                                for group in GROUPS], columns=["configuration","group","selected"])
    comparisons = [name for name in final if name != "xgboost_full"]
    tables["confidence_intervals"] = cached(checkpoint_dir, "main_validation_bootstrap", signature, lambda:
        grouped_bootstrap(y["validation"], {n:p[n] for n in [REFERENCE,*comparisons]},
                          metadata["validation"].cik, config["bootstrap_replicates"], config["seed"],
                          .5, [(n,REFERENCE) for n in comparisons]))
    metadata["validation"].assign(target_24m=y["validation"], **p).to_csv(
        Path(artifact_dir)/"validation_predictions.csv.gz", index=False, compression={"method":"gzip","mtime":0})
    if source_digest != sha256(SOURCE):
        raise RuntimeError("Source dataset changed during selection.")
    for name, frame in tables.items():
        frame.to_csv(table_dir / f"{name}.csv", index=False)
    from research.feature_selection.feature_selection_report import write_report
    from research.feature_selection.feature_selection_figures import plot_all
    plot_all(Path(report_dir)/"figures", tables, shortlisted)
    write_report(Path(report_dir), tables, manifest, config)
    return Path(report_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    print(run(args.config, args.reports, args.artifacts))


if __name__ == "__main__":
    main()

