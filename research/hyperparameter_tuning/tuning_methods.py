"""Train-only feature recipe reconstruction and resumable Optuna studies."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import optuna
import pandas as pd
from optuna.trial import TrialState

from research.advanced_models.advanced_models import dense_float32, make_classifier
from research.feature_selection.feature_selection import configs, prepare, ranking_evidence
from research.evaluation.model_evaluation import metrics


RECIPES = ("top_20", "l1_selected")
METRICS = ("average_precision", "roc_auc", "brier", "log_loss", "f1", "precision", "recall",
           "balanced_accuracy", "accuracy", "specificity", "mcc")


@dataclass
class Fold:
    year: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_validation: np.ndarray
    y_validation: np.ndarray
    groups: tuple
    zero_count: int


def train_only_groups(X, y, prep, setup):
    result = ranking_evidence(X, y, None, None, prep, setup)
    recipes = configs(result["feature_rankings"], setup["selection"])
    return {name: recipes[name] for name in RECIPES}


def design_fold(year, X_train, y_train, X_validation, y_validation, groups, prep):
    pre, X, mapping = prepare(X_train, "tree", groups, prep["rare_min_count"])
    raw_valid = pre.transform(X_validation)
    dense_train, dense_valid = dense_float32(X), dense_float32(raw_valid)
    zeros = int(dense_train.size - np.count_nonzero(dense_train))
    if not np.isfinite(dense_train).all() or not np.isfinite(dense_valid).all():
        raise ValueError("Non-finite tree design.")
    if (zeros != dense_train.size - X.count_nonzero() or
            not np.array_equal(X[:8].toarray().astype(np.float32), dense_train[:8])):
        raise ValueError("Sparse-to-dense conversion did not preserve zeros or numeric values.")
    return Fold(year, dense_train, y_train, dense_valid, y_validation, tuple(groups), zeros)


def suggest(trial, space):
    params = {}
    for key, (kind, lo, hi) in space.items():
        if kind == "int":
            params[key] = trial.suggest_int(key, lo, hi)
        else:
            params[key] = trial.suggest_float(key, lo, hi, log=kind == "log")
    return params


def reference_params(advanced, space):
    return {key: advanced["xgboost"].get(key, 0.) for key in space}


def fitted_classifier(X, y, advanced, params):
    setup = {**advanced, "xgboost": {**advanced["xgboost"], **params}}
    model = make_classifier("xgboost", "standard", y, setup)
    start = perf_counter()
    model.fit(X, y)
    return model, perf_counter()-start


def evaluate(model, X_train, y_train, X_validation, y_validation):
    start = perf_counter()
    predictions = model.predict_proba(X_validation)[:, 1].astype(float)
    pred_seconds = perf_counter()-start
    train = metrics(y_train, model.predict_proba(X_train)[:, 1].astype(float))
    valid = metrics(y_validation, predictions)
    valid.update(train_average_precision=train["average_precision"], train_roc_auc=train["roc_auc"],
                 ap_gap=train["average_precision"]-valid["average_precision"],
                 leaves=sum(tree.count("leaf=") for tree in model.get_booster().get_dump()),
                 prediction_seconds=pred_seconds)
    return valid, predictions


def objective(trial, folds, config, advanced):
    params = suggest(trial, config["search_space"])
    records = []
    for fold in folds:
        model, seconds = fitted_classifier(fold.X_train, fold.y_train, advanced, params)
        values, _ = evaluate(model, fold.X_train, fold.y_train, fold.X_validation, fold.y_validation)
        records.append({**values, "fold": fold.year, "fit_seconds": seconds,
                        "source_groups": len(fold.groups), "encoded_columns": fold.X_train.shape[1]})
        trial.set_user_attr("folds", records)
    ap = np.array([row["average_precision"] for row in records])
    trial.set_user_attr("ap_std", float(ap.std(ddof=0)))
    trial.set_user_attr("is_reference", params == reference_params(advanced, config["search_space"]))
    return float(ap.mean())


def run_study(path, name, folds, config, advanced, signature, *, budget=None):
    storage = f"sqlite:///{Path(path).resolve().as_posix()}"
    study = optuna.create_study(study_name=name, storage=storage, load_if_exists=True,
                                direction="maximize", pruner=optuna.pruners.NopPruner())
    known = study.user_attrs.get("signature")
    if known not in (None, signature):
        raise ValueError("Study signature changed. Use a different artifact directory.")
    study.set_user_attr("signature", signature)
    # The runner is single-writer. Finished records remain intact on restart.
    for trial in study.get_trials(states=(TrialState.RUNNING,)):
        study.tell(trial.number, state=TrialState.FAIL)
    complete = study.get_trials(states=(TrialState.COMPLETE,))
    pending = study.get_trials(states=(TrialState.WAITING,))
    if not complete and not pending:
        study.enqueue_trial(reference_params(advanced, config["search_space"]))
    required = config["trials_per_recipe"] if budget is None else budget
    while len(complete) < required:
        study.sampler = optuna.samplers.TPESampler(seed=config["seed"] + len(study.trials), n_startup_trials=10)
        study.optimize(lambda trial: objective(trial, folds, config, advanced), n_trials=1, n_jobs=1)
        complete = study.get_trials(states=(TrialState.COMPLETE,))
        if len(complete) % 5 == 0:
            print(f"{name}: {len(complete)}/{required} completed", flush=True)
    return study


def trial_table(study):
    averaged = (*METRICS, "train_average_precision", "ap_gap", "leaves", "fit_seconds", "prediction_seconds")
    rows = []
    for t in study.get_trials(states=(TrialState.COMPLETE,)):
        records = t.user_attrs["folds"]
        means = {k: float(np.mean([r[k] for r in records])) for k in averaged}
        rows.append({"recipe": study.study_name, "trial": t.number, **t.params, **means, "ap_std": t.user_attrs["ap_std"],
                     "ap_2016": records[0]["average_precision"], "ap_2017": records[1]["average_precision"],
                     "is_reference": t.user_attrs["is_reference"]})
    return pd.DataFrame(rows)


def choose_trial(rows, tolerance):
    near = rows.loc[rows.average_precision >= rows.average_precision.max()-tolerance]
    return near.sort_values(["ap_std", "brier", "leaves", "fit_seconds", "trial"]).iloc[0]
