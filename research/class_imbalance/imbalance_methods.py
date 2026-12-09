"""Training-only interventions and tie-aware decision summaries."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

from research.advanced_models.advanced_models import make_classifier
from research.evaluation.model_evaluation import metrics
from research.hyperparameter_tuning.tuning_methods import evaluate
from time import perf_counter


def class_ratio(y):
    n, p = np.bincount(y, minlength=2)
    return float(n/p)


def plan(config):
    return [("standard", "standard", 1.), *[(f"weight_{x:g}", "weight", x)
            for x in config["class_weights"] if x != 1],
            ("weight_train_ratio", "weight", "train_ratio"),
            *[(f"{method}_{x:g}", method, x)
              for method in ("over","under") for x in config["sampling_ratios"]]]


def sample_indices(y, method, setting, seed):
    if method not in ("over","under"):
        return np.arange(len(y))
    cls = RandomOverSampler if method=="over" else RandomUnderSampler
    sampler=cls(sampling_strategy=setting, random_state=seed)
    sampler.fit_resample(np.arange(len(y)).reshape(-1,1),y)
    return sampler.sample_indices_


def augmented(y,p):
    d=metrics(y,p)
    tp,fp,fn=d["tp"],d["fp"],d["fn"]
    d.update(f2=5*tp/(5*tp+fp+4*fn) if 5*tp+fp+4*fn else 0., fpr=1-d["specificity"])
    return d


def fit_intervention(fold, advanced, params, method, setting, seed):
    y=fold.y_train
    start=perf_counter()
    idx=sample_indices(y,method,setting,seed)
    resample_time=perf_counter()-start
    weight=class_ratio(y) if setting=="train_ratio" else float(setting) if method=="weight" else 1.
    neg,pos=np.bincount(y[idx],minlength=2)
    start=perf_counter()
    setup={**advanced,"xgboost":{**advanced["xgboost"],**params}}
    model=make_classifier("xgboost","standard",y,setup)
    # The XGBoost random seed remains fixed. Repetition seeds affect only sampling.
    model.set_params(scale_pos_weight=weight)
    model.fit(fold.X_train[idx],y[idx])
    fit_time=perf_counter()-start
    d,p=evaluate(model,fold.X_train,y,fold.X_validation,fold.y_validation)
    tp,fp,fn=d["tp"],d["fp"],d["fn"]
    d.update(f2=5*tp/(5*tp+fp+4*fn) if 5*tp+fp+4*fn else 0., fpr=1-d["specificity"])
    unique=np.unique(idx)
    sampling={"train_before":len(y),"train_after":len(idx),"neg_before":int((y==0).sum()),
              "pos_before":int((y==1).sum()),"neg_after":int(neg),"pos_after":int(pos),
              "duplicated_rows":len(idx)-len(unique),"removed_rows":len(y)-len(unique),
              "realized_ratio":float(pos/neg),"scale_pos_weight":weight,
              "resample_seconds":resample_time,"fit_seconds":fit_time}
    return model,d,p,idx,sampling


def choose(rows, tolerance):
    eligible=rows.loc[rows.average_precision>=rows.average_precision.max()-tolerance]
    return eligible.sort_values(["brier","ap_std","leaves","fit_seconds","experiment"]).iloc[0]


def operating_curve(y,p,weights=None):
    y,p=np.asarray(y),np.asarray(p)
    w=np.ones(len(y),dtype=int) if weights is None else np.asarray(weights)
    order=np.argsort(-p,kind="stable")
    y,p,w=y[order],p[order],w[order]
    endpoints=np.r_[np.flatnonzero(np.diff(p)),len(p)-1]
    tp=(y*w).cumsum()[endpoints]
    fp=((1-y)*w).cumsum()[endpoints]
    cuts=p[endpoints]
    pos,neg=(y*w).sum(),((1-y)*w).sum()
    precision=np.divide(tp,tp+fp,out=np.zeros(len(tp)),where=tp+fp>0)
    return pd.DataFrame({"threshold":np.r_[np.nextafter(p[0],np.inf), cuts],
                         "recall":np.r_[0,tp/pos],"precision":np.r_[0,precision],
                         "fpr":np.r_[0,fp/neg],"fp":np.r_[0,fp],"fn":np.r_[pos,pos-tp],
                         "tp":np.r_[0,tp],"tn":np.r_[neg,neg-fp]})


def match_point(curve,metric,target):
    if metric=="recall":
        # Use the highest cutoff attaining the recall floor, with unsplit score ties.
        row=curve.iloc[np.searchsorted(curve.recall.to_numpy(),target,side="left")]
    else:
        positive=curve.loc[curve.tp+curve.fp>0]
        row=positive.loc[(positive.precision-target).abs().nsmallest(1,keep="all").index].sort_values(
            ["recall","threshold"],ascending=False).iloc[0]
    return row.to_dict()


def matched_bootstrap(y, probabilities, cik, pairs, cfg):
    codes,groups=pd.factorize(cik)
    rng=np.random.default_rng(cfg["seed"])
    values={(a,b,k):[] for a,b in pairs for k in cfg["recall_targets"]}
    for _ in range(cfg["bootstrap_replicates"]):
        w=np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))[codes]
        curves={name:operating_curve(y,probabilities[name],w) for name in {n for pair in pairs for n in pair}}
        for a,b,k in values:
            pa=match_point(curves[a],"recall",k)["precision"]
            pb=match_point(curves[b],"recall",k)["precision"]
            values[a,b,k].append(pa-pb)
    return pd.DataFrame([(f"{a} minus {b}",f"precision_at_recall_{k:g}",len(groups),len(s),*np.quantile(s,[.025,.975]))
                         for (a,b,k),s in values.items()],
                        columns=["model_or_contrast","metric","issuers","replicates","ci_lower","ci_upper"])
