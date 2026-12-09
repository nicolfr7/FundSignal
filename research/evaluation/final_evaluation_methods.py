"""Read the locked holdout and compute evaluation statistics without threshold search."""
import zipfile
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance
from sklearn.metrics import average_precision_score,roc_auc_score

import research.data_preparation.build_ml_dataset as builder
from research.class_imbalance.imbalance_methods import augmented
from research.evaluation.model_evaluation import metrics
from research.data_preparation.preprocessing import CANDIDATES,CATEGORICAL,HISTORY,ID,TARGET

PRIMARY="l1_selected"
COMPACT="top_20"
FULL="xgboost_full_standard_no_year"
LOGISTIC="full_standard"
DUMMY="dummy_prior"
NAMES=(PRIMARY,COMPACT,FULL,LOGISTIC,DUMMY)
CONTRASTS=((PRIMARY,DUMMY),(PRIMARY,LOGISTIC),(PRIMARY,FULL),(PRIMARY,COMPACT),(COMPACT,LOGISTIC))
METRICS=("average_precision","roc_auc","brier","log_loss","f1","precision","recall")


def expect_alignment(left,right):
    pd.testing.assert_frame_equal(left[ID].reset_index(drop=True),right[ID].reset_index(drop=True))
    if left.accession_number.duplicated().any() or right.accession_number.duplicated().any():
        raise ValueError("Duplicate accession.")


def read_tail(path, preceding_rows, size, columns):
    return pd.read_csv(path,skiprows=range(1,preceding_rows+1),nrows=size,usecols=columns,
                       dtype={c:str for c in [*ID[:3],*CATEGORICAL] if c in columns},
                       parse_dates=["filing_date"] if "filing_date" in columns else None)


def audit_history(sec,test,raw_features):
    raw,start,end=builder.load(sec/"output")
    manifest=pd.read_csv(sec/"output"/"archive_manifest.csv")
    dates=test.filing_date
    deadlines=dates+pd.DateOffset(months=24)
    if deadlines.max()>end:
        raise ValueError("A test outcome lacks 24 calendar months of local SEC coverage.")
    for quarter in manifest.quarter:
        path=sec/"raw"/f"{quarter}.zip"
        if not zipfile.is_zipfile(path):
            raise ValueError(f"Local archive missing or unreadable: {quarter}")
    # Rebuild features only. A second truncated replay rules out post-anchor influence.
    replay,_,_=builder.build(raw,start,end,label_windows=[])
    if replay[TARGET].notna().any():
        raise ValueError("Feature-only builder emitted outcomes.")
    published=replay.set_index("accession_number").loc[test.accession_number]
    rows=[]
    for field in HISTORY:
        np.testing.assert_allclose(published[field],raw_features[field],rtol=1e-8,atol=1e-7,equal_nan=True)
        rows.append((field,len(test),0))
    # For each of three cutoffs, repeat the replay after removing all later filings.
    # The original observation coverage is passed only to preserve anchor eligibility.
    for quarter,group in test.groupby(dates.dt.to_period("Q")):
        cutoff=group.filing_date.max()
        replay,_,_=builder.build(raw.loc[raw.FILING_DATE.le(cutoff)],start,end,label_windows=[])
        actual=replay.set_index("accession_number").loc[group.accession_number,list(HISTORY)]
        expect=published.loc[group.accession_number,list(HISTORY)]
        np.testing.assert_allclose(actual,expect,rtol=1e-8,atol=1e-7,equal_nan=True)
        rows.append((f"history_prefix_{quarter}",len(group),0))
    rows.append(("calendar_followup",len(test),0))
    details={"coverage_start":str(start.date()),"coverage_end":str(end.date()),
             "latest_deadline":str(deadlines.max().date()),"verified_quarters":len(manifest)}
    return pd.DataFrame(rows,columns=["check","filings","mismatches"]),details


def score(y,p,cut):
    result=augmented(y,p)
    if cut!=.5:
        result=metrics(y,p,cut)
        tp,fp,fn=result["tp"],result["fp"],result["fn"]
        result["f2"]=5*tp/(5*tp+fp+4*fn) if 5*tp+fp+4*fn else 0.
        result["fpr"]=1-result["specificity"]
    result["fnr"]=1-result["recall"]
    return result


def clustered_ci(y,p,cik,thresholds,cfg):
    codes,clusters=pd.factorize(cik)
    count=len(clusters)
    rng=np.random.default_rng(cfg["seed"])
    rules={name:dict(cuts) for name,cuts in thresholds.items()}
    draws={}
    for _ in range(cfg["bootstrap_replicates"]):
        w=np.bincount(rng.integers(count,size=count),minlength=count)[codes]
        by={}
        for name,cuts in rules.items():
            for case,cut in cuts.items():
                by[name,case]=metrics(y,p[name],cut,w,ranking=case=="default")
                if case!="default":
                    by[name,case].update({k:by[name,"default"][k] for k in ("average_precision","roc_auc")})
        for key,row in by.items():
            draws.setdefault(key,[]).append([row[m] for m in METRICS])
    arrays={k:np.asarray(v) for k,v in draws.items()}
    rows,comparisons=[],[]
    def bounds(values):
        return np.nanquantile(values,[.025,.975],axis=0).T
    for (name,rule),values in arrays.items():
        rows.extend((name,rule,m,lo,hi,count,len(values)) for m,(lo,hi) in zip(METRICS,bounds(values)))
    for a,b in CONTRASTS:
        for comparison in ("common_0.5","frozen_decisions"):
            r1="f1" if comparison=="frozen_decisions" and "f1" in rules[a] else "default"
            r2="f1" if comparison=="frozen_decisions" and "f1" in rules[b] else "default"
            d=arrays[a,r1]-arrays[b,r2]
            left,right=score(y,p[a],rules[a][r1]),score(y,p[b],rules[b][r2])
            comparisons.extend((a,b,comparison,rules[a][r1],rules[b][r2],m,left[m]-right[m],lo,hi)
                               for m,(lo,hi) in zip(METRICS,bounds(d)))
    return (pd.DataFrame(rows,columns=["model","rule","metric","ci_lower","ci_upper","issuers","replicates"]),
            pd.DataFrame(comparisons,columns=["model","reference","comparison","threshold","reference_threshold","metric",
                                             "difference","ci_lower","ci_upper"]))


def group_masks(meta,raw,seen,y,cfg):
    masks={}
    for q in sorted(meta.filing_date.dt.to_period("Q").unique()):
        masks["quarter",str(q)]=meta.filing_date.dt.to_period("Q").eq(q).to_numpy()
    masks.update({("issuer","Seen in train"):seen,("issuer","Absent from train"):~seen,
                  ("history","Observed"):raw.previous_round_count.gt(0).to_numpy(),
                  ("history","None observed"):raw.previous_round_count.eq(0).to_numpy()})
    for field in ("industry","entity_type"):
        for level,n in raw[field].value_counts().items():
            if n>=cfg["min_group"]:
                masks[field,str(level)]=raw[field].eq(level).fillna(False).to_numpy()
    return masks


def drift(train,others,cfg):
    rows=[]
    for col in CANDIDATES:
        base=train[col]
        category=col in CATEGORICAL
        if category:
            known=set(base.dropna())
            transform=lambda x:x.astype("string").fillna("[missing]").map(
                lambda v:v if v in known or v=="[missing]" else "[unseen]")
        else:
            edges=np.unique(base.dropna().quantile(np.linspace(0,1,cfg["drift_bins"]+1)[1:-1]))
            transform=lambda x:pd.cut(x,[-np.inf,*edges,np.inf]).astype("string").fillna("[missing]")
        ref=transform(base).value_counts(normalize=True)
        for period,other in others.items():
            values=other[col]
            distance=pd.concat([ref,transform(values).value_counts(normalize=True)],axis=1).fillna(0)
            a,b=(np.maximum(distance.iloc[:,i],1e-6) for i in (0,1))
            a,b=a/a.sum(),b/b.sum()
            wasser=np.nan if category or not len(values.dropna()) or not len(base.dropna()) else wasserstein_distance(base.dropna(),values.dropna())
            rows.append((col,period,float(((b-a)*np.log(b/a)).sum()),float(jensenshannon(a,b,base=2)**2),
                         wasser,base.isna().mean(),values.isna().mean(),
                         ((values.notna())&~values.isin(known)).mean() if category else np.nan))
    return pd.DataFrame(rows,columns=["feature","period","psi","js_divergence","wasserstein","train_missing","period_missing","unseen_rate"])
