"""Deterministic threshold rules and filing-level capacity diagnostics."""
import numpy as np
import pandas as pd
from research.class_imbalance.imbalance_methods import operating_curve


def enrich(frame):
    d=frame.copy()
    tp,tn,fp,fn=(d[k].astype(float) for k in ("tp","tn","fp","fn"))
    d["accuracy"]=(tp+tn)/(tp+tn+fp+fn)
    d["specificity"]=1-d.fpr
    d["balanced_accuracy"]=(d.recall+d.specificity)/2
    d["f1"]= (2*tp/(2*tp+fp+fn)).fillna(0)
    d["f2"]= (5*tp/(5*tp+fp+4*fn)).fillna(0)
    d["mcc"]= ((tp*tn-fp*fn)/np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))).fillna(0)
    d["predicted_positive_rate"]=(tp+fp)/(tp+tn+fp+fn)
    d["precision_defined"]=(tp+fp)>0
    return d


def at_threshold(curve,cut):
    index=np.searchsorted(-curve.threshold.to_numpy(),-cut,side="right")-1
    row=curve.iloc[max(0,index)].to_dict()
    return {**row,"threshold":cut}


def policies(curve,cfg):
    rows=[{"strategy":"default","feasible":True,**at_threshold(curve,.5)}]
    for metric in ("f1","f2","balanced_accuracy","mcc"):
        rows.append({"strategy":metric,"feasible":True,**curve.sort_values([metric,"threshold"],ascending=False).iloc[0].to_dict()})
    for key,other in (("recall","precision"),("precision","recall")):
        for target in cfg[f"{key}_targets"]:
            valid=curve.loc[curve[key].ge(target)&curve.precision_defined]
            row={"strategy":f"{key}_{target:g}","feasible":not valid.empty}
            if not valid.empty:
                row.update(valid.sort_values([other,key,"threshold"],ascending=False).iloc[0].to_dict())
            rows.append(row)
    return pd.DataFrame(rows)


def cost_rules(curve,ratios):
    rows=[]
    for ratio in ratios:
        d=curve.assign(cost=curve.fp+ratio*curve.fn)
        best=d.sort_values(["cost","threshold"],ascending=[True,False]).iloc[0].to_dict()
        for policy,row in (("empirical",best),("theoretical",at_threshold(curve,1/(1+ratio)))):
            cost=row["fp"]+ratio*row["fn"]
            rows.append({"ratio":ratio,"policy":policy,"total_cost":cost,
                         "cost_per_filing":cost/sum(row[k] for k in ("tp","tn","fp","fn")),**row})
    return pd.DataFrame(rows)


def lift(p,y,meta,budgets):
    # Accession is a deterministic tie breaker, independent of the outcome.
    order=np.lexsort((meta.accession_number.to_numpy(),-np.asarray(p)))
    rows=[]
    for b in budgets:
        k=max(1,int(np.ceil(b*len(y)-1e-9)))
        i=order[:k]
        count=int(y[i].sum())
        rows.append((b,k,meta.cik.iloc[i].nunique(),count,k-count,count/k,count/y.sum(),(count/k)/y.mean()))
    return pd.DataFrame(rows,columns=["budget","filings","unique_issuers","detected","false_alerts","precision_at_k","recall_at_k","lift"])
