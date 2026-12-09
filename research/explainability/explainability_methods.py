"""Read-only integrity and SHAP attribution helpers."""
from pathlib import Path
import numpy as np
import pandas as pd

from research.advanced_models.advanced_models import sha256
from research.feature_selection.feature_selection_methods import group_mapping
from research.data_preparation.preprocessing import HISTORY,ID,TARGET

BLOCKS={
"Historical funding":HISTORY+("previous_day_ambiguous","invalid_history_value"),
"Current financing":tuple("offering_amount amount_sold amount_remaining funding_completion_rate minimum_investment average_investment amounts_inconsistent".split()),
"Investors":tuple("investor_count nonaccredited_investor_count nonaccredited_investor_share has_nonaccredited_investors investor_counts_inconsistent positive_sales_zero_investors".split()),
"Company and sector":tuple("industry entity_type company_age revenue_range incorporation_age_category".split()),
"Geography":("state_or_country","incorporation_jurisdiction"),
"Governance":tuple("executive_count director_count promoter_count related_person_count issuer_count".split()),
"Timing":("filing_month","days_from_first_sale_to_filing"),
"Data quality":("invalid_current_value",),
}


def verify_hashes(root, pins):
    for relative,digest in pins.items():
        path=root/Path(relative.replace("\\","/"))
        if not path.is_file() or sha256(path)!=digest:
            raise ValueError(f"Missing or mismatched frozen input: {relative}")


def encoded_mapping(pipe,groups):
    t=pipe.named_steps
    names=t["preprocessor"].get_feature_names_out()
    indices=t["columns"].indices
    mapping=group_mapping(names).set_index("index").loc[list(indices)].reset_index(drop=True)
    if set(groups)-set(mapping.group) or set(mapping.group)&{*ID,TARGET,"filing_year"}:
        raise ValueError("Invalid source mapping.")
    mapping["source_group"]=mapping.group.isin(groups)
    mapping["block"]=mapping.group.map(lambda g:next((key for key,vals in BLOCKS.items() if g in vals),"Offering structure and costs"))
    return mapping


def aggregate(values,labels):
    codes,names=pd.factorize(np.asarray(labels),sort=False)
    membership=np.eye(len(names),dtype=np.float32)[codes]
    result=values@membership
    np.testing.assert_allclose(result.sum(axis=1),values.sum(axis=1),atol=2e-5,rtol=1e-5)
    return result,list(names),membership


def importance(values,names):
    absolute=np.abs(values)
    d=pd.DataFrame({"feature":names,"mean_abs":absolute.mean(axis=0),"mean_signed":values.mean(axis=0),
                    "sd":values.std(axis=0),"median_abs":np.median(absolute,axis=0),
                    "positive_fraction":(values>0).mean(axis=0),"negative_fraction":(values<0).mean(axis=0)})
    d["rank"]=d.mean_abs.rank(method="min",ascending=False).astype(int)
    return d.sort_values(["rank","feature"])


def draw(n,k,seed):
    return np.sort(np.random.default_rng(seed).choice(n,min(n,k),replace=False))


def select_cases(y,p,cut,history,seed):
    rng=np.random.default_rng(seed)
    pred=p>=cut
    result=[]
    used=set()
    for name,mask in zip(["TP","TN","FP","FN"],[pred&(y==1),~pred&(y==0),pred&(y==0),~pred&(y==1)]):
        take=rng.choice(np.flatnonzero(mask),2,replace=False)
        result.extend((name,int(i)) for i in take)
        used.update(take)
    near=[i for i in np.argsort(abs(p-cut),kind="stable") if i not in used][:2]
    result.extend(("Near threshold",i) for i in near)
    used.update(near)
    for name,mask in [("No observed history",history==0),("High historical activity",history>=np.quantile(history,.95))]:
        candidates=np.array([i for i in np.flatnonzero(mask) if i not in used])
        i=int(rng.choice(candidates))
        used.add(i)
        result.append((name,i))
    return result


def clustered_intervals(values,names,cik,replicates,seed):
    codes,clusters=pd.factorize(cik)
    totals=np.zeros((len(clusters),values.shape[1]))
    np.add.at(totals,codes,abs(values))
    counts=np.bincount(codes)
    rng=np.random.default_rng(seed)
    results=[]
    for _ in range(replicates):
        w=np.bincount(rng.integers(len(counts),size=len(counts)),minlength=len(counts))
        results.append(w@totals/(w@counts))
    samples=np.asarray(results)
    lower,upper=np.quantile(samples,[.025,.975],axis=0)
    top=(samples>=np.sort(samples,axis=1)[:,-min(10,len(names)),None]).mean(axis=0)
    return pd.DataFrame({"feature":names,"ci_lower":lower,"ci_upper":upper,"top10_frequency":top})

