"""Calibration mappings and reliability statistics."""
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS=1e-12


def logits(p):
    return logit(np.clip(p,EPS,1-EPS)).reshape(-1,1)


def fit_mapping(method,p,y):
    if method=="original":
        return None
    if method=="isotonic":
        return IsotonicRegression(out_of_bounds="clip").fit(p,y)
    model=LogisticRegression(C=np.inf,solver="lbfgs",tol=1e-10,max_iter=500).fit(logits(p),y)
    if model.coef_[0,0]<=0:
        raise ValueError("Platt scaling would not preserve score ranking.")
    return model


def apply_mapping(method,model,p):
    if method=="original":
        return np.asarray(p)
    return model.predict(p) if method=="isotonic" else model.predict_proba(logits(p))[:,1]


def calibration_coefficients(p,y):
    if np.ptp(p)==0:
        return np.nan,np.nan
    model=LogisticRegression(C=np.inf,solver="lbfgs",tol=1e-9,max_iter=500).fit(logits(p),y)
    return float(model.intercept_[0]),float(model.coef_[0,0])


def bins(p,y,n,kind,cik):
    if kind=="fixed":
        labels=pd.cut(p,np.linspace(0,1,n+1),include_lowest=True)
    elif np.ptp(p)==0:
        labels=np.repeat("constant",len(p))
    else:
        labels=pd.qcut(p,n,duplicates="drop")
    rows=[]
    for label,group in pd.DataFrame({"p":p,"y":y,"cik":np.asarray(cik),"bin":labels}).groupby("bin",observed=True):
        observed=group.y.mean()
        cluster=(group.y-observed).groupby(group.cik).sum()
        g=len(cluster)
        radius=norm.ppf(.975)*np.sqrt((cluster**2).sum()*g/(g-1))/len(group) if g>=30 and 0<observed<1 else np.nan
        rows.append((str(label),len(group),g,group.p.mean(),observed,max(0,observed-radius) if np.isfinite(radius) else np.nan,
                     min(1,observed+radius) if np.isfinite(radius) else np.nan))
    return pd.DataFrame(rows,columns=["bin","n","issuers","mean_probability","observed_rate","ci_lower","ci_upper"])


def select_method(rows, cfg):
    overall=rows.query("period=='all'").set_index("method")
    ref=overall.loc["original"]
    eligible=["original"]
    for method in ("platt","isotonic"):
        row=overall.loc[method]
        by_year=rows.query("period!='all'").pivot(index="period",columns="method",values="brier")
        if (row.brier<=ref.brier-cfg["min_brier_gain"] and row.log_loss<=ref.log_loss and
            row.average_precision>=ref.average_precision-cfg["max_ap_loss"] and
            (by_year[method]-by_year.original).max()<=cfg["max_year_brier_loss"]):
            eligible.append(method)
    # Favor the less flexible method within a predeclared small Brier margin.
    best=min(overall.at[k,"brier"] for k in eligible)
    return next(k for k in eligible if overall.at[k,"brier"]<=best+0.0002)
