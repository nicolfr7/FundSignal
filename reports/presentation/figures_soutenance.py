"""Recomposer en français les graphiques à partir des résultats déjà archivés."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FuncFormatter
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
OUT = ROOT / "artifacts/presentation_build"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, LIGHT, GREY = "#16618C", "#54A4CB", "#566A7B"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.labelcolor":"#17374E","axes.titleweight":"bold"})
def save(fig, name):
    fig.tight_layout(pad=1)
    fig.savefig(OUT / (name+".png"),dpi=180,facecolor="white")
    plt.close(fig)

r = pd.read_csv(REPORTS / "eda/tables/financial_target_rates.csv").query("feature == 'previous_round_count'")
fig, ax = plt.subplots(figsize=(7.1,3.8))
ax.bar(r.group,r.rate,color=BLUE)
ax.errorbar(r.group,r.rate,yerr=[r.rate-r.lower_95,r.upper_95-r.rate],fmt="none",ecolor=GREY,capsize=3)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.set(ylim=(0,1),xlabel="Nombre de financements déjà observés",ylabel="Taux de dépôts positifs")
ax.set_axisbelow(True)
ax.grid(axis="y",alpha=.22)
save(fig,"eda")

r = pd.read_csv(REPORTS/"final_evaluation/tables/shap_stability.csv")
r = r[(r.model=="l1_selected") & (r.granularity=="financial_block")]
names=["Entreprise et secteur","Historique financier","Autres blocs"]
rows = [
    r[r.feature==name].share_test.iloc[0] for name in ("Company and sector","Historical funding")
]
rows += [1-sum(rows)]
fig, ax = plt.subplots(figsize=(7.1,3.6))
bars=ax.barh(names,rows,color=[BLUE,BLUE,LIGHT])
ax.invert_yaxis()
ax.set(xlim=(0,.48),xlabel="Part des contributions absolues groupées")
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.bar_label(bars,labels=[f"{v:.1%}".replace(".",",") for v in rows],padding=6)
save(fig,"shap_blocs")

d=pd.read_csv(REPORTS/"explainability/tables/feature_dependence_summary.csv")
d=d[d.recipe=="l1_selected"]
fig, axes=plt.subplots(1,2,figsize=(11.4,4.0))
for ax,key,title,labels in [
    (axes[0],"previous_round_count","Nombre de financements précédents",["0","1–2","3","4–5","6+"]),
    (axes[1],"days_since_last_round","Jours depuis le dernier financement",["1–113","114–237","238–349","350–461","462–617","618–834","835–1 250","1 260+"])
]:
    rows=d[(d.feature==key) & d.raw_min.notna()].sort_values("raw_min")
    ax.plot(range(len(rows)),rows.mean_signed,"o-",color=BLUE)
    ax.axhline(0,color=GREY,linewidth=.8)
    ax.set_xticks(range(len(labels)),labels,rotation=35 if len(labels)>5 else 0)
    ax.set_title(title)
    ax.set_ylabel("Contribution SHAP moyenne (log-odds)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:.1f}".replace(".",",")))
save(fig,"shap_dependance")

r=pd.read_csv(REPORTS/"final_evaluation/tables/reliability_bins.csv")
r=r[(r.period=="test") & (r.scheme=="fixed") & (r.requested_bins==10)]
fig,ax=plt.subplots(figsize=(8,4.1))
for k, lab, c in [("l1_selected","XGBoost L1",BLUE),("full_standard","Régression logistique",GREY)]:
    rows=r[r.model==k].sort_values("mean_probability")
    ax.plot(rows.mean_probability,rows.observed_rate,"o-",label=lab,color=c)
ax.plot([0,1],[0,1],"--",color=LIGHT,label="Calibration parfaite")
ax.set(xlabel="Probabilité prédite moyenne",ylabel="Fréquence observée",xlim=(0,1),ylim=(0,1))
ax.legend(loc="upper left",frameon=False)
save(fig,"calibration")

private=ROOT/"artifacts/final_evaluation"
file=private/"scores.csv.gz"
if file.exists():
    lock=json.loads((private/"evaluation_lock.json").read_text())
    assert hashlib.sha256(file.read_bytes()).hexdigest()==lock["scores_sha256"]
    scores=pd.read_csv(file).query("period == 'test'")
    # Les scores sont verrouillés. Lire la cible seule sur la tranche test, puis vérifier les accessions.
    y=pd.read_csv(ROOT/"sec_form_d/ml/funding_ml_dataset.csv.gz",usecols=["accession_number","target_24m"],
                  skiprows=range(1,114297),nrows=7006)
    assert scores.accession_number.tolist()==y.accession_number.tolist()
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.25))
    for k,lab,c in [("l1_selected","XGBoost L1",BLUE),("top_20","XGBoost Top-20",LIGHT),
                    ("xgboost_full_standard_no_year","XGBoost Full","#699398"),
                    ("full_standard","Régression logistique",GREY)]:
        fpr,tpr,_=roc_curve(y.target_24m,scores[k])
        p,r,_=precision_recall_curve(y.target_24m,scores[k])
        axes[0].plot(fpr,tpr,label=lab,color=c)
        axes[1].plot(r,p,label=lab,color=c)
    axes[0].plot([0,1],[0,1],"--",color="#A7B5BF",label="Dummy Prior")
    axes[1].axhline(y.target_24m.mean(),linestyle="--",color="#A7B5BF",label="Dummy Prior")
    axes[0].set(title="ROC",xlabel="Taux de faux positifs",ylabel="Rappel")
    axes[1].set(title="Précision-rappel",xlabel="Rappel",ylabel="Précision")
    axes[1].legend(frameon=False,fontsize=9)
    save(fig,"roc_pr")
else:
    raise FileNotFoundError("Les scores verrouillés sont nécessaires à la reconstruction des courbes.")

