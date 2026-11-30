"""Produce publication-ready chronological tuning diagnostics."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve


def plot_all(folder, tables, probabilities, y, cfg):
    folder.mkdir(parents=True,exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    trials = tables["optuna_trials"]
    models = tables["model_comparison"].set_index("model")
    chosen = tables["best_hyperparameters"]
    columns = list(cfg["search_space"])
    palette = {"top_20":"#22657d","l1_selected":"#a55437"}
    shown = ["full_standard","xgboost_full_standard_no_year","top_20_tuned","l1_selected_tuned"]
    colors = ["#636b74","#4a8c4d",*palette.values()]

    def save(fig,name):
        fig.savefig(folder/f"{name}.png",dpi=300,bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(12,4.5),sharey=True,layout="constrained")
    for ax,(recipe,data) in zip(axes,trials.groupby("recipe",sort=False)):
        current=chosen.query("recipe == @recipe").iloc[0]
        ax.scatter(data.trial,data.average_precision,color=palette[recipe],s=24,label="Trial")
        ax.plot(data.trial,data.average_precision.cummax(),color="#263747",label="Running best")
        ax.scatter(current.trial,current.average_precision,marker="D",s=70,color="#dc9a30",label="Frozen trial")
        ax.set(title=recipe,xlabel="Trial number",ylabel="Mean internal AP")
        ax.legend(fontsize=8)
    save(fig,"optimization_history")

    importance=tables["parameter_importance"].pivot(index="parameter",columns="recipe",values="fanova_importance")
    ax=importance.loc[importance.mean(axis=1).sort_values().index].plot.barh(figsize=(9,6),color=list(palette.values())[::-1])
    ax.set(xlabel="Normalized fANOVA importance",ylabel="",title="Hyperparameter importance")
    save(ax.figure,"hyperparameter_importance")

    fig,axes=plt.subplots(2,1,figsize=(14,7),layout="constrained")
    for ax,(recipe,data) in zip(axes,trials.groupby("recipe",sort=False)):
        normalized=[]
        for key in columns:
            kind,lo,hi=cfg["search_space"][key]
            values=data[key].to_numpy()
            if kind=="log":
                values,lo,hi=np.log(values),np.log(lo),np.log(hi)
            normalized.append((values-lo)/(hi-lo))
        score=data.average_precision.to_numpy()
        scaled=(score-score.min())/max(score.max()-score.min(),1e-10)
        for line,level in zip(np.column_stack([*normalized,scaled]),scaled):
            ax.plot(range(len(line)),line,color=plt.cm.viridis(level),alpha=.47,linewidth=.9)
        ax.set(title=recipe,ylabel="Position within range",xticks=range(len(columns)+1),
               xticklabels=[*columns,"Scaled AP"],ylim=(0,1))
        ax.tick_params(axis="x", labelrotation=13, labelsize=8)
    save(fig,"parallel_coordinates")

    fig,axes=plt.subplots(3,3,figsize=(13,10),sharey=True,layout="constrained")
    for key,ax in zip(columns,axes.ravel()):
        for recipe,data in trials.groupby("recipe",sort=False):
            ax.scatter(data[key],data.average_precision,color=palette[recipe],alpha=.72,label=recipe,s=17)
        ax.set(title=key,ylabel="Internal AP")
        if cfg["search_space"][key][0]=="log":
            ax.set_xscale("log")
    axes[0,0].legend(fontsize=8)
    save(fig,"parameter_performance")

    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    for recipe,data in trials.groupby("recipe",sort=False):
        axes[0].hist(data.average_precision,bins=13,alpha=.55,color=palette[recipe],label=recipe)
        axes[1].scatter(data.leaves,data.average_precision,c=palette[recipe],alpha=.65,label=recipe,s=22)
    axes[0].set(xlabel="Internal AP",ylabel="Trials",title="Trial score distribution")
    axes[1].set(xlabel="Mean tree leaves",ylabel="Internal AP",title="Complexity versus ranking")
    axes[0].legend(fontsize=8)
    save(fig,"score_distribution_and_complexity")

    selected_models=["xgboost_top_20","top_20_tuned","xgboost_l1_selected","l1_selected_tuned"]
    family_rows=models.loc[selected_models]
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),layout="constrained")
    for key,ax in zip(["average_precision","roc_auc","brier"],axes):
        values=np.array([[family_rows.iloc[i][key],family_rows.iloc[i+1][key]] for i in (0,2)])
        x=np.arange(2)
        ax.scatter(x-.16,values[:,0],color="#777777",label="Before",zorder=3)
        ax.scatter(x+.16,values[:,1],color="#377d8a",label="After",zorder=3)
        pad=max(.001, float(values.max()-values.min())*.35)
        ax.set(title=key.replace("_"," ").upper(),xticks=x,xticklabels=["Top-20","L1"],
               ylim=(values.min()-pad,values.max()+pad), xlim=(-.45,1.45))
        for z in range(2):
            ax.plot([z-.16,z+.16],values[z],color="#91a0a4",linewidth=1.4)
            for direction in range(2):
                ax.annotate(f"{values[z,direction]:.4f}",(z+(-.16 if direction==0 else .16),values[z,direction]),
                            xytext=(0,7),textcoords="offset points",ha="center",fontsize=8)
    axes[0].legend(fontsize=8)
    save(fig,"before_after_tuning")

    for kind in ("roc","precision_recall","calibration"):
        fig,ax=plt.subplots(figsize=(8,5.5))
        for model,color in zip(shown,colors):
            p=probabilities[model]
            if kind=="roc":
                x,v,_=roc_curve(y,p)
                label=f"{model} ({models.at[model,'roc_auc']:.3f})"
            elif kind=="precision_recall":
                v,x,_=precision_recall_curve(y,p)
                label=f"{model} ({models.at[model,'average_precision']:.3f})"
            else:
                bins=tables["calibration_results"].query("model == @model")
                x,v=bins.mean_probability,bins.observed_rate
                label=model
            ax.plot(x,v,marker="o" if kind=="calibration" else None,ms=4,label=label,color=color)
        if kind=="roc":
            ax.plot([0,1],[0,1],"--",color="gray")
            ax.set(xlabel="False positive rate",ylabel="True positive rate",title="2020–2021 validation ROC curves")
        elif kind=="precision_recall":
            ax.axhline(y.mean(),linestyle="--",color="gray",label="Validation prevalence")
            ax.set(xlabel="Recall",ylabel="Precision",title="2020–2021 validation precision–recall")
        else:
            ax.plot([0,1],[0,1],"--",color="gray",label="Ideal calibration")
            ax.set(xlabel="Mean predicted probability",ylabel="Observed rate",title="Calibration by predicted score bin",xlim=(0,1),ylim=(0,1))
        ax.legend(fontsize=8)
        save(fig,kind)

    fig,axes=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for recipe,data in trials.groupby("recipe",sort=False):
        axes[0].scatter(data.train_average_precision,data.average_precision,label=recipe,color=palette[recipe],alpha=.65)
    axes[0].set(xlabel="Mean training AP",ylabel="Mean validation AP",title="Internal train and validation")
    axes[0].legend(fontsize=8)
    models.loc[selected_models,"ap_gap"].plot.barh(ax=axes[1],color="#387f8c")
    axes[1].set(xlabel="Training AP minus validation AP",ylabel="",title="2020–2021 performance gap")
    save(fig,"train_validation_gap")

    internal=tables["internal_cv_results"]
    filtered=internal.loc[internal.selected | internal.reference].copy()
    filtered["design"]=np.where(filtered.selected,"Frozen","Reference")
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True,layout="constrained")
    for ax,(recipe,data) in zip(axes,filtered.groupby("recipe",sort=False)):
        data.pivot(index="fold",columns="design",values="average_precision").plot.bar(ax=ax,rot=0)
        ax.set(title=recipe,xlabel="Validation year",ylabel="AP",ylim=(0,.7))
    save(fig,"internal_fold_comparison")

    subgroup=tables["subgroup_performance"]
    for name,segments in [("performance_by_year",["year"]),("subgroup_performance",["issuer_overlap","history"])]:
        subset=subgroup.loc[subgroup.segment.isin(segments)]
        fig,axes=plt.subplots(1,2,figsize=(13,5),layout="constrained")
        for ax,key in zip(axes,["average_precision","roc_auc"]):
            view=subset.pivot(index="group",columns="model",values=key).reindex(columns=shown)
            view.plot.bar(ax=ax,rot=15,color=colors)
            ax.set(title=key.replace("_"," ").upper(),xlabel="",ylim=(0,1))
            ax.legend(fontsize=7)
        save(fig,name)
