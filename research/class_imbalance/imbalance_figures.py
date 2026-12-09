"""Plot development-only imbalance diagnostics at 300 DPI."""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve


def plot_all(folder,t,pred,y,cfg):
    folder.mkdir(parents=True,exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    m=t["model_comparison"].set_index("model")
    names=["top_20_tuned","top_20_rebalanced","l1_selected_tuned","l1_selected_rebalanced"]
    colors=["#26657f","#d16c46","#49937b","#8960a0"]

    def save(fig,name):
        fig.savefig(folder/f"{name}.png",dpi=300,bbox_inches="tight")
        plt.close(fig)

    d=t["class_distribution"].loc[lambda a:a.scope.str.match(r"^(train|validation)_\d{4}$")]
    ax=d.assign(year=d.scope.str[-4:]).plot.bar(x="year",y=["negatives","positives"],stacked=True,figsize=(9,5),rot=0)
    ax.set(title="Class distribution across development years",ylabel="Eligible Form D filings",xlabel="")
    save(ax.figure,"class_distribution")

    internal=t["internal_summary"]
    for file,methods,cols in [("weight_performance",["standard","weight"],["average_precision","recall","brier"]),
                               ("sampling_ratio_performance",["over","under"],["average_precision","precision","brier"])]:
        fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout="constrained")
        for ax,key in zip(axes,cols):
            filtered=internal.loc[internal.method.isin(methods)]
            for recipe,subset in filtered.groupby("recipe",sort=False):
                ax.plot(subset.experiment,subset[key],marker="o",label=recipe)
            ax.tick_params(axis="x",labelrotation=45,labelsize=8)
            ax.set(title=key.replace("_"," ").title(),xlabel="Intervention")
        axes[0].legend(fontsize=8)
        save(fig,file)

    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    table=t["method_leaders"].loc[lambda a:a.method.isin(["over","under"])]
    for ax,key in zip(axes,["average_precision","fit_seconds"]):
        table.pivot(index="recipe",columns="method",values=key).plot.bar(ax=ax,rot=0)
        ax.set(title=key.replace("_"," ").title(),xlabel="")
    save(fig,"oversampling_vs_undersampling")

    fig,axes=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    m.average_precision.sort_values().plot.barh(ax=axes[0],color="#28778a")
    axes[0].set(xlabel="Average precision",ylabel="",title="Main validation ranking")
    m.loc[names,["f1","f2"]].plot.barh(ax=axes[1],color=["#28778a","#a15432"])
    axes[1].set(xlabel="Score at 0.5",ylabel="",title="F1 and recall-weighted F2")
    save(fig,"model_comparison")

    for kind in ("roc","precision_recall","calibration"):
        fig,ax=plt.subplots(figsize=(8,5))
        for name,color in zip(names,colors):
            p=pred[name]
            if kind=="roc":
                a,b,_=roc_curve(y,p)
                ax.set(xlabel="False positive rate",ylabel="True positive rate",title="Main validation ROC")
            elif kind=="precision_recall":
                b,a,_=precision_recall_curve(y,p)
                ax.set(xlabel="Recall",ylabel="Precision",title="Main validation precision–recall")
            else:
                rows=t["calibration_results"].query("model == @name")
                a,b=rows.mean_probability,rows.observed_rate
                ax.set(xlabel="Mean predicted probability",ylabel="Observed positive rate",title="Calibration by score bin")
            ax.plot(a,b,label=name,color=color,marker="o" if kind=="calibration" else None,ms=4)
        if kind=="precision_recall":
            ax.axhline(y.mean(),ls="--",color="gray",label="Prevalence")
        else:
            ax.plot([0,1],[0,1],"--",color="gray",alpha=.55)
        ax.legend(fontsize=8)
        save(fig,kind)

    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for ax,key in zip(axes,["precision","fpr"]):
        for name,color in zip(names,colors):
            r=t["matched_operating_points"].query("model==@name and match=='recall'")
            ax.plot(r.recall,r[key],"o-",label=name,color=color)
        ax.set(xlabel="Achieved recall",ylabel=key,title=f"{key.upper()} at matched recall")
    axes[0].legend(fontsize=8)
    save(fig,"matched_operating_points")

    fig,axes=plt.subplots(1,4,figsize=(15,4),layout="constrained")
    for ax,name in zip(axes,names):
        row=m.loc[name]
        matrix=np.array([[row.tn,row.fp],[row.fn,row.tp]],dtype=int)
        ax.imshow(matrix,cmap="Blues",vmin=0,vmax=len(y))
        for (i,j),value in np.ndenumerate(matrix):
            ax.text(j,i,f"{value:,}",ha="center",va="center")
        ax.set(title=name,xlabel="Predicted",ylabel="Actual",xticks=[0,1],yticks=[0,1])
    save(fig,"confusion_matrices")

    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for ax,name in zip(axes.ravel(),names):
        for value,color in [(0,"#356984"),(1,"#be633f")]:
            p=pred[name][y==value]
            ax.hist(p,bins=np.linspace(0,1,26),weights=np.full(len(p),1/len(p)),histtype="step",color=color,label=f"Class {value}")
        ax.set(title=name,xlabel="Predicted probability",ylabel="Within-class fraction")
    axes[0,0].legend()
    save(fig,"predicted_probability_distributions")

    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for ratio,ax in zip(cfg["cost_ratios"],axes.ravel()):
        for n,color in zip(names,colors):
            r=t["cost_curves"].query("model==@n and fn_fp_cost_ratio==@ratio")
            ax.plot(r.threshold,r.cost_per_filing,color=color,label=n)
        ax.axvline(.5,ls="--",color="gray")
        ax.set(title=f"FN / FP cost = {ratio}",xlabel="Threshold",ylabel="Cost per filing")
    axes[0,0].legend(fontsize=7)
    save(fig,"financial_decision_cost")

    fig,axes=plt.subplots(1,2,figsize=(13,4.8),layout="constrained")
    year=t["subgroup_performance"].query("segment=='year'")
    for key,ax in zip(["average_precision","brier"],axes):
        year.pivot(index="group",columns="model",values=key).reindex(columns=names).plot.bar(ax=ax,rot=0,color=colors)
        ax.set(title=key.replace("_"," ").title(),xlabel="Validation year")
        ax.legend(fontsize=7)
    save(fig,"temporal_performance")

    fig,ax=plt.subplots(figsize=(9,5))
    internal.groupby(["recipe","method"]).fit_seconds.mean().unstack().plot.bar(ax=ax,rot=0)
    ax.set(title="Mean training time across internal folds",xlabel="",ylabel="Wall seconds")
    save(fig,"training_time")
