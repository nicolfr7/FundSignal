"""Compact scientific figures for calibration and decision rules."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from research.class_imbalance.imbalance_methods import operating_curve


def plot_all(folder,t,selected,scores,y):
    folder.mkdir(parents=True,exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    names=[f"{r}_{m}" for r,m in selected.items()]
    recipes=list(selected)
    b=t["calibration_bins"]
    errors=t["calibration_errors"]
    methods=["original","platt","isotonic"]

    def save(fig,name):
        fig.savefig(folder/f"{name}.png",dpi=300,bbox_inches="tight")
        plt.close(fig)

    for period_mode in ("pooled","by_year"):
        fig,axes=plt.subplots(1,2,figsize=(11,5),layout="constrained")
        for r,ax in zip(recipes,axes):
            if period_mode=="pooled":
                frames=[(m,b.query("recipe==@r and method==@m and period=='all' and kind=='quantile' and requested_bins==10"))
                        for m in methods]
            else:
                m=selected[r]
                frames=[(yr,b.query("recipe==@r and method==@m and period==@yr and kind=='fixed' and requested_bins==10"))
                        for yr in ("2020","2021")]
            for label,d in frames:
                d=d.sort_values("mean_probability")
                ax.plot(d.mean_probability,d.observed_rate,"o-",label=label)
                ax.vlines(d.mean_probability,d.ci_lower,d.ci_upper,alpha=.35)
            ax.plot([0,1],[0,1],"--",color="gray")
            ax.set(title=r,xlabel="Mean predicted probability",ylabel="Observed positive rate",xlim=(0,1),ylim=(0,1))
            ax.legend()
        save(fig,"reliability_diagrams" if period_mode=="pooled" else "temporal_calibration")

    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for r,ax in zip(recipes,axes):
        for m in methods:
            ax.hist(scores[f"{r}_{m}"],bins=np.linspace(0,1,31),histtype="step",density=True,label=m)
        ax.set(title=r,xlabel="Probability",ylabel="Density")
        ax.legend()
    save(fig,"probability_distributions")

    fig,axes=plt.subplots(1,3,figsize=(13,4.6),layout="constrained")
    c=t["calibration_comparison"].query("period=='all' and recipe in @recipes")
    for ax,key in zip(axes,["brier","log_loss","ece"]):
        d=c if key!="ece" else errors.query("period=='all' and kind=='fixed' and requested_bins==10 and recipe in @recipes")
        d.pivot(index="recipe",columns="method",values=key).plot.bar(ax=ax,rot=0)
        ax.set(title=key.upper(),xlabel="")
        ax.legend(fontsize=8)
    save(fig,"calibration_error_comparison")

    fig,axes=plt.subplots(2,3,figsize=(14,8),layout="constrained")
    for n,row in zip(names,axes):
        d=t["threshold_analysis"].query("model==@n")
        for ax,keys in zip(row,[["precision","recall"],["f1","f2"],["balanced_accuracy","mcc"]]):
            for k in keys:
                ax.plot(d.threshold,d[k],label=k)
            ax.axvline(.5,ls="--",color="gray")
            ax.set(title=n,xlabel="Threshold",ylabel="Score")
            ax.legend(fontsize=8)
    save(fig,"threshold_metrics")

    fig,axes=plt.subplots(2,2,figsize=(9,7),layout="constrained")
    for n,row in zip(names,axes):
        for policy,ax in zip(["default","f1"],row):
            d=t["model_comparison"].query("model==@n and strategy==@policy").iloc[0]
            vals=np.array([[d.tn,d.fp],[d.fn,d.tp]],int)
            ax.imshow(vals,cmap="Blues",vmin=0,vmax=len(y))
            for (i,j),v in np.ndenumerate(vals):
                ax.text(j,i,f"{v:,}",ha="center",va="center",color="white" if v>len(y)/2 else "black")
            ax.set(title=f"{n} - {policy}",xlabel="Predicted",ylabel="Actual",xticks=[0,1],yticks=[0,1])
    save(fig,"confusion_matrices")

    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for ratio,ax in zip([1,2,5,10],axes.ravel()):
        for n in names:
            d=t["threshold_analysis"].query("model==@n")
            ax.plot(d.threshold,(d.fp+ratio*d.fn)/len(y),label=n)
        ax.axvline(1/(1+ratio),ls="--",color="gray")
        ax.set(title=f"FN / FP cost = {ratio}",xlabel="Threshold",ylabel="Cost per filing")
    axes[0,0].legend(fontsize=8)
    save(fig,"financial_costs")

    d=t["optimal_thresholds"].query("period=='all' and model in @names")
    ax=d.pivot(index="strategy",columns="model",values="threshold").plot.barh(figsize=(9,7))
    ax.set(title="Observed optimal threshold by decision rule",xlabel="Threshold",ylabel="")
    save(ax.figure,"optimal_thresholds")

    fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout="constrained")
    for n in names:
        p=scores[n]
        precision,recall,_=precision_recall_curve(y,p)
        axes[0].plot(recall,precision,label=n)
        s=operating_curve(y,p)
        fraction=(s.fp+s.tp)/len(y)
        axes[1].plot(fraction,s.recall,label=n)
        good=fraction>0
        axes[2].plot(fraction[good],s.recall[good]/fraction[good],label=n)
    axes[0].axhline(np.mean(y),ls="--",color="gray")
    axes[1].plot([0,1],[0,1],"--",color="gray")
    axes[2].axhline(1,ls="--",color="gray")
    for ax,title,x,ylabel in zip(axes,["Precision–recall","Cumulative gains","Lift"],
                                ["Recall","Fraction selected","Fraction selected"],["Precision","Fraction of positives detected","Lift"]):
        ax.set(title=title,xlabel=x,ylabel=ylabel)
        ax.legend(fontsize=8)
    save(fig,"ranking_and_lift")

    s=t["subgroup_performance"].query("strategy=='f1' and segment in ['year','issuer_overlap','history']")
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for ax,k in zip(axes,["average_precision","recall"]):
        s.pivot(index="group",columns="model",values=k).plot.barh(ax=ax)
        ax.set(title=k.replace("_"," ").title(),xlabel="Score",ylabel="")
    save(fig,"subgroup_performance")
