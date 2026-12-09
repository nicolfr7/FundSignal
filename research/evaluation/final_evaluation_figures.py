"""Publication-size diagnostic figures for the locked 2024 evaluation."""
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from research.evaluation.final_evaluation_methods import COMPACT, NAMES, PRIMARY
from research.evaluation.final_evaluation_report import LABELS


def figures(folder,t,y,p,raw):
    folder.mkdir(parents=True,exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    colors = dict(zip(NAMES,["#165374","#a74f26","#42845d","#755c9d","#777777"]))
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(folder/f"{name}.png",dpi=300,bbox_inches="tight")
        plt.close(fig)
    def series(ax,frame,x,ylabel,col):
        for name,data in frame.groupby("model",sort=False):
            ax.plot(data[x],data[col],marker="o",markersize=3,color=colors[name],label=LABELS[name])
        ax.set_ylabel(ylabel)
    perf = t["model_comparison"].query("rule == 'default'").set_index("model").loc[list(NAMES)]
    fields = [("average_precision","Average precision"),("roc_auc","ROC AUC"),("brier","Brier score"),("log_loss","Log loss")]
    fig,axes = plt.subplots(2,2,figsize=(10,6))
    for ax,(field,title) in zip(axes.flat,fields):
        ax.barh([LABELS[k] for k in perf.index],perf[field],color=[colors[k] for k in perf.index])
        ax.invert_yaxis()
        ax.set_title(title)
    fig.suptitle("Final model performance on the 2024 holdout")
    save(fig,"final_model_performance")
    fig,axes = plt.subplots(2,2,figsize=(10,6))
    change=t["validation_test_comparison"].query("rule == 'default'")
    for ax,(field,title) in zip(axes.flat,fields):
        for row in change.query("metric == @field").itertuples():
            ax.plot(["2020–2021","2024"],[row.validation,row.test],marker="o",color=colors[row.model],label=LABELS[row.model])
        ax.set_title(title)
    axes[0,0].legend(fontsize=7)
    save(fig,"validation_vs_test")
    for is_roc in (True,False):
        fig,ax=plt.subplots(figsize=(7,5))
        for name in NAMES:
            prob=p["test"][name]
            if is_roc:
                x,z,_=roc_curve(y,prob)
            else:
                z,x,_=precision_recall_curve(y,prob)
            field,title=fields[int(is_roc)]
            ax.plot(x,z,label=f"{LABELS[name]} ({perf.loc[name,field]:.3f})",color=colors[name])
        if is_roc:
            ax.plot([0,1],[0,1],":",color="black")
            ax.set(xlabel="False positive rate",ylabel="True positive rate")
        else:
            ax.axhline(y.mean(),linestyle=":",color="black")
            ax.set(xlabel="Recall",ylabel="Precision")
        ax.set_title(f"2024 holdout — {title}")
        ax.legend(fontsize=8)
        save(fig,"roc_curves" if is_roc else "precision_recall_curves")
    conf=t["model_comparison"]
    fig,axes=plt.subplots(3,3,figsize=(10,10))
    for ax,row in zip(axes.flat,conf.itertuples()):
        mat=np.array([[row.tn,row.fp],[row.fn,row.tp]])
        ax.imshow(mat,vmin=0,vmax=len(y),cmap="Blues")
        for (i,j),v in np.ndenumerate(mat):
            ax.text(j,i,f"{v:,}",ha="center",va="center",color="white" if v>len(y)*.55 else "black")
        ax.set(xticks=[0,1],yticks=[0,1],title=f"{LABELS[row.model]} · {row.threshold:.3f}")
    fig.supxlabel("Predicted class")
    fig.supylabel("Observed class")
    save(fig,"confusion_matrices")
    fig,ax=plt.subplots(figsize=(7,5))
    frame=t["reliability_bins"].query("period == 'test' and scheme == 'fixed' and requested_bins == 10").sort_values("mean_probability")
    series(ax,frame,"mean_probability","Observed frequency","observed_rate")
    ax.plot([0,1],[0,1],":",color="black")
    ax.set(xlabel="Mean predicted probability",title="2024 reliability · ten fixed bins")
    ax.legend(fontsize=8)
    save(fig,"reliability")
    fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True)
    for ax,name in zip(axes,(PRIMARY,COMPACT)):
        for period in ("train","validation","test"):
            ax.hist(p[period][name],bins=np.linspace(0,1,26),density=True,histtype="step",label=period.title())
        ax.set(title=LABELS[name],xlabel="Predicted probability")
    axes[0].set_ylabel("Density")
    axes[1].legend()
    save(fig,"probability_distributions")
    fig,ax=plt.subplots(figsize=(8,4))
    pairs=t["pairwise_comparisons"].query("comparison == 'common_0.5' and metric == 'average_precision'")
    for i,r in enumerate(pairs.itertuples()):
        ax.plot([r.ci_lower,r.ci_upper],[i,i],color=colors[r.model])
        ax.plot(r.difference,i,"o",color=colors[r.model])
    ax.axvline(0,color="black",linestyle=":")
    ax.set(yticks=range(len(pairs)),yticklabels=[f"{LABELS[r.model]} − {LABELS[r.reference]}" for r in pairs.itertuples()],
           xlabel="AP difference and 95% paired CIK-bootstrap interval",title="Final ranking comparisons")
    save(fig,"bootstrap_intervals")
    fig,ax=plt.subplots(figsize=(8,4))
    series(ax,t["quarterly_performance"],"group","Average precision","average_precision")
    ax.set_title("Performance across test quarters")
    ax.legend(fontsize=7)
    save(fig,"quarterly_performance")
    fig,ax=plt.subplots(figsize=(8,7))
    sg=t["subgroup_performance"].query("model == @PRIMARY and sufficient")
    ax.barh((sg.dimension+" · "+sg.group),sg.average_precision,color=colors[PRIMARY],label="Average precision")
    ax.scatter(sg.prevalence,sg.dimension+" · "+sg.group,color="#a74f26",zorder=3,label="Prevalence")
    ax.set(xlabel="Average precision and class prevalence",title="L1 ranking across 2024 subgroups")
    ax.legend()
    save(fig,"subgroup_performance")
    fig,ax=plt.subplots(figsize=(9,6))
    top=t["data_drift"].query("period == 'test'").nlargest(12,"psi")
    pivot=t["data_drift"].loc[lambda q:q.feature.isin(top.feature)].pivot(index="feature",columns="period",values="psi")
    pivot.sort_values("test").plot.barh(ax=ax,color=["#165374","#bc805e"])
    ax.set(xlabel="PSI against training distribution",ylabel=None,title="Largest distribution shifts in the test cohort")
    save(fig,"data_drift")
    fig,axes=plt.subplots(1,3,figsize=(11,4))
    for ax,field in zip(axes,("amount_sold","offering_amount","previous_round_count")):
        for period,X in raw.items():
            vals=np.sort(np.log1p(X[field].dropna().to_numpy()))
            ax.plot(vals,np.arange(1,len(vals)+1)/len(vals),label=period.title())
        ax.set(title=field.replace("_"," ").title(),xlabel="log(1 + value)")
    axes[0].set_ylabel("Cumulative proportion")
    axes[-1].legend()
    save(fig,"feature_distributions")
    cap=t["capacity_curves"]
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for ax,col,lab in zip(axes.flat,("recall_at_k","lift","precision_at_k","recall_at_k"),
                          ("Cumulative gains","Lift","Precision","Recall")):
        if lab=="Recall":
            cap_plot=cap.query("model in [@PRIMARY,@COMPACT]")
            for (name,period),r in cap_plot.groupby(["model","period"]):
                ax.plot(r.budget,r[col],color=colors[name],linestyle="-" if period=="test" else "--",label=f"{LABELS[name]} · {period}")
        else:
            series(ax,cap.query("period == 'test'"),"budget",lab,col)
        if lab=="Cumulative gains":
            ax.plot([0,1],[0,1],":",color="black")
        ax.set(xlabel="Fraction of filings reviewed",ylabel=lab)
    axes[0,0].legend(fontsize=6)
    axes[1,1].legend(fontsize=6)
    save(fig,"review_capacity")
    fig,ax=plt.subplots(figsize=(8,5))
    costs=t["cost_scenarios"].query("period == 'test' and ((model in [@PRIMARY,@COMPACT] and rule in ['f1','theoretical']) or rule == 'trivial')")
    for (name,rule),frame in costs.groupby(["model","rule"]):
        ax.plot(frame.fn_fp_ratio,frame.cost_per_filing,marker="o",label=f"{LABELS.get(name,name.replace('_',' ').title())} · {rule}",
                color=colors.get(name),linestyle="--" if rule=="theoretical" else "-")
    ax.set(xlabel="False-negative cost relative to false-positive cost",ylabel="Hypothetical cost per filing",title="Prespecified financial decision scenarios")
    ax.legend(fontsize=7)
    save(fig,"financial_costs")
    fig,ax=plt.subplots(figsize=(7,4))
    for row in t["model_complexity"].query("model in [@PRIMARY,@COMPACT]").itertuples():
        ax.scatter(row.encoded,perf.loc[row.model,"average_precision"],s=row.trees,color=colors[row.model],label=LABELS[row.model])
    ax.set(xlabel="Encoded model columns",ylabel="Average precision",title="Model complexity and test ranking")
    ax.legend()
    save(fig,"complexity_vs_performance")
    if "shap_stability" in t:
        fig,axes=plt.subplots(1,2,figsize=(10,5),sharey=True)
        for ax,name in zip(axes,(PRIMARY,COMPACT)):
            frame=t["shap_stability"].query("model == @name and granularity == 'financial_block'").set_index("feature")
            frame[["share_validation","share_test"]].rename(columns={"share_validation":"Validation","share_test":"Test"}).plot.barh(
                ax=ax,color=["#8aacc0","#165374"],legend=ax is axes[1])
            ax.set(title=LABELS[name],xlabel="Share of grouped mean absolute SHAP",ylabel=None)
        save(fig,"shap_stability")
    fig,ax=plt.subplots(figsize=(7,5))
    hist=ax.hexbin(p["test"][PRIMARY],p["test"][COMPACT],gridsize=38,bins="log",mincnt=1,cmap="Blues")
    ax.plot([0,1],[0,1],":",color="black")
    ax.set(xlabel="L1 probability",ylabel="Top-20 probability",title="Candidate score agreement")
    fig.colorbar(hist,ax=ax,label="Filings per cell")
    save(fig,"model_agreement")
