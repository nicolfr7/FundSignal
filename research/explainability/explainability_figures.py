"""Figures for grouped attributions, interactions and private local explanations."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from research.explainability.explainability_methods import draw


def plot_all(folder,private,t,views,X,p,cfg):
    folder.mkdir(parents=True,exist_ok=True)
    (private/"waterfalls").mkdir(parents=True,exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    names=list(views)
    colors=["#286479","#bd633b"]

    def save(fig,name,path=folder):
        fig.savefig(path/f"{name}.png",dpi=300,bbox_inches="tight")
        plt.close(fig)

    for name,d in views.items():
        g=t["global_shap_importance"].query("recipe==@name").head(20).iloc[::-1]
        fig,ax=plt.subplots(figsize=(9,7))
        ax.barh(g.feature.str.replace(r"^.*?__","",regex=True),g.mean_abs,color=colors[0])
        ax.set(xlabel="Mean |SHAP| (log-odds)",title=f"Encoded feature importance - {name}")
        save(fig,f"{name}_global_importance")
        i=draw(len(X),2000,cfg["seed"]+4)
        ex=shap.Explanation(values=d["values"][i],data=d["matrix"][i],
                            feature_names=d["mapping"].encoded_column.str.split("__",n=1).str[-1].tolist())
        shap.plots.beeswarm(ex,max_display=16,show=False)
        save(plt.gcf(),f"{name}_beeswarm")
        for record in d["cases"]:
            values=record["contributions"]
            rest=record["other_group_sum"]
            expl=shap.Explanation(values=np.array([*values.values(),rest]),base_values=record["expected_margin"],
                                  feature_names=[*values,"All other groups"])
            shap.plots.waterfall(expl,max_display=10,show=False)
            plt.gca().set_title(f"{record['case']} | {record['category']}",pad=25)
            save(plt.gcf(),record["case"],private/"waterfalls")

    g=t["grouped_shap_importance"]
    top=g.query("recipe=='l1_selected' and is_source_group").head(15).feature
    d=g.loc[g.feature.isin(top)].pivot(index="feature",columns="recipe",values="mean_abs").reindex(top).iloc[::-1]
    ax=d.plot.barh(figsize=(10,7),color=colors)
    ax.set(title="Grouped SHAP comparison",xlabel="Mean absolute signed-sum contribution (log-odds)",ylabel="")
    save(ax.figure,"grouped_shap")
    d=t["financial_block_importance"].pivot(index="feature",columns="recipe",values="normalized_share")
    ax=d.sort_values("l1_selected").plot.barh(figsize=(10,6),color=colors)
    ax.set(title="Financial block attribution shares",xlabel="Share of summed absolute block importance",ylabel="")
    save(ax.figure,"financial_blocks")

    a=views["l1_selected"]
    for fields,title in [
        (["previous_round_count","previous_reported_funding","days_since_last_round","previous_average_round_amount"],"historical"),
        (["amount_sold","offering_amount","funding_completion_rate","average_investment","minimum_investment","investor_count"],"current"),
        (["company_age","days_since_first_observed_round"],"company")]:
        ncols=2
        fig,axes=plt.subplots(len(fields)//ncols,ncols,figsize=(11,3.8*(len(fields)//ncols)),squeeze=False,layout="constrained")
        for f,ax in zip(fields,axes.ravel()):
            y=a["grouped"][:,a["groups"].index(f)]
            x=X[f].to_numpy(dtype=float)
            have=np.isfinite(x)
            xx, yy = x[have], y[have]
            nz = xx != 0
            labels = np.full(len(xx), -1, dtype=int)
            if np.unique(xx[nz]).size > 1:
                labels[nz] = pd.qcut(xx[nz], min(16, np.unique(xx[nz]).size), labels=False, duplicates="drop")
            else:
                labels[nz] = 0
            frame = pd.DataFrame({"x": xx, "y": yy, "bin": labels})
            q = frame.groupby("bin").agg(x=("x","median"), y=("y","median"), n=("y","size"),
                                          low=("y",lambda v:v.quantile(.25)), high=("y",lambda v:v.quantile(.75)))
            q = q.loc[q.n.ge(30)].sort_values("x")
            ax.plot(q.x,q.y,"o-",color=colors[0])
            ax.vlines(q.x,q.low,q.high,color=colors[0],alpha=.45)
            ax.axhline(0,color="gray",lw=.8)
            unit="USD" if f in ["previous_reported_funding","previous_average_round_amount","amount_sold",
                 "offering_amount","average_investment","minimum_investment"] else (
                 "days" if "days_since" in f else "years" if f=="company_age" else "ratio" if "rate" in f else "count")
            if unit=="USD":
                ax.set_xscale("symlog",linthresh=1000)
            ax.set(title=f"{f} | observed n={have.sum():,}",xlabel=unit+(" (symmetric log scale)" if unit=="USD" else ""),
                   ylabel="Median SHAP and IQR (log-odds)")
        save(fig,f"{title}_dependence")

    fig,axes=plt.subplots(1,2,figsize=(13,6),layout="constrained")
    ds=t["feature_dependence_summary"].query("recipe=='l1_selected'")
    for f,ax in zip(["industry","entity_type"],axes):
        d=ds.query("feature==@f").nlargest(12,"n").sort_values("mean_signed")
        ax.barh([f"{k} (n={n:,})" for k,n in zip(d.bin,d.n)],d.mean_signed,color=colors[0])
        ax.set(title=f,xlabel="Mean signed grouped SHAP (log-odds)")
    save(fig,"categorical_dependence")

    i=t["interaction_importance"].query("recipe=='l1_selected'").nlargest(12,"mean_abs")
    fig,ax=plt.subplots(figsize=(11,6))
    ax.barh((i.left+" × "+i.right).iloc[::-1],i.mean_abs.iloc[::-1],color=colors[0])
    ax.set(title="Largest exact TreeSHAP group interactions",xlabel="Mean |pair contribution| (log-odds)")
    save(fig,"interaction_importance")

    shared = [f for f in top if f in views["top_20"]["groups"]][:9]
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout="constrained")
    for name,ax in zip(names,axes):
        matrix=np.full((len(shared),len(shared)),np.nan)
        d=t["interaction_importance"].query("recipe==@name")
        for r in d.itertuples():
            if r.left in shared and r.right in shared:
                u,v=shared.index(r.left),shared.index(r.right)
                matrix[u,v]=matrix[v,u]=r.mean_abs
        im=ax.imshow(matrix,cmap="YlGnBu",vmin=0,vmax=.11)
        labels=[f.replace("_"," ") for f in shared]
        ax.set(title=name,xticks=range(len(shared)),xticklabels=labels,yticks=range(len(shared)),yticklabels=labels)
        ax.tick_params(axis="x",labelrotation=50,labelsize=7)
        ax.tick_params(axis="y",labelsize=7)
    fig.colorbar(im,ax=axes,label="Mean absolute interaction (log-odds)")
    save(fig,"interaction_heatmap")

    errors=t["error_group_contributions"].query("recipe=='l1_selected' and feature in @top")
    fig,axes=plt.subplots(1,2,figsize=(14,7),layout="constrained")
    for keys,ax in zip([["TP","FN"],["TN","FP"]],axes):
        errors.loc[errors.outcome.isin(keys)].pivot(index="feature",columns="outcome",values="mean_signed").reindex(top).iloc[::-1].plot.barh(ax=ax,color=colors)
        ax.set(title=" versus ".join(keys),xlabel="Mean signed grouped SHAP (log-odds)",ylabel="")
    save(fig,"error_contributions")

    for table,names_col,title,file in [
        ("temporal_importance","year","Temporal attribution stability","temporal_importance"),
        ("subgroup_importance","subgroup","Attributions by issuer overlap and history","subgroup_importance")]:
        d=t[table].query("recipe=='l1_selected' and feature in @top").copy()
        if names_col=="subgroup":
            d=d.loc[d.subgroup.isin(["Seen issuer","Unseen issuer","Observed history","No observed history"])]
        ax=d.pivot(index="feature",columns=names_col,values="mean_abs").reindex(top).iloc[::-1].plot.barh(figsize=(11,7))
        ax.set(title=title,xlabel="Mean absolute grouped SHAP (log-odds)",ylabel="")
        save(ax.figure,file)

    fig,ax=plt.subplots(figsize=(7,6))
    ax.hexbin(p["l1_selected"],p["top_20"],gridsize=48,mincnt=1,bins="log",cmap="viridis")
    ax.plot([0,1],[0,1],"--",color="gray")
    ax.set(xlabel="L1 probability",ylabel="Top-20 probability",title="Validation score agreement")
    save(fig,"model_agreement")

    d=t["cross_method_ranks"].query("recipe=='l1_selected' and is_source_group")
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for key,ax in zip(["group_gain","total_gain","ap_loss"],axes):
        available=d.dropna(subset=[key])
        ax.scatter(available[key].rank(ascending=False),available.mean_abs.rank(ascending=False),color=colors[0])
        ax.set(title=key.replace("_"," ").title(),xlabel="Comparison rank",ylabel="SHAP rank on matched fields")
    save(fig,"cross_method_importance")
