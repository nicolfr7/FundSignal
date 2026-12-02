"""Projection routes driven by the existing French defense plan."""
import pandas as pd
import streamlit as st

from dashboard import charts, pages
from dashboard.components import data_grid, hero, image, pipeline
from dashboard.data_loader import slides, table

ANNEX_FIGURES = {
    23: ("final_evaluation","precision_recall_curves"),
    25: ("final_evaluation","reliability"),
    27: ("explainability","historical_dependence"),
}


def outline():
    return [["Accueil","Equity Funding Analytics"], *slides()]


def increment(steps):
    st.session_state["step"] = max(1,min(15,st.session_state["step"]+steps))


def navigation():
    entries = outline()
    prev, direct, next_ = st.columns([1, 3.2, 1],vertical_alignment="bottom")
    current=st.session_state["step"]
    prev.button("Précédent",width="stretch",disabled=current<=1 or current>15,on_click=increment,args=(-1,))
    allowed=list(range(1,29 if st.session_state["annexes"] else 16))
    st.session_state["step_selector"] = current
    direct.selectbox("Accès direct",allowed,key="step_selector",
                     format_func=lambda i:f"{i:02d} · {entries[i-1][1]}" if i<=15 else f"A{i-15:02d} · {entries[i-1][1]}",
                     on_change=lambda:st.session_state.update(step=st.session_state.step_selector))
    next_.button("Suivant",width="stretch",type="primary",disabled=current>=15,on_click=increment,args=(1,))
    st.progress(min(st.session_state["step"],15)/15,text=(
        f"Parcours principal · {st.session_state['step']} sur 15"
        if st.session_state["step"]<=15 else "Annexes techniques · parcours principal 15 sur 15"))


def annex(rows, step):
    if step==23:
        a,b=st.columns(2)
        with a:
            image("final_evaluation","roc_curves","ROC sur le test réservé")
        with b:
            image(*ANNEX_FIGURES[step],"Précision-rappel sur le test réservé")
    elif step in ANNEX_FIGURES:
        image(*ANNEX_FIGURES[step])
    else:
        body(rows)


def body(rows):
    if not rows:
        return
    split = [r.split("|") for r in rows]
    if len(split[0]) >= 2:
        width=len(split[0])
        if width>=3 or (len(split)>4 and split[0][0] in ("Modèle","Budget","Paramètre","Règle")):
            data=[r for r in split[1:] if len(r)==width]
            if data:
                data_grid(pd.DataFrame(data,columns=split[0]))
            for tail in split[1:]:
                if len(tail)!=width:
                    st.write(" · ".join(tail))
            return
    for parts in split:
        if len(parts)==1:
            st.write(parts[0])
        else:
            title,*tail=parts
            st.markdown(f"**{title}**  \n{' · '.join(tail)}")


def grouped(rows):
    columns=st.columns(len(rows))
    for col, row in zip(columns,rows,strict=True):
        head,*tail=row.split("|")
        col.markdown(f"**{head}**  \n{' · '.join(tail)}")


def presentation(step):
    tag,title,*rows=outline()[step-1]
    ident=f"{step:02d} / 15 · {tag.upper()}" if step<=15 else f"ANNEXE {step-15:02d} / 13"
    hero(title,ident,"Prédiction des financements futurs à partir des données SEC Form D" if step==1 else "")
    if step==1:
        pages.home(projected=True)
    elif step==4:
        pipeline(*(row.split("|")[0] for row in rows[:4]))
        for col,row in zip(st.columns(4),rows[4:],strict=True):
            value,label=row.split("|")
            col.metric(label.capitalize(),value)
        st.info("Le CIK identifie l’émetteur. Le numéro d’offre aide à dédupliquer les déclarations. "
                "Les historiques utilisent les jours strictement antérieurs.")
    elif step==5:
        grouped(rows[:3]); st.info(rows[3]); st.write(rows[4])
    elif step==6:
        a,b=st.columns([1,1.3])
        with a:
            grouped(rows[:2]); body(rows[2:])
        with b:
            data=table("eda","financial_target_rates").query("feature == 'previous_round_count'").copy()
            data["Taux de positifs (%)"]=data.rate*100
            charts.bars(data,"group","Taux de positifs (%)","projection-eda")
    elif step==7:
        pages.protocol(compact=True)
    elif step==12:
        body(rows[:6])
        a,b,c=st.columns(3)
        a.metric("Gain d’AP · L1 / logistique","+0,02691")
        b.metric("ROC-AUC · L1","0,81320")
        c.metric("Rappel · L1 au seuil F1","73,48 %")
        st.markdown(f"**{rows[7]}** · {rows[9]}")
        st.caption(rows[10])
    elif step==13:
        a,b=st.columns([1.25,1])
        with a:
            d=table("explainability","financial_block_importance").query("recipe == 'l1_selected'").nlargest(5,"normalized_share").copy()
            d["feature"]=d.feature.replace(pages.BLOCK_LABELS)
            charts.bars(d.iloc[::-1],"normalized_share","feature","projection-shap",orientation="h")
        with b:
            body(rows[3:])
    elif step==14:
        body(rows[:4])
        for col,row in zip(st.columns(3),rows[4:7],strict=True):
            value,label=row.split("|")
            col.metric(label.capitalize(),value)
        st.success(rows[7])
    elif step>15:
        annex(rows,step)
    else:
        body(rows)

