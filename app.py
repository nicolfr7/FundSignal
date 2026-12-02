"""Launch with python -m streamlit run app.py."""
import logging

import streamlit as st

from dashboard import pages
from dashboard.components import CSS, hero
from dashboard.presentation_mode import navigation, presentation

EXPLORE = [
    ("Accueil", "Prédiction des financements futurs à partir des données SEC Form D", pages.home),
    ("Contexte financier", "Financement privé et cible réglementaire", pages.finance),
    ("Jeu de données", "Filtres, distributions et aperçu sans identifiants", pages.dataset),
    ("Analyse exploratoire", "Distributions du développement et valeur de l’historique", pages.eda),
    ("Prétraitement", "Règles de validité et transformations à date", pages.prep),
    ("Protocole expérimental", "Découpage chronologique, purges et maturité des labels", pages.protocol),
    ("Comparaison des modèles", "Métriques et courbes de validation 2020–2021", pages.compare),
    ("Sélection des variables", "Configurations, importances et stabilité entre plis", pages.selection),
    ("Hyperparamètres", "Essais Optuna archivés et compromis de complexité", pages.tuning),
    ("Déséquilibre des classes", "Pondération, échantillonnage et décisions appariées", pages.imbalance),
    ("Calibration et seuils", "Fiabilité des probabilités et simulation en validation", pages.calibration),
    ("Résultats finaux", "Test 2024 · résultats archivés et rejeu des modèles figés", pages.results),
    ("Prédiction en direct", "Deux inférences réelles sur un dépôt de validation", pages.live),
    ("Explicabilité SHAP", "Reconstruction de la marge et des contributions", pages.shap_page),
    ("Application financière", "Capacité de revue, précision, rappel et lift", pages.funding),
]
log = logging.getLogger(__name__)


def position(key, maximum):
    try:
        return max(1,min(maximum,int(st.query_params.get(key,1))))
    except ValueError:
        return 1


def main():
    st.set_page_config(page_title="Equity Funding Analytics", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS,unsafe_allow_html=True)
    st.session_state.setdefault("mode","Soutenance" if st.query_params.get("mode")=="soutenance" else "Exploration")
    st.session_state.setdefault("step",position("section",28))
    st.session_state.setdefault("annexes",st.session_state.step>15)
    st.session_state.setdefault("explore",position("page",len(EXPLORE)))
    st.session_state.setdefault("projection",st.query_params.get("projection")=="1")

    top=st.columns([2,1.35,1.35,1.2],vertical_alignment="center")
    top[0].markdown("**Equity Funding Analytics**")
    mode=top[1].radio("Mode",["Exploration","Soutenance"],key="mode",horizontal=True,label_visibility="collapsed")
    projecting=top[2].toggle("Projection",key="projection")
    if mode=="Soutenance":
        st.session_state["show_annexes"]=st.session_state["annexes"]
        show=top[3].toggle("Annexes",key="show_annexes",
                           on_change=lambda:st.session_state.update(annexes=st.session_state.show_annexes))
        if not show and st.session_state.step>15:
            st.session_state["step"]=15
    if projecting:
        st.markdown("""<style>[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{display:none!important}
                       .block-container{padding-top:1.25rem;padding-bottom:1.25rem;max-width:1450px}
                       .hero{padding-block:18px;margin-bottom:8px}
                       .hero p:empty{display:none}
                       [data-testid="stMetric"]{min-height:0;padding:9px 13px}
                       [data-testid="stMain"] [data-testid="stMarkdownContainer"] p{font-size:1.13rem;line-height:1.48}
                       [data-testid="stMain"] [data-testid="stImage"] img {
                           max-height:48vh;width:auto!important;max-width:100%;object-fit:contain;
                       }
                       </style>""",unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("**Equity Funding Analytics**")
        st.caption("ESILV · Informatique et Finance")
        if mode=="Exploration" and not projecting:
            for title,start,end in [("Données et protocole",1,7),("Modèles et résultats",7,13),("Démonstration",13,16)]:
                st.markdown(f"**{title}**")
                for i in range(start,end):
                    st.button(EXPLORE[i-1][0],key=f"page-{i}",width="stretch",
                              type="primary" if st.session_state.explore==i else "secondary",
                              on_click=lambda j=i:st.session_state.update(explore=j))
        elif mode=="Soutenance":
            st.caption("Parcours guidé · 15 sections, plus 13 annexes facultatives.")
        st.caption("Données et modèles publiés · calcul local")

    try:
        if mode=="Soutenance":
            navigation()
            st.query_params.from_dict({"mode":"soutenance","section":str(st.session_state.step),
                                       **({"projection":"1"} if projecting else {})})
            presentation(st.session_state.step)
        else:
            if projecting:
                st.session_state["explore_selector"]=st.session_state.explore
                st.selectbox("Section",list(range(1,16)),key="explore_selector",
                             format_func=lambda i:EXPLORE[i-1][0],
                             on_change=lambda:st.session_state.update(explore=st.session_state.explore_selector))
            elif st.session_state.explore==1:
                st.caption("Ouvrir le menu latéral pour naviguer, ou activer le mode Soutenance.")
            i=st.session_state.explore
            st.query_params.from_dict({"mode":"exploration","page":str(i),
                                       **({"projection":"1"} if projecting else {})})
            title,desc,render=EXPLORE[i-1]
            hero("Equity Funding Analytics" if i==1 else title,f"{i:02d} / 15 · EXPLORATION",desc)
            render()
    except (OSError,ValueError,AssertionError) as error:
        log.exception("Dashboard evidence or inference error")
        st.error("Impossible de charger ou de vérifier les ressources de cette section. "
                 "Vérifiez que le dépôt est complet et que les dépendances sont installées.")
        st.caption(str(error))


if __name__=="__main__":
    main()

