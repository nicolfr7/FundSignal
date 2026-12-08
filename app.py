"""Launch with python -m streamlit run app.py."""
import logging

import streamlit as st

from dashboard import pages
from dashboard.components import CSS, hero

PAGES = [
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
GROUPS = (
    ("Données et méthodologie", range(1, 7)),
    ("Machine Learning", range(7, 13)),
    ("Analyse financière", range(13, 16)),
)
log = logging.getLogger(__name__)


def initial_page():
    try:
        return max(1, min(len(PAGES), int(st.query_params.get("page", "1"))))
    except ValueError:
        return 1


def main():
    st.set_page_config(page_title="Equity Funding Analytics", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    st.session_state.setdefault("active_page", initial_page())
    st.session_state.setdefault("projection", st.query_params.get("projection") == "1")

    brand, controls = st.columns([3, 1], vertical_alignment="center")
    brand.markdown("**Equity Funding Analytics**")
    projecting = controls.toggle("Projection", key="projection")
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
        st.session_state["page_selector"] = st.session_state.active_page
        st.selectbox(
            "Page", range(1, len(PAGES) + 1), key="page_selector",
            format_func=lambda index: PAGES[index - 1][0],
            on_change=lambda: st.session_state.update(active_page=st.session_state.page_selector),
        )
    else:
        with st.sidebar:
            st.markdown("**Equity Funding Analytics**")
            for category, indices in GROUPS:
                st.markdown(f"**{category}**")
                for index in indices:
                    st.button(
                        PAGES[index - 1][0], key=f"page-{index}", width="stretch",
                        type="primary" if st.session_state.active_page == index else "secondary",
                        on_click=lambda page=index: st.session_state.update(active_page=page),
                    )
            st.caption("Données et modèles publiés · calcul local")

    index = st.session_state.active_page
    params = {"page": str(index)}
    if projecting:
        params["projection"] = "1"
    if st.query_params.to_dict() != params:
        st.query_params.from_dict(params)

    title, description, render = PAGES[index - 1]
    category = next(category for category, indices in GROUPS if index in indices)
    hero("Equity Funding Analytics" if index == 1 else title, category.upper(), description)

    try:
        render()
    except (OSError, ValueError, AssertionError) as error:
        log.exception("Dashboard evidence or inference error")
        st.error("Impossible de charger ou de vérifier les ressources de cette page. "
                 "Vérifiez que le dépôt est complet et que les dépendances sont installées.")
        st.caption(str(error))


if __name__ == "__main__":
    main()
