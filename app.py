"""FundSignal local application."""
import logging

import streamlit as st

from dashboard import sec_ui, workspace
from dashboard.analyses import LOGO
from dashboard.data_loader import table
from dashboard.styles import CSS

VIEWS = (workspace.overview, workspace.analysis_page, workspace.search, sec_ui.dataset_page,
         workspace.grouped, workspace.history_page)
LOG = logging.getLogger(__name__)

# Application version displayed in the user interface.
APP_VERSION = "1.0.1"

def model_information():
    with st.expander("Informations sur les modèles et limites"):
        st.write("SEC Form D · nouveau dépôt éligible observable à 24 mois · XGBoost L1 et XGBoost Top-20.")
        final = table("final_evaluation", "model_comparison")
        final = final.loc[(final.period == "test") & (final.rule == "f1") & final.model.isin(workspace.MODELS)]
        st.caption("Évaluation historique de janvier à septembre 2024 · 7 006 dépôts.")
        st.caption("Seuil de classification du modèle : maximum de F1 sur la validation 2020–2021. "
                   "Le seuil inférieur à 50 % augmente le rappel au prix d’une précision plus faible. "
                   "Le test final est réservé à l’évaluation.")
        st.dataframe(final[["model", "average_precision", "roc_auc", "brier"]].replace({"model": workspace.MODELS})
                     .rename(columns={"model": "Modèle", "average_precision": "Précision moyenne",
                                      "roc_auc": "ROC-AUC", "brier": "Brier"}), hide_index=True)
        st.write("Les probabilités d’origine peuvent être mal calibrées. Les résultats sont plus faibles sans "
                 "historique observable. Les dépôts hors périmètre réglementaire ne sont pas observés. "
                 "L’absence de validation prospective limite les conclusions pour les déclarations récentes "
                 "et les nouveaux émetteurs. FundSignal aide à prioriser les dossiers pour examen et ne fournit "
                 "pas de recommandation d’investissement.")


def main():
    st.set_page_config(page_title="FundSignal", page_icon=str(LOGO) if LOGO.is_file() else None,
                       layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    active = st.session_state.setdefault("navigation", workspace.NAV[0])
    with st.sidebar:
        if LOGO.is_file():
            st.image(str(LOGO), width="stretch")
        else:
            st.markdown("**FundSignal**")
        # FundSignal product identity and positioning.
        st.caption("Intelligence prédictive des marchés privés")
        st.caption("SEC Form D · Machine Learning · Horizon 24 mois")
        st.divider()
        for index, title in enumerate(workspace.NAV):
            st.button(title, key=f"page-{index + 1}", width="stretch",
                      type="primary" if active == title else "secondary",
                      on_click=workspace.navigate, args=(title,))
        st.caption(f"FundSignal {APP_VERSION} · Espace local")
    st.title(active)
    try:
        VIEWS[workspace.NAV.index(active)]()
        st.divider()
        model_information()
    except (OSError, ValueError, AssertionError) as error:
        LOG.exception("FundSignal could not complete the current operation")
        st.error(f"Opération impossible. {error}")


if __name__ == "__main__":
    main()
