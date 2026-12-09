"""Published dataset explorer."""
import plotly.express as px
import streamlit as st

from dashboard import charts
from dashboard.components import data_grid, fr, measure
from dashboard.data_loader import display_sample, filter_filings, release, table
from dashboard.labels import ENTITIES, INDUSTRIES, field
from research.data_preparation.preprocessing import CANDIDATES

HISTORY = {"Tous": None, "Avec historique observable": True, "Sans historique observable": False}
def dataset():
    frame, _ = release()
    a, b, c, d = st.columns(4)
    years = a.slider("Années", int(frame.filing_year.min()), int(frame.filing_year.max()),
                     (int(frame.filing_year.min()), int(frame.filing_year.max())))
    industries = b.multiselect("Secteurs", sorted(frame.industry.dropna().unique()),
                               format_func=lambda k: INDUSTRIES.get(k, k), placeholder="Tous les secteurs")
    types = c.multiselect("Types d’entité", sorted(frame.entity_type.dropna().unique()),
                          format_func=lambda k: ENTITIES.get(k, k), placeholder="Tous les types")
    history = d.selectbox("Historique", list(HISTORY))
    subset = filter_filings(frame, years, industries, types, HISTORY[history])
    for col, (label, value) in zip(st.columns(4), [
        ("Dépôts filtrés", fr(len(subset))), ("Émetteurs distincts", fr(subset.cik.nunique())),
        ("Colonnes source", str(frame.shape[1])), ("Positifs", measure(subset.target_24m.mean(),True,2) if len(subset) else "—"),
    ]):
        col.metric(label, value)
    overview, detail, dictionary, preview = st.tabs(["Distributions", "Statistiques et valeurs manquantes", "Dictionnaire", "Aperçu sans identifiants"])
    if subset.empty:
        st.warning("Aucun dépôt ne correspond aux filtres.")
    with overview:
        if len(subset):
            classes = subset.target_24m.value_counts().reindex([0, 1], fill_value=0)
            st.caption(f"Répartition du filtre · {fr(classes[0])} dépôts sans suite observée · "
                       f"{fr(classes[1])} dépôts suivis d’une déclaration éligible à 24 mois")
            left, right = st.columns([1.25, 1])
            counts = subset.groupby(["filing_year","target_24m"]).size().rename("Dépôts").reset_index()
            counts["Classe"] = counts.target_24m.map({0:"Négatif",1:"Positif"})
            with left:
                charts.bars(counts,"filing_year","Dépôts","dataset-year",color="Classe")
            by_sector = subset.industry.value_counts().head(10).rename_axis("Secteur").rename("Dépôts").reset_index()
            by_sector["Secteur"] = by_sector.Secteur.map(lambda k: INDUSTRIES.get(k,k))
            with right:
                charts.bars(by_sector.iloc[::-1],"Dépôts","Secteur","dataset-sector",orientation="h")
    with detail:
        if len(subset):
            st.subheader("Variables numériques")
            stats = subset.select_dtypes("number").describe().T.reset_index(names="feature").rename(columns={
                "count":"Effectif", "mean":"Moyenne", "std":"Écart-type", "min":"Min.", "max":"Max."})
            stats["feature"] = stats["feature"].map(field)
            data_grid(stats)
            miss = subset[list(CANDIDATES)].isna().mean().sort_values(ascending=False).head(15)
            charts.bars(miss.rename(index=lambda key: field(key)[:48]).rename_axis("feature").reset_index(name="Proportion").iloc[::-1],
                        "Proportion","feature","dataset-missing",orientation="h")
    with dictionary:
        dictionary_frame = table("eda","data_dictionary")[["feature","definition","role"]]
        data_grid(dictionary_frame.assign(role=dictionary_frame.role.replace({"reference":"Référence", "target":"Cible", "candidate":"Candidate"}))
                  .rename(columns={"feature": "Identifiant technique"}))
    with preview:
        sample = display_sample(subset)
        sample["industry"] = sample.industry.replace(INDUSTRIES)
        sample["entity_type"] = sample.entity_type.replace(ENTITIES)
        sample["offering_amount"] = sample.offering_amount.round(-3)
        sample["amount_sold"] = sample.amount_sold.round(-3)
        data_grid(sample)
        st.caption("Montants affichés arrondis au millier d’USD. Accession, CIK, numéro d’offre et date exacte masqués.")
