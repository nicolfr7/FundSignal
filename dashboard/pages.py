"""Explore the project from public aggregates and the published release."""
import secrets

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard import charts
from dashboard.components import LABELS, data_grid, fr, image, measure, name, pipeline
from dashboard.data_loader import display_sample, filter_filings, release, table, validation_cohort, validation_row
from dashboard.model_loader import BLOCK_LABELS, explain, probabilities, reproduce
from preprocessing import CANDIDATES

RECIPES = ("l1_selected", "top_20")
RANKING = ["average_precision", "roc_auc", "brier"]
DECISION = ["f1", "recall", "precision"]
METRICS = RANKING + DECISION
HISTORY = {"Tous": None, "Avec historique observable": True, "Sans historique observable": False}
PARTITIONS = {
    "train": "Entraînement", "purge_before_validation": "Purge avant validation",
    "validation": "Validation", "purge_before_test": "Purge avant test", "test": "Test réservé",
}
CALIBRATION = {"original": "D’origine", "platt": "Platt", "isotonic": "Isotone"}
METHODS = {"standard": "Standard", "weight": "Pondération", "over": "Suréchantillonnage", "under": "Sous-échantillonnage"}
INDUSTRIES = {
    "Other": "Autre", "Other Technology": "Autres technologies", "Biotechnology": "Biotechnologies",
    "Commercial": "Immobilier commercial", "Residential": "Immobilier résidentiel",
    "Other Real Estate": "Autres activités immobilières", "Other Health Care": "Autres activités de santé",
    "Manufacturing": "Industrie manufacturière", "Investing": "Investissement",
    "REITS and Finance": "Sociétés foncières et finance", "Oil and Gas": "Pétrole et gaz",
    "Retailing": "Commerce de détail", "Business Services": "Services aux entreprises",
    "Other Banking and Financial Services": "Autres services bancaires et financiers",
    "Other Energy": "Autres activités énergétiques", "Agriculture": "Agriculture",
    "Computers": "Informatique", "Pharmaceuticals": "Industrie pharmaceutique",
    "Telecommunications": "Télécommunications", "Restaurants": "Restauration",
    "Insurance": "Assurance", "Hospitals and Physicians": "Hôpitaux et médecins",
    "Medical Equipment": "Équipement médical", "Health Insurance": "Assurance santé",
    "Airlines and Airports": "Transport aérien et aéroports", "Travel": "Voyages",
    "Tourism": "Tourisme", "Environmental Services": "Services environnementaux",
    "Electric Utilities": "Services électriques", "Energy Conservation": "Économies d’énergie",
    "Coal Mining": "Extraction de charbon", "Other Travel": "Autres activités de voyage",
    "Other Health": "Autres activités de santé",
}
ENTITIES = {
    "Corporation": "Société", "Limited Liability Company": "Société à responsabilité limitée",
    "Limited Partnership": "Société en commandite", "General Partnership": "Société en nom collectif",
    "Business Trust": "Fiducie commerciale", "Other": "Autre",
}


def archived(stage, sections):
    tabs = st.tabs(list(sections))
    for tab, (caption, image_name) in zip(tabs, sections.items(), strict=True):
        with tab:
            image(stage, image_name, caption)


def home(projected=False):
    values = [
        ("Dépôts", "121 302"), ("Émetteurs", "86 137"), ("Colonnes", "49"), ("Horizon", "24 mois"),
        ("AP sur le test · L1", "0,54212"), ("ROC-AUC sur le test · L1", "0,81320"),
        ("Tests réussis · projet principal", "58"),
    ]
    for columns, entries in [(4, values[:4]), (3, values[4:])]:
        for col, (label, value) in zip(st.columns(columns), entries):
            col.metric(label, value)
    if not projected:
        st.subheader("Question de recherche")
    st.write("Les informations financières, structurelles et historiques connues au moment d’un dépôt "
             "permettent-elles de prévoir un nouveau dépôt éligible du même émetteur dans les 24 mois ?")
    pipeline("Archives SEC", "Construction de la cible", "Prétraitement", "Validation purgée", "Modèles figés", "Test 2024")
    st.caption("Projet ESILV · 4e année · Informatique et Finance")


def finance():
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Financement en fonds propres")
        st.write("Une entreprise peut émettre des titres de capital à plusieurs étapes de son développement. "
                 "Dans les marchés privés, un analyste doit comparer des dossiers inégalement documentés.")
        st.subheader("À quoi sert le score ?")
        st.write("Classer des dossiers lorsque la capacité de revue est limitée, puis étudier les informations du dossier avant toute décision.")
    with right:
        st.subheader("Déclarations SEC Form D")
        st.write("Les déclarations d’offres exemptées fournissent des données structurées sur l’offre et l’émetteur. "
                 "Le projet retient les déclarations initiales éligibles et reconstitue un historique strictement antérieur.")
        st.info("La cible décrit un nouveau dépôt éligible observable à 24 mois. Les opérations hors périmètre et les financements non déclarés restent inobservables.")
    st.caption("Source · archives trimestrielles SEC Form D et rapport académique.")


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
            data_grid(subset.select_dtypes("number").describe().T.reset_index(names="feature").rename(columns={
                "count":"Effectif", "mean":"Moyenne", "std":"Écart-type", "min":"Min.", "max":"Max."}))
            miss = subset[list(CANDIDATES)].isna().mean().sort_values(ascending=False).head(15)
            charts.bars(miss.rename_axis("feature").reset_index(name="Proportion").iloc[::-1],
                        "Proportion","feature","dataset-missing",orientation="h")
    with dictionary:
        dictionary_frame = table("eda","data_dictionary")[["feature","definition","role"]]
        data_grid(dictionary_frame.assign(role=dictionary_frame.role.replace({"reference":"Référence", "target":"Cible", "candidate":"Candidate"})))
    with preview:
        sample = display_sample(subset)
        sample["industry"] = sample.industry.replace(INDUSTRIES)
        sample["entity_type"] = sample.entity_type.replace(ENTITIES)
        sample["offering_amount"] = sample.offering_amount.round(-3)
        sample["amount_sold"] = sample.amount_sold.round(-3)
        data_grid(sample)
        st.caption("Montants affichés arrondis au millier d’USD. Accession, CIK, numéro d’offre et date exacte masqués.")


def eda():
    frame, _ = release()
    variable = st.selectbox("Variable à explorer", ["amount_sold", "offering_amount", "investor_count",
                            "previous_round_count", "days_since_last_round", "company_age"],
                            format_func=lambda k: LABELS.get(k,k))
    dev = frame.loc[frame.filing_year.between(2013,2017) | frame.filing_year.between(2020,2021)]
    dist = dev[variable].dropna()
    limit = dist.quantile(.99)
    fig = px.histogram(dist.loc[dist.le(limit)].rename(variable).to_frame(), x=variable, nbins=36, labels=LABELS)
    fig.update_yaxes(title="Nombre de dépôts")
    charts.draw(fig,"eda-dist")
    st.caption(f"Développement uniquement · affichage jusqu’au 99e percentile ({fr(limit, 2)}).")
    left,right=st.columns([1.2,1])
    hist = table("eda","financial_target_rates").query("feature == 'previous_round_count'").copy()
    hist["Taux de positifs (%)"] = 100 * hist.rate
    with left:
        st.subheader("Historique de financement")
        charts.bars(hist,"group","Taux de positifs (%)","eda-history")
    with right:
        st.write("Le taux observé varie fortement avec le nombre de financements déjà déclarés. Cette association est descriptive. "
                 "Les montants sont asymétriques et certains délais historiques sont structurellement manquants.")
        image("eda","target_by_industry")


def prep():
    pipeline("Contrôles de validité", "Indicateurs de manque", "Imputation sur le train", "Encodage", "Matrice du modèle")
    left, right = st.columns(2)
    with left:
        st.subheader("Règles de préparation")
        st.markdown("**Incohérences.** Marquer les effectifs incompatibles et masquer les ratios invalides.\n\n"
                    "**Valeurs manquantes.** Distinguer une valeur inconnue d’une quantité inapplicable.\n\n"
                    "**Modalités.** Normaliser puis encoder en indicatrices à partir de l’entraînement.\n\n"
                    "**Historique.** Agréger les jours strictement antérieurs.\n\n"
                    "**Échelle.** Utiliser les logarithmes et la standardisation pour les variables retenues du modèle linéaire.")
    with right:
        st.subheader("Avant et après · entraînement")
        d = table("preprocessing","feature_transformations")
        col = st.selectbox("Variable transformée",d.raw_feature.tolist())
        row = d.loc[d.raw_feature.eq(col)].iloc[0]
        charts.bars(pd.DataFrame({"Transformation":["Brute","log(1 + x)"],
                                 "Asymétrie":[row.raw_skew,row.log1p_skew]}),
                    "Transformation","Asymétrie","prep-skew")
        st.caption("Diagnostic archivé. Le pipeline d’arbres conserve les échelles brutes après nettoyage.")
    with st.expander("Contrôles d’incohérence archivés"):
        data_grid(table("preprocessing","cleaning_summary").assign(split=lambda f:f.split.replace(PARTITIONS)))


def protocol(compact=False):
    split = table("final_evaluation","temporal_split").assign(
        Partition=lambda f:f.split.map(PARTITIONS),
        Effectif=lambda f:f.rows,
    )
    fig = px.timeline(split, x_start="first_date", x_end="last_date", y="Partition",
                      color="Partition", hover_data={"Effectif":":,d","last_deadline":True},
                      labels={"last_deadline":"Dernière échéance"}, color_discrete_sequence=charts.PALETTE)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(showlegend=False)
    charts.draw(fig,"protocol",height=280 if compact else 322)
    if not compact:
        data_grid(split[["Partition","first_date","last_date","last_deadline","rows"]])
    st.info("Les purges empêchent qu’un label d’entraînement ou de validation dépende de la période suivante. "
            "Les plis internes valident en 2016 et 2017 après entraînement sur des fenêtres antérieures purgées.")
    st.caption("Test rétrospectif. Les décisions ont été figées en décembre 2026 avant la jointure aux labels individuels du test.")


def compare():
    metric = st.selectbox("Métrique de validation",METRICS,format_func=LABELS.get)
    d = table("advanced_models","model_comparison")
    keep = ["dummy_prior","full_standard","decision_tree_full_balanced","random_forest_full_balanced",
            "xgboost_full_standard","xgboost_full_standard_no_year"]
    common = d.set_index("model").loc[keep].reset_index().assign(label=lambda f:f.model.map(name))
    charts.bars(common,metric,"label","compare-valid",orientation="h")
    st.caption("Même validation 2020–2021 · règles à seuil 0,5 · des configurations distinctes avec et sans année.")
    archived("advanced_models",{"ROC · validation":"global_roc","Précision-rappel · validation":"global_precision_recall"})


def selection():
    options = {"Full":"full","Reduced":"reduced","Sans historique":"no_history","L1":"l1_selected","Top-20":"top_20"}
    selected = st.selectbox("Configuration", list(options))
    key = options[selected]
    if key in RECIPES:
        f=table("feature_selection","selected_features").query("configuration == @key and selected")
        data_grid(f[["group","selected"]],height=240)
    else:
        f=table("preprocessing","feature_configurations").query("configuration == @key and mode == 'tree'")
        status={"used":"Utilisée","dropped":"Retirée","kept":"Conservée","excluded":"Exclue","included":"Incluse"}
        data_grid(f[["feature","status"]].assign(status=lambda x:x.status.replace(status)),height=240)
    st.caption("Les ensembles de sélection définitifs regroupent les colonnes encodées. L1 utilise 39 groupes et Top-20 en utilise 20.")
    perm,l1,shap,stable = st.tabs(["Permutation","Régularisation L1","SHAP","Stabilité"])
    with perm:
        a=table("feature_selection","permutation_summary").groupby("block",as_index=False).ap_loss.mean().nlargest(12,"ap_loss")
        charts.bars(a.iloc[::-1],"ap_loss","block","selection-perm",orientation="h")
    with l1:
        image("feature_selection","l1_path","Une pénalité L1 peut annuler des coefficients encodés.")
    with shap:
        d=table("feature_selection","shap_importance").groupby("group",as_index=False).mean_abs_shap.mean().nlargest(10,"mean_abs_shap")
        charts.bars(d.iloc[::-1],"mean_abs_shap","group","selection-shap",orientation="h")
    with stable:
        d=table("feature_selection","selection_stability").nlargest(12,"l1_selection_frequency")
        charts.bars(d.iloc[::-1],"l1_selection_frequency","group","selection-stability",orientation="h")
    st.caption("Ablation interne archivée · AP 0,4502 sans historique contre 0,5340 pour la recette L1.")


def tuning():
    recipe=st.selectbox("Recette Optuna",RECIPES,format_func=name,key="tuning-recipe")
    t=table("tuning","optuna_trials").query("recipe == @recipe").sort_values("trial")
    a,b=st.columns(2)
    with a:
        st.subheader("Historique des essais")
        charts.lines(t,"trial","average_precision","tuning-trials",markers=True)
    with b:
        st.subheader("Importance fANOVA")
        d=table("tuning","parameter_importance").query("recipe == @recipe").sort_values("fanova_importance")
        charts.bars(d,"fanova_importance","parameter","tuning-fanova",orientation="h")
    d=table("tuning","model_comparison")
    names=[recipe+"_tuned","xgboost_"+recipe]
    x=d[d.model.isin(names)].assign(model=lambda f:f.model.map(name))
    data_grid(x[["model","average_precision","ap_gap","leaves","group_count"]])
    with st.expander("Hyperparamètres retenus"):
        h=table("tuning","best_hyperparameters").query("recipe == @recipe")
        data_grid(h[["n_estimators","max_depth","learning_rate","min_child_weight","subsample",
                     "colsample_bytree","gamma","reg_alpha","reg_lambda"]])
    st.caption("80 essais archivés sur deux recettes. L’écart d’AP entraînement–validation baisse, avec un gain d’AP en validation limité.")


def imbalance():
    choice=st.selectbox("Recette",RECIPES,format_func=name,key="imbalance-recipe")
    metric=st.selectbox("Métrique des plis internes",["average_precision","recall","precision","brier"],format_func=LABELS.get)
    d=table("imbalance","internal_summary").query("recipe == @choice").copy()
    d["Famille"] = d.method.map(METHODS)
    settings = d.experiment.str.split("_", n=1).str[1].fillna("").replace("train_ratio", "ratio d’entraînement")
    d["Configuration"] = (d.Famille + " " + settings.str.replace(".", ",", regex=False)).str.strip()
    charts.bars(d,"Configuration",metric,"imbalance-effect",color="Famille")
    matched=table("imbalance","matched_operating_points")
    matched=matched.loc[matched.model.str.startswith(choice) & matched.match.eq("recall") & matched.target.eq(.7)]
    data_grid(matched.assign(model=lambda x:x.model.map(name))[["model","recall","precision","fp","fn"]])
    st.info("Le rééquilibrage modifie surtout le rappel au seuil 0,5. À rappel comparable, les modèles standards "
            "sont compétitifs. Aucun gain de classement n’a été démontré pour les interventions retenues.")


def calibration():
    _, models=release()
    choice=st.selectbox("Modèle",RECIPES,format_func=name,key="calibration-model")
    a,b=st.columns([1.3,1])
    with a:
        bins=table("calibration","calibration_bins")
        bins=bins.loc[bins.recipe.eq(choice) & bins.period.astype(str).eq("all") & bins.kind.eq("fixed") & bins.requested_bins.eq(10)].copy()
        bins["Calibration"] = bins.method.map(CALIBRATION)
        fig=px.line(bins.sort_values("mean_probability"),x="mean_probability",y="observed_rate",color="Calibration",markers=True,labels=LABELS,color_discrete_sequence=charts.PALETTE)
        fig.add_scatter(x=[0,1],y=[0,1],mode="lines",line=dict(dash="dot",color="#a9bdcf"),name="Calibration parfaite")
        charts.draw(fig,"calibration-reliability")
    with b:
        d=table("calibration","calibration_comparison")
        d=d.loc[d.recipe.eq(choice)&d.period.astype(str).eq("all")]
        data_grid(d.assign(method=d.method.map(CALIBRATION))[["method","brier","log_loss"]])
        st.metric("Seuil F1 officiel", measure(models[choice][1],digits=8))
        st.write("Platt et régression isotone ont été comparés sur la validation. Les probabilités d’origine sont conservées.")
    st.subheader("Simuler un seuil · validation uniquement")
    d=table("calibration","threshold_analysis")
    grid=d.loc[d.model.eq(choice+"_original")].drop_duplicates("threshold").set_index("threshold").sort_index()
    # Use the exact archived operating points nearest to a readable slider grid.
    options=sorted({float(grid.index[grid.index.get_indexer([i/100],method="nearest")[0]]) for i in range(101)})
    selected=st.select_slider("Seuil expérimental",options=options,value=min(options,key=lambda k:abs(k-.5)),format_func=lambda x:fr(x,4),key=f"cut-{choice}")
    row=grid.loc[selected]
    for col,k in zip(st.columns(3),["precision","recall","f1"]):
        col.metric(LABELS[k], measure(row[k],k!="f1",2 if k!="f1" else 4) if k!="precision" or row.precision_defined else "Indéfinie")
    st.caption("Points de décision archivés de 2020–2021. La simulation ne modifie aucun fichier ni seuil officiel.")


def results():
    d=table("final_evaluation","model_comparison").query("rule == 'f1' and model in @RECIPES").copy()
    st.caption("Test réservé · janvier à septembre 2024 · seuils F1 figés")
    data_grid(d.assign(model=d.model.map(name))[["model",*METRICS]])
    left,right=st.columns(2)
    for col,row in zip((left,right),d.itertuples(),strict=True):
        with col:
            st.subheader(name(row.model))
            charts.confusion(row,f"test-confusion-{row.model}")
    c=table("final_evaluation","confidence_intervals").query("rule == 'f1' and model in @RECIPES and metric in @METRICS")
    with st.expander("Intervalles de confiance appariés par CIK"):
        data_grid(c.assign(model=c.model.map(name),metric=c.metric.map(LABELS))[["model","metric","ci_lower","ci_upper","replicates"]])
        pairs=table("final_evaluation","pairwise_comparisons").query("comparison == 'common_0.5' and metric == 'average_precision'")
        data_grid(pairs.assign(model=pairs.model.map(name),reference=pairs.reference.map(name))[["model","reference","difference","ci_lower","ci_upper"]])
    archived("final_evaluation",{"ROC · test":"roc_curves","Précision-rappel · test":"precision_recall_curves"})
    if st.button("Reproduire les métriques 2024",type="primary"):
        with st.spinner("Inférence avec les pipelines figés…"):
            n,pos,metrics,_=reproduce(*release())
        st.success(f"Métriques archivées retrouvées · {fr(n)} dépôts · {fr(pos)} positifs.")
        data_grid(metrics.assign(model=metrics.model.map(name)))


def live():
    frame, models=release()
    cohort=validation_cohort(frame)
    a,b,c=st.columns([1,1,1])
    chosen=a.selectbox("Modèle principal à afficher",RECIPES,format_func=name,key="live-model")
    def random_case():
        st.session_state["live-position"]=secrets.randbelow(len(cohort))+1
        st.session_state["live-case"]="Observation de validation"
        st.session_state.pop("live-result",None)

    case=b.selectbox("Sélection du dépôt",["Cas portable · graine 42","Observation de validation"],key="live-case")
    c.button("Tirer un dépôt de validation",on_click=random_case)
    if case=="Observation de validation":
        position=int(st.number_input("Rang dans la validation (sans identifiant)",1,len(cohort),key="live-position"))-1
    else:
        position=None
    row=validation_row(frame,position)
    cols=["industry","entity_type","offering_amount","amount_sold","investor_count","previous_round_count",
          "previous_reported_funding","days_since_last_round"]
    shown=row[cols].reset_index(drop=True).copy()
    shown["industry"]=shown.industry.replace(INDUSTRIES)
    shown["entity_type"]=shown.entity_type.replace(ENTITIES)
    data_grid(shown)
    st.caption("Observation réelle de validation · identifiants, date exacte et cible masqués. "
               "L’historique provient du pipeline de données à date.")
    if st.button("Calculer les deux prédictions",type="primary"):
        st.session_state["live-result"]=(position,probabilities(models,row))
    stored=st.session_state.get("live-result")
    if stored is not None and stored[0]==position:
        st.session_state["explained-selection"]=(position,chosen)
        a,b=st.columns(2)
        for col,key in zip((a,b),(chosen,next(k for k in models if k!=chosen)),strict=True):
            p,cut=stored[1][key]
            col.metric(name(key),measure(p,True,4))
            col.write(f"Décision au seuil {measure(cut,digits=8)} · **{'positive' if p>=cut else 'négative'}**")
    st.caption("Les ratios et l’historique nécessitent des données antérieures fiables. La démonstration utilise des dépôts existants.")


def shap_page():
    frame, models=release()
    saved=st.session_state.get("explained-selection")
    if saved is not None:
        use=st.checkbox("Expliquer le dernier dépôt prédit",value=True)
    else:
        use=False
    pos,initial=saved if use else (None,RECIPES[0])
    key=st.selectbox("Modèle expliqué",RECIPES,index=RECIPES.index(initial),format_func=name)
    row=validation_row(frame,pos)
    base,margin,p,groups,blocks=explain(models[key][0],row)
    for col,(label,value) in zip(st.columns(3),[
        ("Référence · log-odds",fr(base,5)),("Marge reconstruite",fr(margin,5)),("Probabilité · reconstruction vérifiée",measure(p,True,4)),
    ]):
        col.metric(label,value)
    charts.waterfall(base,margin,groups,"shap-local")
    left,right=st.columns(2)
    for col,title,part in [(left,"Contributions positives",groups[groups.gt(0)].nlargest(5)),
                           (right,"Contributions négatives",groups[groups.lt(0)].nsmallest(5))]:
        with col:
            st.subheader(title)
            data_grid(part.rename_axis("feature").reset_index(name="Contribution (log-odds)"))
    st.caption("TreeSHAP s’additionne sur la marge en log-odds. La sigmoïde transforme la somme en probabilité. "
               "Les contributions décrivent le modèle et n’identifient aucun effet causal.")
    t1,t2,t3=st.tabs(["Blocs du dépôt","Importance globale · validation","Figures archivées"])
    with t1:
        d=blocks.rename_axis("Bloc").reset_index(name="Contribution (log-odds)")
        d["Bloc"]=d.Bloc.replace(BLOCK_LABELS)
        charts.bars(d,"Contribution (log-odds)","Bloc","shap-local-blocks",orientation="h")
    with t2:
        g=table("explainability","grouped_shap_importance").query("recipe == @key and is_source_group").nlargest(12,"mean_abs")
        charts.bars(g.iloc[::-1],"mean_abs","feature","shap-global",orientation="h")
        blocks_global=table("explainability","financial_block_importance").query("recipe == @key").copy()
        blocks_global["feature"]=blocks_global.feature.replace(BLOCK_LABELS)
        data_grid(blocks_global[["feature","normalized_share"]])
    with t3:
        image("explainability","historical_dependence","Dépendances SHAP archivées sur la validation.")
        image("final_evaluation","shap_stability","Stabilité des blocs entre validation et test.")


def funding():
    d=table("final_evaluation","capacity_curves").query("period == 'test' and model in @RECIPES").copy()
    d["label"]=d.model.map(name)
    metric=st.selectbox("Mesure du classement",["lift","precision_at_k","recall_at_k"],format_func=LABELS.get)
    fig=px.line(d,x="budget",y=metric,color="label",labels=LABELS,color_discrete_sequence=charts.PALETTE)
    fig.update_xaxes(tickformat=".0%")
    if metric=="lift":
        fig.add_hline(y=1,line_dash="dot",line_color="#99aac0")
    else:
        fig.update_yaxes(tickformat=".0%")
    charts.draw(fig,"funding-capacity")
    lift=table("final_evaluation","lift_analysis").query("period == 'test' and model == 'l1_selected' and budget <= .1").copy()
    lift["budget"]=lift.budget.map(lambda x:measure(x,True,0))
    data_grid(lift[["budget","filings","unique_issuers","detected","precision_at_k","recall_at_k","lift"]])
    st.success("Au premier décile, 701 dossiers de 562 émetteurs contiennent 455 dépôts positifs, soit 33,80 % des positifs du test.")
    st.write("Le score aide à prioriser une revue. La calibration de L1 surestime la fréquence observée et le rappel baisse sans historique. "
             "Le périmètre SEC couvre une partie des financements. La rentabilité, les coûts réels et une file prospective restent à évaluer.")

