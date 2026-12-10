"""FundSignal analyst workflows."""
import hashlib
import secrets

import pandas as pd
import plotly.express as px
import streamlit as st

from research.data_preparation.build_ml_dataset import NUM
from dashboard import batch, charts
from dashboard.analyses import PRIMARY, COMPARISON, contributions, csv_bytes, delete, record, save, saved, summary
from dashboard.components import fr, measure
from dashboard.data_loader import filter_filings, release
from dashboard.export import report
from dashboard.features import KNOWN, NO_HISTORY, UNKNOWN, build
from dashboard.labels import categories, display, field
from dashboard.model_loader import BLOCK_LABELS
from dashboard.model_details import factors as shap_factors, quality
from dashboard.presentation import THRESHOLD, date_fr, display_frame, money, percentage
from research.data_preparation.preprocessing import CATEGORICAL
from quick_start import WINDOWS

NAV = ("Tableau de bord", "Nouvelle analyse", "Recherche de financements",
       "Jeu de données", "Analyse groupée", "Historique des analyses")
MODELS = {PRIMARY: "XGBoost L1", COMPARISON: "XGBoost Top-20"}


def navigate(page):
    st.session_state["navigation"] = page


def open_item(item):
    st.session_state["analysis"] = item
    navigate(NAV[1])


def new_item():
    for key in ("analysis", "manual_draft", "archived_preview", "analysis_mode", "sec_lookup",
                "sec_lookup_requested", "sec_selected", "sec_candidates", "sec_anchor", "sec_searched", "sec_messages",
                "discovery-detail"):
        st.session_state.pop(key, None)
    st.session_state["form_version"] = secrets.token_hex(4)
    navigate(NAV[1])


def grid(frame, **kwargs):
    if "column_config" in kwargs:
        kwargs["column_config"] = {key: value for key, value in kwargs["column_config"].items() if key not in SCORE_COLUMNS}
    st.dataframe(display_frame(frame), hide_index=True, width="stretch", **kwargs)


def localized_summary(items):
    view = summary(items)
    if not view.empty:
        view["Secteur"] = view["Secteur"].map(lambda value: display(value, "industry"))
        view["Source"] = view["Source"].replace({"Dataset": "Jeu de données"})
    return view


SCORE_COLUMNS = {key: st.column_config.NumberColumn(format="percent") for key in ("Score L1", "Score Top-20")}


def overview():
    items = saved()
    view = localized_summary(items)
    cols = st.columns(4)
    identifiers = {((item.get("inputs") or {}).get("accession_number") or
                    (item["reference"].casefold() if item["reference"] != "Financement sans référence" else item["id"]),
                    item["filing_date"], item["features"]["amount_sold"]) for item in items}
    for col, label, value in zip(cols, ("Analyses enregistrées", "Financements distincts", "Score L1 moyen",
                                        "Décisions L1 positives"),
                                 (fr(len(items)), fr(len(identifiers)),
                                  measure(view["Score L1"].mean(), True, 2) if items else "—",
                                  fr((view["Décision L1"] == "Positive").sum()) if items else "0"), strict=True):
        col.metric(label, value)
    actions = st.columns(3)
    actions[0].button("Nouvelle analyse", type="primary", on_click=new_item)
    actions[1].button("Rechercher un financement", on_click=navigate, args=(NAV[2],))
    actions[2].button("Importer un fichier CSV", on_click=navigate, args=(NAV[4],))
    st.subheader("Dernières analyses")
    if not items:
        st.info("Votre historique est vide. Enregistrez une première analyse pour suivre vos dossiers ici.")
        return
    grid(view.head(8), column_config=SCORE_COLUMNS)
    left, right = st.columns(2)
    with left:
        st.subheader("Activité par jour")
        daily = view.groupby(view["Date d’analyse (UTC)"].str[:10]).size().rename("Analyses").reset_index()
        charts.draw(px.bar(daily, x="Date d’analyse (UTC)", y="Analyses"), "activity", 280)
    with right:
        if len(items) >= 3:
            st.subheader("Distribution des scores L1")
            figure = px.histogram(view, x="Score L1", nbins=12, range_x=[0, 1])
            figure.update_xaxes(tickformat=".0%")
            figure.update_yaxes(title="Analyses")
            charts.draw(figure, "distribution", 280)


def result(item, models):
    from dashboard.tracking_ui import display_horizon

    values = item["features"]
    st.subheader(item["reference"])
    source = "Jeu de données" if item["source"] == "Dataset" else item["source"]
    st.caption(f"{display(values['industry'], 'industry')} · Dépôt du {date_fr(item['filing_date'])} · "
               f"{money(values['amount_sold'])} vendus · {source}")
    if accession := (item.get("inputs") or {}).get("accession_number"):
        st.caption(f"Accession du dépôt de référence · {accession}")
    st.write("Estimation d’un nouveau dépôt éligible observable dans SEC Form D à 24 mois.")
    a, b, c = st.columns(3)
    for col, key in zip((a, b), MODELS, strict=True):
        value, threshold = item["scores"][key]
        col.metric(MODELS[key], percentage(value))
        decision = "positive" if value >= threshold else "négative"
        col.caption(f"Décision {decision} · {THRESHOLD} : {percentage(threshold)}")
    c.metric("Écart L1 − Top-20", f"{fr(100 * (item['scores'][PRIMARY][0] - item['scores'][COMPARISON][0]), 2)} pts")
    st.caption("Un score inférieur à 50 % peut donner une décision positive si le seuil du modèle, choisi sur validation pour maximiser le F1, est inférieur au score.")
    st.caption("La décision utilise les valeurs avant arrondi.")
    st.caption("Scores non recalibrés. Les résultats historiques ne garantissent pas la qualité d’une estimation récente.")
    display_horizon(item)
    if item["source"] == "Dataset":
        st.info("Analyse rétrospective · " + cohort(item["filing_date"]))
        if cik := (item.get("inputs") or {}).get("cik"):
            frame, _ = release()
            history = frame.loc[frame.cik.eq(cik) & frame.filing_date.le(pd.Timestamp(item["filing_date"])),
                                ["filing_date", "file_number", "amount_sold"]]
            with st.expander("Historique des financements de l’émetteur"):
                grid(history.sort_values("filing_date").rename(columns={"filing_date": "Date", "file_number": "Dossier",
                                                                        "amount_sold": "Vendu (USD)"}))
                st.caption("Dépôts disponibles dans le jeu publié jusqu’à la date de référence.")
    if item["source"] == "SEC":
        from dashboard.sec_ui import company_timeline

        inputs = item["inputs"]
        if inputs.get("timeline"):
            with st.expander("Historique des financements de l’émetteur"):
                company_timeline(inputs["timeline"], "result-sec-timeline", item["filing_date"])
        with st.expander("Provenance SEC et corrections"):
            grid(pd.DataFrame(item["inputs"]["provenance"]), column_config={"Source": st.column_config.LinkColumn()})
    missing = [field(key) for key, value in values.items() if value is None]
    with st.expander(f"Données et complétude · {len(values) - len(missing)}/{len(values)} variables disponibles"):
        st.caption("Indicateur descriptif de disponibilité. Certaines valeurs absentes sont non applicables.")
        st.write("Champs absents ou non applicables : " + (", ".join(missing) or "aucun"))
        for warning in item["warnings"]:
            st.warning(warning)
    if st.session_state.get("explanation_id") != item["id"] or not isinstance(st.session_state.get("explanation"), dict):
        st.session_state["explanation"] = {key: contributions(item, models, key) for key in MODELS}
        st.session_state["explanation_id"] = item["id"]
    explained = st.session_state.explanation
    st.subheader("Facteurs de la décision")
    selected = st.radio("Modèle expliqué", list(MODELS), format_func=MODELS.get, horizontal=True)
    base, margin, groups, blocks = explained[selected]
    st.caption(f"TreeSHAP · marge de référence {fr(base, 4)} · marge reconstruite {fr(margin, 4)}. "
               "La sigmoïde de cette marge retrouve le score. Les log-odds ne sont pas des points de probabilité. SHAP ne démontre pas de causalité.")
    factors, families, treatments = st.tabs(["Contributions individuelles", "Familles financières", "Traitement des variables"])
    with factors:
        charts.waterfall(base, margin, groups.rename(index=field), "signal-waterfall")
        details = shap_factors(item, groups, models[selected][0])
        for sense, verb in (("Hausse", "augmente"), ("Baisse", "diminue")):
            example = details.loc[details.Sens.eq(sense)]
            if not example.empty:
                first = example.iloc[0]
                st.text(f"{first['Facteur']} ({first['Valeur']}) {verb} le plus la marge parmi les contributions de ce dossier.")
        grid(details)
    with families:
        grid(pd.DataFrame({"Famille": [BLOCK_LABELS.get(key, key) for key in blocks.index],
                           "Contribution (log-odds)": blocks.values}))
    with treatments:
        grid(quality(item, models[selected][0]))
    actions = st.columns(4)
    if actions[0].button("Enregistrer l’analyse", type="primary"):
        save([item])
        if checked := st.session_state.get(f"outcome-{item['id']}"):
            from dashboard.tracking import save_checks

            save_checks({item["id"]: checked})
        st.success("Analyse enregistrée localement.")
    pdf_key = f"pdf-{item['id']}"
    if st.session_state.get("pdf_id") != pdf_key:
        st.session_state.update(pdf_id=pdf_key, pdf_bytes=report(item, explained, models=models))
    pdf = st.session_state.pdf_bytes
    actions[1].download_button("Exporter le rapport PDF", pdf, "fundsignal-analyse.pdf", "application/pdf")
    if item["source"] == "Manuelle" and actions[2].button("Modifier les informations"):
        st.session_state["manual_draft"] = item["inputs"]
        st.session_state.pop("analysis", None)
        st.session_state["form_version"] = secrets.token_hex(4)
        st.rerun()
    actions[3].button("Nouvelle analyse", on_click=new_item)


def analysis_page():
    from_discovery = st.session_state.get("discovery-detail")
    if from_discovery:
        st.button("Retour aux résultats de recherche", on_click=navigate, args=(NAV[2],))
    if st.session_state.get("analysis"):
        try:
            manual()
        except (LookupError, TypeError, ValueError, OSError) as error:
            if not from_discovery:
                raise
            st.error(f"Impossible d’afficher l’analyse du dépôt sélectionné. {error}")
        return
    mode = st.radio("Mode d’analyse", ("Analyse manuelle", "Analyse automatique"),
                    horizontal=True, key="analysis_mode")
    if mode == "Analyse automatique":
        from dashboard.sec_ui import automatic

        automatic()
    else:
        manual()


def manual():
    frame, models = release()
    if item := st.session_state.get("analysis"):
        result(item, models)
        return
    if preview := st.session_state.get("archived_preview"):
        archived_preview(frame, models, preview)
        return
    options = categories(frame)
    draft = st.session_state.get("manual_draft", {})
    old = draft.get("values", {})
    prefix = st.session_state.get("form_version", "initial")
    values = {}

    def key(name):
        return f"manual-{prefix}-{name}"

    def text(name, label, help_text=None):
        values[name] = st.text_input(label, value=str(old.get(name) or ""), help=help_text, key=key(name))

    def numeric(name, label=None, *, integer=False):
        value = old.get(name)
        values[name] = st.number_input(label or field(name), min_value=0 if integer else 0.0,
                                       step=1 if integer else 1.0, value=value,
                                       format="%d" if integer else "%.2f", key=key(name),
                                       placeholder="Non renseigné")

    def flag(name, label):
        current = old.get(name)
        values[name] = st.selectbox(label, [None, 0, 1], index=[None, 0, 1].index(current),
                                    format_func={None: "Non renseigné", 0: "Non", 1: "Oui"}.get, key=key(name))

    st.subheader("Entreprise")
    text("reference", "Nom ou référence")
    panels = st.columns(2)
    labels = ("Secteur d’activité", "Forme juridique", "Pays ou État (code SEC)",
              "Juridiction de constitution (code SEC)", "Catégorie d’ancienneté déclarée", "Tranche de chiffre d’affaires")
    for i, (name, label) in enumerate(zip(CATEGORICAL, labels, strict=True)):
        choices = [None, *options[name]]
        values[name] = panels[i % 2].selectbox(label, choices, index=choices.index(old.get(name)),
                                             format_func=lambda value, n=name: display(value, n), key=key(name))
    numeric("incorporation_year", "Année de création, si connue", integer=True)
    st.subheader("Financement déclaré")
    dates = st.columns(2)
    for col, name, label in zip(dates, ("filing_date", "sale_date"), ("Date du dépôt", "Date de première vente"), strict=True):
        chosen = col.date_input(label, value=pd.Timestamp(old[name]).date() if old.get(name) else None, format="DD/MM/YYYY",
                                min_value=pd.Timestamp("1900-01-01").date(), max_value=pd.Timestamp("2100-12-31").date(),
                                key=key(name))
        values[name] = chosen.isoformat() if chosen else None
    panels = st.columns(2)
    for i, (name, label) in enumerate((
        ("amount_sold", "Montant vendu (USD)"), ("offering_amount", "Montant total offert (USD)"),
        ("amount_remaining", "Montant restant à vendre déclaré (USD)"), ("minimum_investment", "Minimum par investisseur (USD)"),
        ("investor_count", "Nombre d’investisseurs"),
    )):
        with panels[i % 2]:
            numeric(name, label, integer=name == "investor_count")
    values["offering_unavailable"] = st.checkbox("Montant offert indisponible ou indéfini",
                                                value=bool(old.get("offering_unavailable")), key=key("offering_unavailable"))
    flag("offering_over_one_year", "Durée prévue supérieure à un an")
    st.caption("Une valeur vide reste inconnue. Le montant restant correspond à celui déclaré sur le formulaire.")
    st.subheader("Historique financier")
    statuses = [UNKNOWN, NO_HISTORY, KNOWN]
    values["history_status"] = st.radio("Périmètre observé", statuses, index=statuses.index(old.get("history_status", UNKNOWN)),
                                        key=key("history_status"))
    history = []
    if values["history_status"] == KNOWN:
        st.caption("Saisissez les offres distinctes déjà observées, avec la date de dépôt et le montant vendu initialement déclaré.")
        past = pd.DataFrame(draft.get("history", []), columns=["date", "amount", "reference"])
        past["date"] = pd.to_datetime(past["date"]).dt.date
        past["amount"] = past["amount"].astype(float)
        past["reference"] = past["reference"].astype("string")
        edited = st.data_editor(past, num_rows="dynamic", hide_index=True, key=key("history"),
                                column_config={"date": st.column_config.DateColumn("Date du dépôt"),
                                               "amount": st.column_config.NumberColumn("Vendu (USD)", min_value=0.0),
                                               "reference": "Référence de l’offre"})
        history = [{**entry, "date": str(entry["date"]) if pd.notna(entry["date"]) else None,
                    "amount": float(entry["amount"]) if pd.notna(entry["amount"]) else None,
                    "reference": str(entry["reference"]) if pd.notna(entry["reference"]) else None}
                   for entry in edited.to_dict("records")]
    elif values["history_status"] == UNKNOWN:
        st.warning("Un historique inconnu ou incomplet empêche le calcul. Confirmez le périmètre observé avant de poursuivre.")
    with st.expander("Informations complémentaires et types de titres"):
        left, right = st.columns(2)
        for i, name in enumerate(tuple(NUM.values())[5:]):
            with (left, right)[i % 2]:
                numeric(name, integer=name.endswith("_count"))
        for i, (name, label) in enumerate((
            ("has_nonaccredited_investors", "Investisseurs non accrédités déclarés"), ("includes_debt", "Dette incluse"),
            ("includes_options", "Options incluses"), ("includes_acquirable_securities", "Titres pouvant être acquis"),
            ("includes_other_securities", "Autres titres inclus"),
        )):
            with (left, right)[i % 2]:
                flag(name, label)
    values["eligible"] = st.checkbox(
        "Je confirme un dépôt initial distinct, en fonds propres, hors fonds d’investissement et hors regroupement d’entreprises. "
        "Aucune autre offre éligible du même émetteur n’a été déposée à cette date.",
        value=bool(old.get("eligible")), key=key("eligible"),
    )
    if st.button("Analyser le financement", type="primary", disabled=values["history_status"] == UNKNOWN):
        try:
            row, warnings = build(values, history, options)
            item = record(row, values["reference"], values["filing_date"], "Manuelle", models,
                          inputs={"values": values, "history": history}, warnings=warnings)
            st.session_state["analysis"] = item
            st.rerun()
        except ValueError as error:
            st.error(str(error))


def cohort(filing_date):
    names = ("entraînement", "période de purge", "validation", "période de purge", "test historique")
    for (start, end, _), name in zip(WINDOWS, names, strict=True):
        if start <= filing_date[:10] < end:
            return name
    return "hors fenêtres d’évaluation"


def archived_preview(frame, models, accession):
    from dashboard.tracking_ui import horizon_caption

    row = frame.loc[frame.accession_number.eq(accession)]
    if row.empty:
        st.error("Impossible d’ouvrir la fiche. Le dépôt sélectionné est absent du jeu de données publié.")
        return
    source = row.iloc[0]
    st.subheader(f"Dépôt {source.file_number}")
    st.caption(f"CIK {source.cik} · {date_fr(source.filing_date)} · {cohort(str(source.filing_date))}")
    horizon_caption(source.filing_date)
    columns = ["industry", "entity_type", "offering_amount", "amount_sold", "investor_count", "previous_round_count"]
    details = row[columns].copy()
    for key in ("industry", "entity_type"):
        details[key] = details[key].map(lambda value: display(value, key))
    grid(details.rename(columns=field))
    st.caption("Caractéristiques d’origine du dépôt et historique disponible à la date du dépôt.")
    if st.button("Analyser ce financement", type="primary"):
        st.session_state["analysis"] = record(row, f"Dépôt {source.file_number} · CIK {source.cik}",
                                              source.filing_date, "Dataset", models,
                                              inputs={"accession_number": accession, "cik": source.cik})
        st.rerun()
    st.button("Retour à la recherche", on_click=navigate, args=(NAV[2],))


def search():
    frame, _ = release()
    from dashboard.discovery_ui import recent_page, restore_search

    restore_search()
    mode = st.radio("Mode de recherche", ("Recherche par dépôt", "Financements récents"), horizontal=True, key="discovery-mode")
    if mode == "Financements récents":
        recent_page(frame, release()[1])
        return
    options = categories(frame)
    first, second, third = st.columns(3)
    id_filters = {key: col.text_input(label).strip() for key, label, col in
                  (("cik", "CIK de l’émetteur", first), ("file_number", "Numéro de dossier", second),
                   ("accession_number", "Identifiant de déclaration", third))}
    years = first.slider("Année du dépôt", int(frame.filing_year.min()), int(frame.filing_year.max()),
                         (int(frame.filing_year.min()), int(frame.filing_year.max())))
    industries = second.multiselect("Secteur", options["industry"], format_func=lambda v: display(v, "industry"))
    entities = third.multiselect("Forme juridique", options["entity_type"], format_func=lambda v: display(v, "entity_type"))
    history = first.selectbox("Historique observable", [None, True, False],
                              format_func={None: "Tous", True: "Avec antécédents", False: "Sans antécédents"}.get)
    minimum = second.number_input("Montant vendu minimum (USD)", min_value=0.0, value=None, placeholder="Aucun")
    maximum = third.number_input("Montant vendu maximum (USD)", min_value=0.0, value=None, placeholder="Aucun")
    rows = filter_filings(frame, years, industries, entities, history)
    for key, value in id_filters.items():
        if value:
            series = rows[key]
            if key == "cik" and value.isdecimal():
                series, value = series.str.lstrip("0"), value.lstrip("0")
            rows = rows.loc[series.str.casefold().eq(value.casefold())]
    if minimum is not None:
        rows = rows.loc[rows.amount_sold.ge(minimum)]
    if maximum is not None:
        rows = rows.loc[rows.amount_sold.le(maximum)]
    st.caption(f"{fr(len(rows))} dépôts · recherche dans le jeu de données publié")
    if rows.empty:
        st.info("Aucun financement ne correspond aux filtres.")
        return
    order = st.selectbox("Tri global", ["Dépôts récents", "Montants décroissants", "Dépôts anciens"])
    rows = rows.sort_values("amount_sold" if order == "Montants décroissants" else "filing_date",
                            ascending=order == "Dépôts anciens", kind="stable")
    size = 25
    page_number = st.number_input("Page", min_value=1, max_value=(len(rows) + size - 1) // size, value=1)
    subset = rows.iloc[(page_number - 1) * size:page_number * size]
    view = subset[["filing_date", "cik", "file_number", "accession_number", "industry", "entity_type",
                   "amount_sold", "previous_round_count"]].copy()
    for key in ("industry", "entity_type"):
        view[key] = view[key].map(lambda value: display(value, key))
    grid(view.rename(columns={"filing_date": "Date", "cik": "CIK", "file_number": "Dossier",
                              "accession_number": "Déclaration", "industry": "Secteur", "entity_type": "Forme",
                              "amount_sold": "Vendu (USD)", "previous_round_count": "Antécédents"}))
    chosen = st.selectbox("Financement à ouvrir", subset.accession_number.tolist(),
                          format_func=lambda v: f"{v} · dossier {subset.set_index('accession_number').at[v, 'file_number']}")
    current = subset.loc[subset.accession_number.eq(chosen)].iloc[0]
    if st.button("Ouvrir la fiche préremplie", type="primary"):
        new_item()
        st.session_state["archived_preview"] = chosen
        st.rerun()
    timeline = frame.loc[frame.cik.eq(current.cik), ["filing_date", "file_number", "amount_sold"]]
    if len(timeline) > 1:
        with st.expander(f"Chronologie du CIK {current.cik}"):
            timeline = timeline.assign(Période=timeline.filing_date.map(
                lambda d: "Antérieur" if d < current.filing_date else "Dépôt analysé" if d == current.filing_date else "Postérieur"))
            grid(timeline.rename(columns={"filing_date": "Date", "file_number": "Dossier", "amount_sold": "Vendu (USD)"}))
            st.caption("La chronologie est informative. Le modèle reçoit uniquement les caractéristiques archivées du dépôt sélectionné.")


def grouped():
    frame, models = release()
    mode = st.radio("Format", ["Variables du dataset", "Déclaration simplifiée"], horizontal=True)
    prepared = mode == "Variables du dataset"
    columns = batch.PREPARED if prepared else batch.SIMPLE
    required = set(batch.PREPARED if prepared else batch.SIMPLE_REQUIRED)
    downloads = st.columns(2)
    downloads[0].download_button("Télécharger le modèle CSV", csv_bytes(pd.DataFrame(columns=["reference", *columns])),
                                 "fundsignal-modele.csv", "text/csv")
    special = {"reference": "Référence de dossier facultative", "filing_date": "Date du dépôt, AAAA-MM-JJ",
               "sale_date": "Date de première vente, AAAA-MM-JJ", "eligible": "1 pour confirmer le périmètre et une offre unique le jour du dépôt",
               "history_status": NO_HISTORY, "offering_unavailable": "1 si le montant offert est indisponible",
               "incorporation_year": "Année de création si connue"}
    glossary = pd.DataFrame([{"Colonne": key, "Définition": special.get(key) or field(key),
                              "Colonne requise": "Oui" if key in required else "Non"}
                             for key in ("reference", *columns)])
    downloads[1].download_button("Télécharger le dictionnaire", csv_bytes(glossary), "fundsignal-champs.csv", "text/csv")
    st.caption("CSV UTF-8 séparé par des virgules · 5 000 lignes maximum · 10 Mio maximum. "
               "Les modalités catégorielles suivent les codes du dataset. Les cellules vides représentent les valeurs absentes.")
    if not prepared:
        st.info("Le format simplifié est réservé aux dépôts sans antécédent observé. "
                "Les historiques connus se saisissent dans Nouvelle analyse ou s’importent sous forme de variables préparées.")
    else:
        st.caption("Importez des variables déjà construites à la date du dépôt. La validation ne peut pas vérifier leur provenance.")
    uploaded = st.file_uploader("Déclarations à analyser", type="csv", max_upload_size=10)
    if uploaded is None:
        return
    content = uploaded.getvalue()
    identity = (prepared, hashlib.sha256(content).hexdigest())
    if st.session_state.get("batch_identity") != identity:
        try:
            valid, errors = batch.parse(content, prepared, categories(frame))
        except ValueError as error:
            st.error(str(error))
            return
        st.session_state.update(batch_identity=identity, batch_valid=valid, batch_errors=errors, batch_items=[])
    valid, errors = st.session_state.batch_valid, st.session_state.batch_errors
    st.write(f"{fr(len(valid))} lignes valides · {fr(len(errors))} lignes à corriger")
    if errors:
        with st.expander("Lignes invalides", expanded=True):
            grid(pd.DataFrame(errors))
    if not valid:
        return
    with st.expander("Aperçu des lignes valides", expanded=not st.session_state.batch_items):
        grid(pd.DataFrame([{"Référence": reference, "Dépôt": date, "Vendu (USD)": row.amount_sold.iloc[0]}
                           for row, reference, date, _ in valid[:20]]))
    if st.button("Calculer les scores", type="primary"):
        with st.spinner("Calcul des deux modèles…"):
            st.session_state["batch_items"] = batch.score(valid, models)
    items = st.session_state.batch_items
    if not items:
        return
    items = sorted(items, key=lambda item: item["scores"][PRIMARY][0], reverse=True)
    view = localized_summary(items)
    view.insert(0, "Rang", range(1, len(items) + 1))
    view["Statut de validation"] = ["Valide avec avertissement" if item["warnings"] else "Valide" for item in items]
    controls = st.columns(3)
    bounds = controls[0].slider("Score L1 (%)", 0, 100, (0, 100))
    industries = controls[1].multiselect("Secteurs", sorted(view["Secteur"].unique()))
    decision = controls[2].selectbox("Décision L1", ["Toutes", "Positive", "Négative"])
    filtered = view.loc[view["Score L1"].between(bounds[0]/100, bounds[1]/100)]
    if industries:
        filtered = filtered.loc[filtered["Secteur"].isin(industries)]
    if decision != "Toutes":
        filtered = filtered.loc[filtered["Décision L1"].eq(decision)]
    grid(filtered, column_config=SCORE_COLUMNS)
    st.download_button("Exporter les résultats affichés", csv_bytes(filtered), "fundsignal-resultats.csv", "text/csv")
    ranks = filtered["Rang"].tolist()
    if not ranks:
        return
    selection = st.multiselect("Analyses à enregistrer", ranks,
                               format_func=lambda rank: f"{rank} · {items[rank-1]['reference']}")
    if st.button("Enregistrer la sélection", disabled=not selection):
        save([items[rank-1] for rank in selection])
        st.success(f"{len(selection)} analyses ajoutées à l’historique.")
    selected = st.selectbox("Analyse à ouvrir", ranks, format_func=lambda rank: f"{rank} · {items[rank-1]['reference']}")
    st.button("Ouvrir la fiche et calculer SHAP", on_click=open_item, args=(items[selected-1],))


def history_page():
    from dashboard.tracking_ui import history_controls

    items = saved()
    if not items:
        st.info("Aucune analyse enregistrée. Les analyses sauvegardées sont conservées sur cet appareil.")
        st.button("Nouvelle analyse", on_click=new_item)
        return
    with st.expander("Suivi des prédictions"):
        history_controls(items)
    controls = st.columns(3)
    query = controls[0].text_input("Rechercher par référence").strip().casefold()
    sources = controls[1].multiselect("Sources", sorted({"Jeu de données" if item["source"] == "Dataset" else item["source"] for item in items}))
    decision = controls[2].selectbox("Décision L1", ["Toutes", "Positive", "Négative"])
    view = localized_summary(items)
    mask = view["Référence"].str.casefold().str.contains(query, regex=False)
    if sources:
        mask &= view["Source"].isin(sources)
    if decision != "Toutes":
        mask &= view["Décision L1"].eq(decision)
    filtered = view.loc[mask]
    grid(filtered, column_config=SCORE_COLUMNS)
    if not filtered.empty:
        st.download_button("Exporter l’historique filtré", csv_bytes(filtered), "fundsignal-historique.csv", "text/csv")
        lookup = {items[index]["id"]: items[index] for index in filtered.index}

        def display_item(identifier):
            item = lookup[identifier]
            return f"{item['reference']} · {item['filing_date']} · {identifier[:8]}"

        selected = st.selectbox("Analyse enregistrée", list(lookup), format_func=display_item)
        st.button("Rouvrir la fiche", on_click=open_item, args=(lookup[selected],))
        selected_ids = st.multiselect("Comparer les scores", list(lookup), format_func=display_item)
        if selected_ids:
            comparison = localized_summary([lookup[key] for key in selected_ids])
            comparison["Analyse"] = [display_item(key) for key in selected_ids]
            figure = px.bar(comparison, x=["Score L1", "Score Top-20"], y="Analyse", barmode="group",
                            orientation="h", labels={"value": "Score", "variable": "Modèle"})
            figure.update_xaxes(tickformat=".0%")
            charts.draw(figure, "history-comparison")
        with st.expander("Supprimer l’analyse sélectionnée"):
            confirmed = st.checkbox("Confirmer la suppression de cette analyse", key=f"delete-{selected}")
            if st.button("Supprimer cette analyse", disabled=not confirmed):
                delete(selected)
                st.rerun()
    with st.expander("Vider l’historique"):
        confirm_all = st.text_input("Saisissez EFFACER pour confirmer")
        if st.button("Supprimer toutes les analyses", disabled=confirm_all != "EFFACER"):
            delete()
            st.rerun()
