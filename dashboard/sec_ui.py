"""SEC-assisted analysis and operational dataset views."""
from collections import Counter
from itertools import groupby
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard import charts, pages
from dashboard.analyses import DATABASE, csv_bytes, database, record
from dashboard.data_loader import release
from dashboard.features import MANUAL_FIELDS
from dashboard.labels import display, field
from dashboard.presentation import INDEFINITE, UNAVAILABLE, UNOBSERVED, cell, date_fr, display_frame, money, time_fr
from dashboard.sec_analysis import provenance, reconstruct
from dashboard.sec_client import Client, SecError, accession, cik
from dashboard.sec_codex import verified_hints
from dashboard.sec_forms import AMENDMENT, DUPLICATE, EXCLUDED, INITIAL, REVIEW, classify
from dashboard.sec_names import index_names, name_coverage, names_schema
from dashboard.sec_store import (history_coverage, import_archives, last_sync, local_search,
                                 rank, read, schema, synchronize)
from research.data_preparation.preprocessing import CATEGORICAL, CANDIDATES
from quick_start import ROOT

STATUS_OPTIONS = ["Tous", "Offres éligibles", AMENDMENT, EXCLUDED, REVIEW, DUPLICATE]
UNCOMPUTED = "Cible non calculée dans l’index"


def status_filter(values, selected):
    if selected == "Tous":
        return pd.Series(True, index=values.index)
    if selected == "Offres éligibles":
        return values.isin([INITIAL, "Offre éligible"])
    return values.eq(selected)


def target_status(dates, targets):
    observed_end = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    mature = (pd.to_datetime(dates) + pd.DateOffset(months=24)).le(observed_end)
    return pd.Series(UNOBSERVED, index=targets.index).mask(mature, UNCOMPUTED).mask(targets.notna(), "Connue")


def company_timeline(timeline, key, reference=None):
    if not timeline:
        return
    data = pd.DataFrame(timeline)
    initial = data.loc[data.status.isin([INITIAL, "Offre éligible"])]
    cards = st.columns(3)
    cards[0].metric("Offres éligibles distinctes", str(len(initial)))
    cards[1].metric("Vendu déclaré · offres éligibles", money(initial.sold.sum(min_count=1), compact=True))
    cards[2].metric("Dernier dépôt éligible", date_fr(initial.date.max()))
    days = pd.to_datetime(initial.date).sort_values().diff().dt.days.dropna()
    if len(days):
        st.caption(f"Intervalle médian entre dépôts éligibles : {days.median():g} jours.")
    if reference:
        st.caption(f"Chronologie disponible jusqu’au {date_fr(reference)} pour cette analyse.")
    data["Date du dépôt"] = pd.to_datetime(data.date)
    data["Date et montant déclarés"] = [f"{date_fr(day)} · {money(amount)}" for day, amount in zip(data.date, data.sold, strict=True)]
    figure = px.scatter(data, x="Date du dépôt", y="sold", color="status", symbol="origin",
                        hover_name="Date et montant déclarés", hover_data={"sale": False, "sold": False},
                        color_discrete_map={"Offre éligible": "#082B43", INITIAL: "#009D80",
                                            AMENDMENT: "#577C96", EXCLUDED: "#9E414E",
                                            REVIEW: "#936016", DUPLICATE: "#788E9C"},
                        labels={"sold": "Vendu (USD)", "status": "Classement", "origin": "Origine"})
    figure.update_yaxes(tickprefix="$", separatethousands=True)
    charts.draw(figure, key, 310)
    st.caption("Le total agrège les montants vendus déclarés sur les offres initiales dédupliquées. Les D/A apparaissent dans la chronologie.")


def archives_control():
    with st.expander("Archives SEC locales et configuration"):
        st.caption("L’accès direct à EDGAR utilise FUNDSIGNAL_SEC_USER_AGENT. Les ZIP SEC déjà téléchargés "
                   "dans sec_form_d/raw peuvent être indexés et consultés hors ligne.")
        if st.button("Indexer les archives SEC locales"):
            bar = st.progress(0, text="Indexation des trimestres SEC")
            try:
                count = import_archives(ROOT / "sec_form_d/raw", progress=lambda n, m: bar.progress(n / m))
                st.success(f"{count:,} dépôts parcourus dans les trimestres importés.")
            except (SecError, OSError, ValueError, ImportError) as error:
                st.error(str(error))
            finally:
                bar.empty()
        st.caption(f"Couverture locale continue avant le {history_coverage()}.")


def combined_search(query, use_codex):
    results = {row["cik"]: row for row in local_search(query)}
    status = []
    client = Client()
    try:
        remote = client.search(query)
        if not query.strip().isdecimal():
            remote = rank(query, remote)
        for item in remote:
            code = cik(item["cik"])
            candidate = {"cik": code, "name": item["name"],
                         "aliases": [entry["name"] for entry in item.get("formerNames", []) if entry.get("name")]}
            if query.strip().isdecimal() and code in results:
                previous = results[code]
                candidate["aliases"] = sorted((set(candidate["aliases"]) | set(previous["aliases"]) |
                                               {previous["name"]}) - {item["name"]})
                results[code] = candidate
            else:
                results.setdefault(code, candidate)
    except SecError as error:
        status.append(str(error))
    if not results and use_codex and not query.strip().isdecimal():
        try:
            for item in verified_hints(query, client):
                code = cik(item["cik"])
                results[code] = {"cik": code, "name": item["name"],
                                 "aliases": [entry["name"] for entry in item.get("formerNames", []) if entry.get("name")]}
        except SecError as error:
            status.append(str(error))
    return list(results.values()), status


def refresh(identifier, original, force=False):
    bar = st.progress(0, text="Consultation des archives EDGAR")
    try:
        result = synchronize(Client(), identifier, original, force=force,
                             progress=lambda n, m: bar.progress(n / m, text=f"Dépôts vérifiés · {n}/{m}"))
        message = f"Synchronisation terminée · {result['new']} nouveaux dépôts, {result['new_offerings']} nouvelles offres éligibles."
        st.success(message)
        return "success", message
    except SecError as error:
        st.warning(str(error))
        return "warning", str(error)
    finally:
        bar.empty()


def status_table(records, original, synced):
    ids = {accession(value) for value in original.accession_number}
    new = set(synced.get("new_accessions", ())) if synced else set()
    return pd.DataFrame([{
        "Dépôt": row["date"], "Première vente": row["values"].get("sale_date"), "Formulaire": row["form"],
        "Dossier": row["file"], "Accession": row["id"],
        "Classement": "Offre éligible" if row["status"] == INITIAL and row["id"] in ids else row["status"],
        "Motif d’exclusion": row["reason"] or "—",
        "Origine": ("Déjà dans le dataset original" if row["id"] in ids else
                    "Nouveau lors de la synchronisation" if row["id"] in new else "Déjà dans le stockage dynamique"),
        "Offert (USD)": money(row["values"].get("offering_amount"), missing=INDEFINITE
                              if "offering_amount" in row.get("indefinite", []) else UNAVAILABLE),
        "Vendu (USD)": money(row["values"].get("amount_sold")),
        "Cible": "Connue dans le dataset" if row["id"] in ids else "Indéterminée",
        "Récupération UTC": time_fr(row["fetched"]), "Source": row["url"],
    } for row in records])


def company_header(identifier, records, original):
    synced = last_sync(identifier)
    if synced:
        st.caption(f"Dernière synchronisation EDGAR · {time_fr(synced['date'])} · "
                   f"{synced['failures']} documents en échec")
        for col, key, label in zip(st.columns(5), ("total", "original", "dynamic", "new", "new_offerings"),
                                   ("Dépôts EDGAR", "Dataset original", "Déjà stockés", "Nouveaux dépôts", "Nouvelles offres"), strict=True):
            col.metric(label, synced[key])
    if records:
        data = status_table(records, original, synced)
        eligible = data.loc[status_filter(data["Classement"], "Offres éligibles")]
        if not eligible.empty:
            st.caption(f"Dernière offre éligible · {date_fr(eligible['Dépôt'].max())}")
        st.caption(f"{len(records)} dépôts stockés · {data['Classement'].eq(AMENDMENT).sum()} modifications identifiées · "
                   f"{data['Classement'].eq(REVIEW).sum()} dépôts à vérifier")
        with st.expander("Dépôts, origine et sources", expanded=True):
            selected = st.selectbox("Classement du dépôt", STATUS_OPTIONS, key=f"company-status-{identifier}")
            subset = data.loc[status_filter(data["Classement"], selected)].iloc[::-1].copy()
            for key in ("Dépôt", "Première vente"):
                subset[key] = subset[key].map(date_fr)
            st.dataframe(subset, hide_index=True, column_config={"Source": st.column_config.LinkColumn("Source SEC", display_text="Voir le dépôt")})
        with st.expander("Chronologie des financements"):
            company_timeline([{"date": row["Dépôt"], "sale": row["Première vente"], "status": row["Classement"],
                               "origin": row["Origine"], "sold": record["values"].get("amount_sold")}
                              for row, record in zip(data.to_dict("records"), records, strict=True)],
                             f"company-timeline-{identifier}")
    return synced


def automatic():
    from dashboard.workspace import result
    from dashboard.tracking_ui import horizon_caption

    frame, models = release()
    archives_control()
    region = st.columns([3, 1])
    query = region[0].text_input("Nom de l’entreprise ou CIK", max_chars=120, key="sec_lookup")
    codex = region[1].checkbox("Compléter avec Codex", help="Envoie uniquement le nom public à Codex en cas d’absence de correspondance SEC.")
    submitted = st.button("Rechercher l’entreprise", type="primary", disabled=not query.strip())
    if submitted or st.session_state.pop("sec_lookup_requested", False):
        with st.spinner("Recherche dans l’index local et dans EDGAR…"):
            try:
                candidates, messages = combined_search(query, codex)
            except SecError as exc:
                candidates, messages = [], [str(exc)]
        st.session_state.update(sec_candidates=candidates, sec_messages=messages, sec_searched=True, sec_selected=None)
    for message in st.session_state.get("sec_messages", []):
        st.caption(message)
    chosen = st.session_state.get("sec_selected")
    candidates = st.session_state.get("sec_candidates", [])
    if not candidates and not chosen:
        if st.session_state.get("sec_searched"):
            st.info("Aucune correspondance vérifiée dans les sources accessibles.")
        return
    if candidates:
        labels = {row["cik"]: f"{row['name']} · CIK {row['cik']}" for row in candidates}
        identifier = st.selectbox("Correspondance SEC", list(labels), format_func=labels.get, index=0 if len(labels) == 1 else None,
                                  placeholder="Sélectionner un émetteur")
        if identifier is not None:
            if chosen != identifier:
                st.session_state.pop("sec_anchor", None)
            chosen = identifier
            st.session_state["sec_selected"] = chosen
    if not chosen:
        return
    original = frame.loc[frame.cik.eq(chosen)]
    rowset = read(chosen)
    last = last_sync(chosen)
    name = last["name"] if last else (rowset[-1]["name"] if rowset else
           next((row["name"] for row in candidates if row["cik"] == chosen), f"CIK {chosen}"))
    heading = st.empty()
    heading.subheader(name)
    st.caption(f"CIK {chosen}")
    candidate = next((entry for entry in candidates if entry["cik"] == chosen), {})
    aliases = sorted(set(candidate.get("aliases", [])) | {alias for row in rowset for alias in row["aliases"]})
    if aliases:
        with st.expander("Noms historiques déclarés"):
            for alias in aliases:
                official = next((row for row in rowset if alias in row["aliases"]), None)
                st.text(f"{alias} · document du {date_fr(official['date'])}" if official else f"{alias} · métadonnées EDGAR")
                if official:
                    st.link_button("Voir la déclaration SEC", official["url"])
            st.caption("Ces variantes servent à identifier l’émetteur. Elles ne sont pas utilisées par les modèles.")
    if Client().user_agent and st.session_state.get("sec_attempted") != chosen:
        st.session_state["sec_attempted"] = chosen
        refresh(chosen, frame)
    cols = st.columns(2)
    if cols[0].button("Actualiser les données SEC"):
        refresh(chosen, frame)
    if cols[1].button("Forcer une synchronisation complète"):
        refresh(chosen, frame, force=True)
    rowset = read(chosen)
    synced = company_header(chosen, rowset, original)
    if synced:
        name = synced["name"]
        heading.subheader(name)
    eligible = {row["id"]: row for row in reversed(rowset) if row["status"] == INITIAL and row["date"] >= "2013-01-01"}
    requested = st.session_state.get("sec_anchor")
    if requested and requested not in eligible:
        st.warning("Le dépôt sélectionné ne peut pas servir de référence à une prédiction.")
        if st.button("Afficher les autres offres de l’émetteur"):
            st.session_state.pop("sec_anchor", None)
            st.rerun()
        return
    if not eligible:
        st.info("Aucune offre éligible disponible pour cette entreprise. Actualisez ses dépôts ou choisissez un autre CIK.")
        return
    ids = list(eligible)
    prior = st.session_state.get("sec_anchor")
    frequency = Counter(row["date"] for row in eligible.values())
    default = next((index for index, key in enumerate(ids) if frequency[eligible[key]["date"]] == 1), 0)
    anchor = st.selectbox("Offre à analyser", ids, index=ids.index(prior) if prior in eligible else default,
                          format_func=lambda key: f"{date_fr(eligible[key]['date'])} · {eligible[key]['file']}",
                          key=f"sec-offer-{chosen}-{prior}")
    filing = eligible[anchor]
    horizon_caption(filing["date"])
    st.caption(f"Première vente : {date_fr(filing['values']['sale_date'])} · Les modifications ultérieures sont exclues de la prédiction.")
    try:
        baseline, _, _ = reconstruct(filing, rowset, frame, history_coverage(), synced)
    except (SecError, ValueError) as error:
        st.warning(str(error))
        return
    st.metric("Variables disponibles", f"{int(baseline.notna().sum(axis=1).iloc[0])}/{len(CANDIDATES)}", help="Indicateur de complétude, sans interprétation statistique.")
    with st.expander("Traçabilité des variables à l’origine"):
        st.dataframe(display_frame(provenance(filing, baseline, {})), hide_index=True,
                     column_config={"Source": st.column_config.LinkColumn()})
        st.caption("Les valeurs absentes sont conservées jusqu’au pipeline figé. L’imputation interne ne modifie pas les données sources.")
    draft = filing["values"]
    with st.form(f"sec-draft-{anchor}"):
        money = st.columns(2)
        amounts = {
            key: col.number_input(label, value=float(draft[key]) if draft.get(key) is not None else None,
                                  min_value=0.0, format="%.2f", placeholder=INDEFINITE
                                  if key in filing.get("indefinite", []) else "Non renseigné")
            for col, key, label in zip(money, ("offering_amount", "amount_sold"),
                                       ("Montant offert (USD)", "Montant vendu (USD)"), strict=True)
        }
        with st.expander("Vérifier ou modifier les champs préremplis", expanded=True):
            raw = st.data_editor(pd.DataFrame([{"champ": key, "Libellé": field(key),
                                                "Valeur": str(draft[key]) if draft.get(key) is not None else ""}
                                               for key in ("sale_date", "incorporation_year", *MANUAL_FIELDS)
                                               if key not in amounts]),
                                 disabled=["champ", "Libellé"], hide_index=True,
                                 column_config={"champ": None}, height=285)
        confirmed = st.checkbox("J’ai vérifié le dépôt et les éventuelles corrections.")
        run = st.form_submit_button("Valider et calculer la prédiction", type="primary")
    if run:
        if not confirmed:
            st.warning("Confirmez la vérification des données avant de calculer.")
            return
        modifications = {key: value.strip() for key, value in zip(raw["champ"], raw["Valeur"], strict=True)
                         if value.strip() != (str(draft[key]) if draft.get(key) is not None else "")}
        modifications.update({key: value for key, value in amounts.items() if value != draft.get(key)})
        try:
            row, warnings, inputs = reconstruct(filing, rowset, frame, history_coverage(), synced, modifications)
            inputs["provenance"] = provenance(filing, row, modifications).to_dict("records")
            st.session_state["analysis"] = record(row, name, filing["date"], "SEC", models, inputs=inputs, warnings=warnings)
            st.rerun()
        except ValueError as error:
            st.error(str(error))


@st.cache_resource(show_spinner="Chargement de l’index opérationnel…")
def operational_index(_frame, revision):
    with database() as conn:
        schema(conn)
        names_schema(conn)
        archived_names = pd.read_sql_query("SELECT accession, name FROM sec_archive_names", conn).set_index("accession").name
        dynamic = pd.read_sql_query("""
            SELECT accession, cik, date, json_extract(payload,'$.name') AS nom,
                   json_extract(payload,'$.values.industry') AS secteur,
                   json_extract(payload,'$.values.entity_type') AS forme,
                   json_extract(payload,'$.values.amount_sold') AS vendu,
                   json_extract(payload,'$.values.offering_amount') AS offert,
                   json_extract(payload,'$.form') AS formulaire, json_extract(payload,'$.file') AS dossier,
                   json_extract(payload,'$.fetched') AS recuperation, json_extract(payload,'$.url') AS source
            FROM sec_filings
        """, conn)
    original = _frame.rename(columns={"accession_number": "accession", "filing_date": "date", "industry": "secteur",
                                       "entity_type": "forme", "amount_sold": "vendu", "offering_amount": "offert",
                                       "file_number": "dossier"})[
        ["accession", "cik", "date", "secteur", "forme", "vendu", "offert", "dossier", "target_24m"]].copy()
    original["accession"] = original.accession.str.replace("-", "", regex=False)
    names = dynamic.sort_values("date").drop_duplicates("cik", keep="last").set_index("cik").nom
    original["nom"] = original.accession.map(archived_names).fillna(original.cik.map(names))
    links = dynamic.set_index("accession").source
    original["source"] = original.accession.map(links).fillna("Dataset publié")
    original["origine"] = "Dataset original"
    original["formulaire"] = "D"
    dynamic = dynamic.loc[~dynamic.accession.isin(original.accession)].copy()
    dynamic["origine"] = "Nouvelles données SEC"
    dynamic["date"] = pd.to_datetime(dynamic.date)
    return pd.concat([original, dynamic], ignore_index=True)


@st.cache_resource(show_spinner="Classement des dépôts SEC…")
def operational_classes(revision):
    with database() as conn:
        schema(conn)
        rows = conn.execute("SELECT cik, payload FROM sec_filings ORDER BY cik, date")
        return {row["id"]: row["status"] for _, group in groupby(rows, key=lambda pair: pair[0])
                for row in classify([json.loads(payload) for _, payload in group])}


@st.cache_data(show_spinner=False)
def operational_names(query, revision, limit):
    return [row["cik"] for row in local_search(query, limit=limit)]


def dataset_page():
    explore, statistics = st.tabs(["Recherche d’entreprises", "Statistiques du dataset publié"], on_change="rerun",
                                   key="dataset-view")
    if statistics.open:
        with statistics:
            pages.dataset()
    if explore.open:
        with explore:
            operational()


def operational():
    from dashboard.workspace import new_item

    frame, _ = release()
    archives_control()
    with st.expander("Couverture des noms historiques"):
        total, covered = name_coverage(frame)
        st.caption(f"{covered:,} / {total:,} émetteurs identifiés ({covered/total:.2%}) · {total-covered:,} sans nom indexé.")
        if st.button("Indexer les noms des archives locales"):
            bar = st.progress(0, text="Lecture des tables d’émetteurs")
            try:
                index_names(ROOT / "sec_form_d/raw", frame, progress=lambda index, count: bar.progress(index/count))
                st.rerun()
            except (OSError, ValueError) as error:
                st.warning(str(error))
    with database() as conn:
        schema(conn)
        revision = (*conn.execute("SELECT COUNT(*), MAX(rowid) FROM sec_filings").fetchone(),
                    conn.execute("SELECT COUNT(*) FROM sec_name_quarters").fetchone()[0])
    view = operational_index(frame, revision)
    def reset():
        for key in ("oper-query", "oper-years", "oper-sector", "oper-origin", "oper-form", "oper-page", "oper-order",
                    "oper-category", "oper-sec-form", "oper-target"):
            st.session_state.pop(key, None)

    st.button("Réinitialiser les filtres", on_click=reset)
    a, b, c = st.columns(3)
    query = a.text_input("Nom, CIK ou numéro d’accession", key="oper-query", max_chars=120,
                         help="Le numéro d’accession est accepté avec ou sans tirets.").strip()
    sources = b.selectbox("Origine des données", ["Toutes les données", "Dataset original", "Nouvelles données SEC"], key="oper-origin")
    sectors = c.multiselect("Secteurs", sorted(view.secteur.dropna().unique()), format_func=lambda key: display(key, "industry"),
                            key="oper-sector", placeholder="Tous les secteurs")
    low, high = int(view.date.dt.year.min()), int(view.date.dt.year.max())
    years = a.slider("Années", low, high, (low, high), key="oper-years")
    types = b.multiselect("Formes juridiques", sorted(view.forme.dropna().unique()),
                          format_func=lambda key: display(key, "entity_type"), key="oper-form", placeholder="Toutes les formes")
    order = c.selectbox("Tri", ["Pertinence", "Dépôts récents", "Dépôts anciens", "Montant vendu décroissant"], key="oper-order")
    classification = a.selectbox("Éligibilité au modèle", STATUS_OPTIONS, key="oper-category")
    forms = b.selectbox("Formulaire SEC", ["Tous", "D", "D/A"], key="oper-sec-form")
    target = c.selectbox("Statut de la cible à 24 mois", ["Tous", "Connue", UNOBSERVED, UNCOMPUTED], key="oper-target")
    mask = view.date.dt.year.between(*years)
    matches = []
    if query:
        compact = query.replace("-", "")
        if len(compact) == 18 and compact.isascii() and compact.isdecimal():
            mask &= view.accession.eq(accession(query))
        else:
            matches = [cik(query)] if query.isdecimal() and len(query) <= 10 and int(query) else operational_names(query, revision, len(view))
            mask &= view.cik.isin(matches)
    if sources != "Toutes les données":
        mask &= view.origine.eq(sources)
    if sectors:
        mask &= view.secteur.isin(sectors)
    if types:
        mask &= view.forme.isin(types)
    if forms != "Tous":
        mask &= view.formulaire.eq(forms)
    if target != "Tous":
        mask &= target_status(view.date, view.target_24m).eq(target)
    if classification != "Tous":
        shortlisted = view.loc[mask]
        dynamic = shortlisted.origine.ne("Dataset original")
        issuers = shortlisted.loc[dynamic, "cik"].unique()
        if len(issuers) <= 50:
            classes = {row["id"]: row["status"] for identifier in issuers for row in read(identifier)}
        else:
            classes = operational_classes(revision)
        ranks = shortlisted.accession.map(classes).where(dynamic, "Offre éligible")
        mask.loc[shortlisted.index] = status_filter(ranks, classification)
    filtered = view.loc[mask]
    if order == "Pertinence" and len(matches) > 1:
        relevance = {identifier: index for index, identifier in enumerate(matches)}
        filtered = (filtered.assign(relevance=filtered.cik.map(relevance))
                    .sort_values(["relevance", "date"], ascending=[True, False], kind="stable")
                    .drop(columns="relevance"))
    else:
        filtered = filtered.sort_values("vendu" if "Montant" in order else "date",
                                        ascending="anciens" in order, kind="stable")
    st.caption(f"Dépôts : {len(filtered):,} · Émetteurs : {filtered.cik.nunique():,}")
    if filtered.empty:
        st.info("Aucun résultat dans les données locales. La recherche automatique peut consulter EDGAR.")
        if query and st.button("Rechercher cette entreprise dans EDGAR"):
            new_item()
            st.session_state.update(analysis_mode="Analyse automatique", sec_lookup=query, sec_lookup_requested=True,
                                    sec_candidates=[], sec_selected=None)
            st.rerun()
        return
    size = 25
    page = st.number_input("Page", min_value=1, max_value=(len(filtered)+size-1)//size, key="oper-page")
    page_rows = filtered.iloc[(page-1)*size:page*size]
    headers = {"nom": "Nom légal connu", "date": "Date du dépôt", "cik": "CIK", "secteur": "Secteur",
               "origine": "Origine", "vendu": "Vendu (USD)", "offert": "Offert (USD)", "target_24m": "Cible à 24 mois",
               "recuperation": "Récupération UTC", "formulaire": "Formulaire", "source": "Source", "dossier": "Dossier"}
    displayed = page_rows[[k for k in headers if k in page_rows]].rename(columns=headers).copy()
    classified = {row["id"]: row for identifier in page_rows.cik.unique() for row in read(identifier)}
    displayed["Classement"] = [
        "Offre éligible" if row.origine == "Dataset original" else classified[row.accession]["status"]
        for row in page_rows.itertuples(index=False)
    ]
    displayed["Motif d’exclusion"] = [classified.get(key, {}).get("reason") or "—" for key in page_rows.accession]
    displayed["Secteur"] = displayed["Secteur"].map(lambda value: display(value, "industry"))
    displayed["Statut de la cible"] = target_status(page_rows.date, page_rows.target_24m)
    displayed["Cible à 24 mois"] = [int(value) if pd.notna(value) else status for value, status in
                                    zip(displayed["Cible à 24 mois"], displayed["Statut de la cible"], strict=True)]
    displayed["Cible à 24 mois"] = displayed["Cible à 24 mois"].astype(str)
    displayed["Vendu (USD)"] = displayed["Vendu (USD)"].map(money)
    displayed["Offert (USD)"] = [money(value, missing=INDEFINITE
                                     if "offering_amount" in classified.get(identifier, {}).get("indefinite", []) else UNAVAILABLE)
                                 for value, identifier in zip(displayed["Offert (USD)"], page_rows.accession, strict=True)]
    st.dataframe(display_frame(displayed.rename(columns={"Offert (USD)": "Offert", "Vendu (USD)": "Vendu"})),
                 hide_index=True, column_config={"Source": st.column_config.LinkColumn(display_text="Voir le dépôt")})
    if st.checkbox("Préparer l’export du filtre"):
        st.download_button("Exporter les résultats CSV", csv_bytes(filtered.rename(columns=headers)), "fundsignal-depots.csv", "text/csv")
    labels = {row.accession: f"{row.nom if pd.notna(row.nom) else 'Nom non disponible'} · CIK {row.cik} · {row.accession}"
              for row in page_rows.itertuples(index=False)}
    choice = st.selectbox("Dépôt à ouvrir", list(labels), format_func=labels.get)
    anchor = page_rows.loc[page_rows.accession.eq(choice)].iloc[0]
    entity = anchor.cik
    all_filings = view.loc[view.cik.eq(entity)].sort_values("date")
    st.subheader(anchor.nom if pd.notna(anchor.nom) else f"CIK {entity}")
    records = read(entity)
    st.caption(f"CIK {entity} · {len(all_filings)} dépôts · {sum(row['status'] == INITIAL for row in records)} offres éligibles identifiées dans les sources SEC")
    actions = st.columns(2)
    if actions[0].button("Actualiser cet émetteur dans EDGAR"):
        st.session_state["oper_feedback"] = refresh(entity, frame)
        st.session_state["oper_refresh"] = entity
        st.rerun()
    if st.session_state.get("oper_refresh") == entity:
        if feedback := st.session_state.pop("oper_feedback", None):
            getattr(st, feedback[0])(feedback[1])
        company_header(entity, records, frame.loc[frame.cik.eq(entity)])
    if actions[1].button("Transférer vers la prédiction", type="primary"):
        new_item()
        if anchor.origine == "Dataset original":
            st.session_state["analysis_mode"] = "Analyse manuelle"
            original = frame.loc[frame.accession_number.str.replace("-", "", regex=False).eq(choice)]
            st.session_state["archived_preview"] = original.accession_number.iloc[0]
        else:
            st.session_state.update(analysis_mode="Analyse automatique", sec_selected=entity, sec_anchor=choice,
                                    sec_candidates=[], sec_messages=[])
        st.rerun()
    with st.expander("Chronologie et dépôt sélectionné"):
        published = set(all_filings.loc[all_filings.origine.eq("Dataset original"), "accession"])
        observed = {row["id"]: row for row in records}
        company_timeline([{"date": row.date, "sold": row.vendu, "sale": observed.get(row.accession, {}).get("values", {}).get("sale_date"),
                           "status": "Offre éligible" if row.accession in published else observed[row.accession]["status"],
                           "origin": row.origine} for row in all_filings.itertuples(index=False)], "sec-chronology")
        if records:
            details = status_table(records, frame.loc[frame.cik.eq(entity)], last_sync(entity))
            for key in ("Dépôt", "Première vente"):
                details[key] = details[key].map(date_fr)
            st.dataframe(details, hide_index=True, column_config={"Source": st.column_config.LinkColumn(display_text="Voir le dépôt")})
        else:
            st.dataframe(display_frame(all_filings.rename(columns=headers)), hide_index=True)
        original = frame.loc[frame.accession_number.str.replace("-", "", regex=False).eq(choice)]
        if not original.empty:
            features = original.loc[:, list(CANDIDATES)].T.reset_index()
            features.columns = ["Variable", "Valeur"]
            features["Valeur"] = features["Valeur"].map(cell)
            st.dataframe(features, hide_index=True)
        elif record := next((row for row in records if row["id"] == choice), None):
            st.write(record["status"])
            if record["reason"]:
                st.caption(record["reason"])
            st.dataframe(pd.DataFrame([(field(key), cell(value)) for key, value in record["values"].items()],
                                      columns=["Variable déclarée", "Valeur"]), hide_index=True)
        st.caption("Une cible vide reste indéterminée dans l’index opérationnel.")
