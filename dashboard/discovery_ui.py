"""Recent offerings and batch prioritization on the existing search page."""
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from dashboard.analyses import PRIMARY, COMPARISON, csv_bytes, record
from dashboard.presentation import display_frame
from dashboard.sec_analysis import provenance, reconstruct
from dashboard.sec_client import Client, SecError
from dashboard.sec_discovery import local_rows
from dashboard.sec_forms import EXCLUDED, INITIAL, filing_link
from dashboard.sec_store import history_coverage, last_sync, read, synchronize
from dashboard.sec_search_ui import controls as search_controls, coverage as search_coverage
from dashboard.tracking import deadline

PERIODS = {"7 derniers jours": 7, "30 derniers jours": 30, "90 derniers jours": 90,
           "6 derniers mois": 6, "12 derniers mois": 12, "Période personnalisée": None}
MINIMUMS = {"Aucun minimum": None, "1 million USD": 1_000_000,
            **{f"{n} millions USD": n * 1_000_000 for n in (5, 10, 25, 50, 100, 500)},
            "1 milliard USD": 1_000_000_000, "Montant personnalisé": None}
PREFIX = "discovery-filter-"
SEARCH_WIDGETS = {"discovery-mode", "discovery-selected", "discovery-ranking", "discovery-selected-analysis"}
SECURITY_TYPES = (("includes_debt", "Dette"), ("includes_options", "Options"),
                  ("includes_acquirable_securities", "Titres acquérables"), ("includes_other_securities", "Autres titres"))


def window(period, today):
    value = PERIODS[period]
    if period.endswith("mois"):
        start = today - pd.DateOffset(months=value)
    else:
        start = today - pd.Timedelta(days=value - 1)
    return start.date(), today.date()


def security_types(row):
    labels = ["Fonds propres"] if row["scope"].get("ISEQUITYTYPE") == 1 else []
    labels.extend(label for key, label in SECURITY_TYPES if row["values"].get(key) == 1)
    return " · ".join(labels) or "Autre ou non précisé"


def result_table(rows, original, new_ids, today):
    known = set(original.accession_number.str.replace("-", "", regex=False))
    known_offers = set(zip(original.cik, original.file_number))
    return pd.DataFrame([{
        "Entreprise": row["name"], "CIK": row["cik"], "Secteur": row["values"].get("industry"),
        "Forme juridique": row["values"].get("entity_type"),
        "État ou pays": row["values"].get("state_or_country"),
        "Date du dépôt": row["date"], "Première vente": row["values"].get("sale_date"),
        "Offert (USD)": row["values"].get("offering_amount"), "Vendu (USD)": row["values"].get("amount_sold"),
        "Investisseurs": row["values"].get("investor_count"), "Formulaire": row["form"],
        "Type de financement": security_types(row),
        "Éligibilité": "Oui" if row["status"] == INITIAL and row["date"] >= "2013-01-01" else "Non",
        "Statut": row["status"], "Motif": row["reason"], "Dossier": row["file"],
        "Offre dans le dataset": (row["cik"], row["file"]) in known_offers,
        "Origine": "Dataset original" if row["id"] in known else
                   ("Nouveau dans FundSignal" if row["id"] in new_ids else "Stockage dynamique"),
        "Accession": row["id"], "Source SEC": row["url"], "Récupération UTC": row["fetched"],
        "Jours depuis le dépôt": (today - pd.Timestamp(row["date"])).days,
    } for row in rows])


def filters(table, minimum, sectors=(), eligible=True, absent=True):
    selected = table
    if minimum is not None:
        selected = selected.loc[pd.to_numeric(selected["Vendu (USD)"], errors="coerce").ge(minimum)]
    if sectors:
        selected = selected.loc[selected.Secteur.isin(sectors)]
    if eligible:
        selected = selected.loc[selected["Éligibilité"].eq("Oui")]
    if absent:
        selected = selected.loc[~selected["Offre dans le dataset"] & selected.Origine.ne("Dataset original")]
    return selected


def analyze_offer(row, frame, models, client, issuer_cache):
    code = row["cik"]
    if "original_accession" in row:
        original = frame.loc[frame.accession_number.eq(row["original_accession"])]
        return record(original, row["name"], row["date"], "Dataset", models,
                      inputs={"cik": code, "accession_number": row["id"]})
    if code not in issuer_cache:
        sync = last_sync(code, client.path)
        coverage = history_coverage(client.path)
        current = read(code, client.path)
        if client.user_agent and row["date"] >= coverage and (
            not sync or not sync["complete"] or sync["date"][:10] < row["date"]
            or not any(filing["id"] == row["id"] for filing in current)
        ):
            sync = synchronize(client, code, frame)
            current = read(code, client.path)
        issuer_cache[code] = (current, coverage, sync)
    filings, coverage, synced = issuer_cache[code]
    anchor = next((item for item in filings if item["id"] == row["id"]), None)
    if anchor is None:
        raise SecError("Le dépôt sélectionné est absent de l’historique vérifié.")
    features, warnings, inputs = reconstruct(anchor, filings, frame, coverage, synced)
    inputs["provenance"] = provenance(anchor, features, {}).to_dict("records")
    return record(features, anchor["name"], anchor["date"], "SEC", models, inputs=inputs, warnings=warnings)


def ranked(items):
    return pd.DataFrame([{
        "Entreprise": item["reference"], "Date du dépôt": item["filing_date"],
        "Secteur": item["features"]["industry"], "Vendu (USD)": item["features"]["amount_sold"],
        "Score L1": item["scores"][PRIMARY][0], "Score Top-20": item["scores"][COMPARISON][0],
        "Décision L1": item["scores"][PRIMARY][0] >= item["scores"][PRIMARY][1],
        "Décision Top-20": item["scores"][COMPARISON][0] >= item["scores"][COMPARISON][1],
        "Concordance": (item["scores"][PRIMARY][0] >= item["scores"][PRIMARY][1]) ==
                       (item["scores"][COMPARISON][0] >= item["scores"][COMPARISON][1]),
        "Écart L1 − Top-20": item["scores"][PRIMARY][0] - item["scores"][COMPARISON][0],
        "Complétude": sum(value is not None for value in item["features"].values()) / len(item["features"]),
        "Fin de l’horizon": deadline(item["filing_date"]).isoformat(),
        "Statut": "Analyse terminée", "Avertissement": " · ".join(item["warnings"]),
    } for item in items])


def reset_filters():
    for key in list(st.session_state):
        if key.startswith(PREFIX):
            del st.session_state[key]


def remember_search():
    st.session_state["discovery-return"] = {key: st.session_state[key] for key in st.session_state
                                            if key.startswith(PREFIX) or key in SEARCH_WIDGETS}


def restore_search():
    st.session_state.update(st.session_state.pop("discovery-return", {}))
    st.session_state.pop("discovery-detail", None)


def open_ranked(item):
    from dashboard.workspace import open_item

    remember_search()
    st.session_state["discovery-detail"] = True
    open_item(item)


def open_sec(row):
    from dashboard.workspace import navigate

    items = st.session_state.get("discovery-batch", {}).get("items", [])
    existing = next((item for item in items if (item.get("inputs") or {}).get("accession_number") == row["id"]), None)
    if existing is not None:
        open_ranked(existing)
        return

    remember_search()
    st.session_state["discovery-detail"] = True
    st.session_state.update(analysis_mode="Analyse automatique", sec_lookup=row["cik"],
                            sec_selected=row["cik"], sec_candidates=[], sec_anchor=row["id"],
                            sec_attempted=row["cik"], sec_messages=[])
    st.session_state.pop("analysis", None)
    st.session_state.pop("sec_lookup_requested", None)
    st.session_state.pop("archived_preview", None)
    if "original_accession" in row:
        st.session_state.update(analysis_mode="Analyse manuelle", archived_preview=row["original_accession"])
    navigate("Nouvelle analyse")


@st.fragment(run_every=1)
def run_batch(frame, models, state):
    done = len(state["items"]) + len(state["errors"])
    left = len(state["queue"])
    total = state["total"]
    st.progress(done / total, text=f"Analyses traitées · {done}/{total}")
    if left:
        if st.button("Annuler les analyses restantes", key="cancel-sec-batch"):
            state["queue"].clear()
        else:
            row = state["queue"].pop(0)
            try:
                state["items"].append(analyze_offer(row, frame, models, Client(), state["issuers"]))
            except (SecError, ValueError) as error:
                state["errors"].append({"Entreprise": row["name"], "Date du dépôt": row["date"],
                                        "Statut": str(error)})
                if "HTTP 403" in str(error) or "Limite de requêtes" in str(error):
                    state["queue"].clear()
        if not state["queue"]:
            st.rerun()


def show_batch_results(state):
    if state["errors"]:
        st.dataframe(pd.DataFrame(state["errors"]), hide_index=True)
    if state["items"]:
        sort = st.selectbox("Classement", ("Score L1", "Score Top-20", "Date du dépôt", "Vendu (USD)", "Complétude", "Concordance"),
                            key="discovery-ranking")
        results = ranked(state["items"]).sort_values(sort, ascending=False, kind="stable")
        st.dataframe(display_frame(results), hide_index=True)
        st.caption("Classement de dossiers à examiner selon les scores des modèles. Les décisions utilisent les seuils figés.")
        st.download_button("Exporter le classement CSV", csv_bytes(results), "fundsignal-classement.csv")
        items = {state["items"][index]["id"]: state["items"][index] for index in results.index}
        selected = st.selectbox("Analyse détaillée", list(items), key="discovery-selected-analysis",
                                format_func=lambda key: f"{items[key]['reference']} · {items[key]['filing_date']} · "
                                f"{(items[key].get('inputs') or {}).get('accession_number', key)}")
        if st.button("Ouvrir cette analyse"):
            item = items.get(selected)
            if item is None:
                st.error("Impossible d’ouvrir cette analyse. Sélectionnez de nouveau un dépôt dans le classement.")
            else:
                open_ranked(item)
                st.rerun()


def recent_page(frame, models):
    today = pd.Timestamp(datetime.now(ZoneInfo("America/New_York")).date())
    st.button("Réinitialiser les filtres", on_click=reset_filters)
    mode = st.radio("Source de la recherche", ("SEC EDGAR", "Données locales"), horizontal=True, key=PREFIX + "mode")
    period = st.selectbox("Période", list(PERIODS), index=1, key=PREFIX + "period")
    if period == "Période personnalisée":
        dates = st.date_input("Dates de dépôt", window("30 derniers jours", today), max_value=today.date(),
                              key=PREFIX + "dates")
        if len(dates) != 2:
            return
        start, end = dates
    else:
        start, end = window(period, today)
    if start > end:
        st.error("La date de début doit précéder la date de fin.")
        return
    minimum_name = st.selectbox("Montant vendu minimum", list(MINIMUMS), index=1, key=PREFIX + "minimum")
    minimum = (st.number_input("Minimum personnalisé (USD)", min_value=0, key=PREFIX + "custom-minimum")
               if minimum_name == "Montant personnalisé" else MINIMUMS[minimum_name])
    eligible = st.checkbox("Uniquement les offres éligibles au modèle", True, key=PREFIX + "eligible")
    absent = st.checkbox("Uniquement les offres absentes du dataset original", True, key=PREFIX + "absent")
    with st.expander("Limites de traitement"):
        batch_limit = st.number_input("Analyses par traitement", 1, 100, 10)
    client = Client()
    partial = False
    if mode == "SEC EDGAR":
        result = search_controls(client, start, end)
        if result is None:
            return
        partial = search_coverage(result, start, end)
    else:
        signature = (mode, start, end)
        if st.button("Rechercher les financements récents", type="primary"):
            rows = local_rows(client.path, start.isoformat(), end.isoformat())
            existing = {row["id"] for row in rows}
            result = {"rows": rows, "new_ids": set()}
            for entry in frame.loc[frame.filing_date.between(pd.Timestamp(start), pd.Timestamp(end))].to_dict("records"):
                key = entry["accession_number"].replace("-", "")
                if key not in existing:
                    date = str(entry["filing_date"])[:10]
                    rows.append({"id": key, "cik": entry["cik"], "name": f"CIK {entry['cik']}",
                                 "date": date, "file": entry["file_number"], "form": "D", "status": INITIAL,
                                 "reason": "", "fetched": None, "values": entry, "scope": {"ISEQUITYTYPE": 1},
                                 "original_accession": entry["accession_number"],
                                 "url": filing_link(entry["cik"], {"accessionNumber": key})})
            st.session_state["discovery-result"] = (signature, result)
            st.session_state.pop("discovery-batch", None)
        remembered = st.session_state.get("discovery-result")
        if not remembered or remembered[0] != signature:
            return
        result = remembered[1]
    rows = result["rows"]
    if not rows:
        st.info("Aucun document exploitable parmi les dépôts examinés." if partial
                else "Aucun dépôt disponible pour cette recherche.")
        return
    table = result_table(rows, frame, result["new_ids"], today)
    sectors = st.multiselect("Secteurs", sorted(table.Secteur.dropna().unique()), key=PREFIX + "sectors")
    visible = filters(table, minimum, sectors, eligible, absent)
    with st.expander("Filtres supplémentaires"):
        for field in ("Origine", "Forme juridique", "État ou pays", "Type de financement", "Formulaire", "Statut"):
            values = st.multiselect(field, sorted(table[field].dropna().unique()), key=PREFIX + field)
            if values:
                visible = visible.loc[visible[field].isin(values)]
        text = st.text_input("Nom de l’entreprise ou CIK", key=PREFIX + "name").strip()
        if text:
            visible = visible.loc[visible.Entreprise.str.contains(text, case=False, regex=False) | visible.CIK.eq(text)]
        investors = st.number_input("Nombre minimal d’investisseurs", min_value=0, key=PREFIX + "investors")
        if investors:
            visible = visible.loc[pd.to_numeric(visible.Investisseurs, errors="coerce").ge(investors)]
        maximum = st.number_input("Montant vendu maximum (USD), 0 sans plafond", min_value=0, key=PREFIX + "maximum")
        if maximum:
            visible = visible.loc[pd.to_numeric(visible["Vendu (USD)"], errors="coerce").le(maximum)]
    offerings = table.loc[table["Éligibilité"].eq("Oui")].drop_duplicates(["CIK", "Dossier"])
    st.write(f"{len(offerings)} offres distinctes éligibles dans les documents disponibles · "
             f"{sum(~offerings['Offre dans le dataset'])} absentes du dataset · "
             f"{sum(table.Formulaire.eq('D/A'))} modifications D/A · "
             f"{sum(table.Statut.eq(EXCLUDED))} hors périmètre · {len(visible)} résultats filtrés")
    st.caption("Le statut des offres découvertes est préliminaire jusqu’à la vérification de l’historique de l’émetteur.")
    if visible.empty:
        st.info("Aucune offre ne correspond aux filtres parmi les documents examinés." if partial
                else "Aucune offre ne correspond aux filtres dans les résultats disponibles.")
    if not visible.empty:
        sort = st.selectbox("Trier les dépôts par", ("Date du dépôt", "Vendu (USD)"), key=PREFIX + "sort")
        visible = visible.sort_values(sort, ascending=False, kind="stable")
        page = st.number_input("Page de résultats", 1, (len(visible) - 1) // 25 + 1, key=PREFIX + "page")
        st.dataframe(display_frame(visible.iloc[(page - 1) * 25:page * 25]), hide_index=True,
                     column_config={"Source SEC": st.column_config.LinkColumn()})
        st.download_button("Exporter les financements CSV", csv_bytes(visible), "fundsignal-financements.csv")
        choices = visible.set_index("Accession")
        by_id = {row["id"]: row for row in rows}
        selected = st.multiselect("Dépôts à consulter ou à analyser", list(choices.index),
                                  key="discovery-selected",
                                  format_func=lambda key: f"{choices.at[key, 'Entreprise']} · {choices.at[key, 'Date du dépôt']}")
        if selected:
            st.button("Consulter la fiche de la première offre", on_click=open_sec, args=(by_id[selected[0]],))
        accepted = [key for key in selected if choices.at[key, "Éligibilité"] == "Oui"]
        all_eligible = list(choices.loc[choices["Éligibilité"].eq("Oui")].index)
        st.caption(f"{len(accepted)} offres éligibles sélectionnées · "
                   f"jusqu’à {len({by_id[key]['cik'] for key in accepted})} synchronisations d’émetteurs")
        selected_run = st.button("Analyser les financements sélectionnés", disabled=not 0 < len(accepted) <= batch_limit)
        all_run = st.button("Analyser tous les résultats filtrés", disabled=not 0 < len(all_eligible) <= batch_limit)
        if selected_run or all_run:
            queue = [by_id[key] for key in (accepted if selected_run else all_eligible)]
            st.session_state.pop("discovery-selected-analysis", None)
            st.session_state["discovery-batch"] = {"queue": queue, "total": len(queue),
                                                   "items": [], "errors": [], "issuers": {}}
    if state := st.session_state.get("discovery-batch"):
        if state["queue"]:
            run_batch(frame, models, state)
        else:
            show_batch_results(state)
