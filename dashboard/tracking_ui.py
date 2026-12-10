"""Outcome verification on analysis details and in the saved history."""
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from dashboard.analyses import PRIMARY, COMPARISON
from dashboard.data_loader import release
from dashboard.presentation import date_fr
from dashboard.sec_client import Client
from dashboard.tracking import checks, cohort_kind, deadline, identity, metrics, save_checks, verify


def display_outcome(item, result):
    st.write(result["status"])
    if result["archived"] is not None:
        st.caption(f"Cible archivée · {result['archived']}")
        if result["target"] is not None and result["target"] != result["archived"]:
            st.warning("La cible reconstruite diverge de la cible archivée.")
    if result["target"] is not None:
        for label, key in (("L1", PRIMARY), ("Top-20", COMPARISON)):
            score, cut = item["scores"][key]
            st.caption(f"{label} · décision {'concordante' if int(score >= cut) == result['target'] else 'discordante'}")
    if result["url"]:
        st.link_button("Voir le dépôt observé sur EDGAR", result["url"])
    if result.get("issuer_source"):
        st.link_button("Consulter l’historique officiel de l’émetteur", result["issuer_source"])
    if result.get("error"):
        st.warning(result["error"])
    st.caption(f"Dernière vérification · {result['checked']}")


def update(items):
    frame, _ = release()
    bar = st.progress(0, text="Vérification auprès d’EDGAR et dans les données locales")
    try:
        return verify(items, frame, Client(), progress=lambda n, m: bar.progress(n / m))
    finally:
        bar.empty()


def horizon_caption(filing_date):
    today = datetime.now(ZoneInfo("America/New_York")).date()
    end = deadline(filing_date)
    days = (end - today).days
    title = ("Analyse historique — Horizon de prédiction terminé" if days <= 0
             else "Horizon de prédiction en cours")
    st.info(title)
    age = (today - pd.Timestamp(filing_date).date()).days
    st.caption(f"Référence · {date_fr(filing_date)} | Fin · {date_fr(end)} | Date actuelle · {date_fr(today)}")
    st.caption(f"Dépôt âgé de {age} jours · {abs(days)} jours {'restants' if days > 0 else 'depuis la fin'}")
    return age


def display_horizon(item):
    age = horizon_caption(item["filing_date"])
    threshold = st.number_input("Seuil d’ancienneté informatif (jours)", 1, 3650, 90, key="anchor-age")
    if age > threshold:
        st.warning("Le dépôt sélectionné dépasse le seuil d’ancienneté.")
    if not identity(item):
        st.caption("Le CIK et l’accession sont nécessaires pour vérifier le résultat auprès d’EDGAR.")
        return
    key = item["id"]
    result = st.session_state.get(f"outcome-{key}") or checks().get(key)
    if st.button("Vérifier le résultat réel"):
        results = update([item])
        save_checks(results)
        result = results[key]
        st.session_state[f"outcome-{key}"] = result
    if result:
        display_outcome(item, result)
    else:
        st.caption("Résultat réel à vérifier.")
    if deadline(item["filing_date"]) > datetime.now(ZoneInfo("America/New_York")).date():
        if cohort_kind(item, result) == "prospective":
            st.caption("Enregistrement prospectif vérifié.")
        else:
            st.caption("Le caractère prospectif dépend de la date d’enregistrement et de l’historique vérifié.")


def history_controls(items):
    results = checks()
    lookup = {item["id"]: item for item in items}
    key = st.selectbox("Prédiction à vérifier", list(lookup), format_func=lambda key:
                       f"{lookup[key]['reference']} · {lookup[key]['filing_date']} · {key[:8]}")
    pending = [item for item in items if identity(item) and not results.get(item["id"], {}).get("complete")]
    columns = st.columns(3)
    selected = None
    if columns[0].button("Vérifier cette prédiction"):
        selected = [lookup[key]]
    if columns[1].button("Actualiser les prédictions en attente", disabled=not pending):
        selected = pending
    if columns[2].button("Vérifier toutes les prédictions"):
        selected = items
    if selected:
        refreshed = update(selected)
        save_checks(refreshed)
        results.update(refreshed)
    if key in results:
        display_outcome(lookup[key], results[key])
    today = datetime.now(ZoneInfo("America/New_York")).date()
    active = sum(deadline(item["filing_date"]) > today for item in items)
    cohorts = [cohort_kind(item, results.get(item["id"])) for item in items]
    positive = sum(results.get(item["id"], {}).get("target") == 1 for item in items)
    negative = sum(results.get(item["id"], {}).get("target") == 0 for item in items)
    unverifiable = sum(not identity(item) or results.get(item["id"], {}).get("status") in
                       {"Couverture insuffisante", "Dépôt ambigu"} for item in items)
    st.caption(f"{len(items)} prédictions · {cohorts.count('prospective')} prospectives vérifiées "
               f"· {cohorts.count('historical')} historiques · {cohorts.count('unverified')} au statut temporel non vérifié "
               f"· {len(items) - active} horizons terminés · {active} en cours")
    st.caption(f"{positive} positives · {negative} négatives · {len(items) - positive - negative} indéterminées, "
               f"dont {unverifiable} non vérifiables avec les données actuelles")
    rows = []
    for candidate, label in ((PRIMARY, "L1"), (COMPARISON, "Top-20")):
        for prospective_only, cohort in ((False, "Analyses historiques"), (True, "Cohorte prospective arrivée à échéance")):
            rows.append({"Modèle": label, "Cohorte": cohort, **metrics(items, results, candidate, prospective_only=prospective_only)})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Les métriques locales utilisent les horizons entièrement observables. Les résultats scientifiques archivés restent consultables séparément.")
    if any(row["n"] < 30 for row in rows):
        st.warning("Au moins une cohorte locale contient moins de 30 observations vérifiées.")
