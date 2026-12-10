"""Controls for bounded, resumable EDGAR searches in the Streamlit session."""
from datetime import date

import streamlit as st

from dashboard.sec_client import Client
from dashboard.sec_discovery import blocked, cached_entries, catalogue, examine, inventory, last_range, pending_entries, refresh_catalogue

DEPTHS = {"100 documents · recherche rapide": 100, "500 documents · recherche intermédiaire": 500,
          "1 000 documents · recherche approfondie": 1000, "2 000 documents": 2000,
          "Tous les documents disponibles": None, "Limite personnalisée": None}
ACTIVE = "active-sec-discovery"
CHUNK_SIZE = 8


def previous_range(bounds):
    st.session_state["discovery-filter-period"] = "Période personnalisée"
    st.session_state["discovery-filter-dates"] = tuple(date.fromisoformat(value) for value in bounds)
    st.session_state.pop(ACTIVE, None)


@st.fragment(run_every=1.5)
def advance(client, job):
    queue = job["queue"]
    total = job["total"]
    done = total - len(queue)
    st.progress(done / total, text=f"Traitement en cours · {done}/{total} documents")
    stop = "Interruption demandée." if st.button("Interrompre la recherche") else False
    if not stop:
        batch = queue[:CHUNK_SIZE]
        retrieved, attempted, stopped = examine(client, batch)
        job["new_ids"].update(retrieved)
        del queue[:attempted]
        stop = stopped
    if stop or not queue:
        st.session_state["discovery-last-run"] = (job["bounds"], job["new_ids"], stop, job["offline"])
        if stop and blocked(stop):
            st.session_state["discovery-network-pause"] = (job["bounds"], stop)
        elif job["resume"] and not stop:
            st.session_state.pop("discovery-network-pause", None)
            st.session_state["discovery-network-resumed"] = (job["bounds"], job["indexed_at"])
        st.session_state.pop(ACTIVE, None)
        st.rerun()


def controls(client, start, end):
    bounds = start.isoformat(), end.isoformat()
    initial = catalogue(client.path, start, end)
    previous = last_range(client.path)
    if previous and tuple(previous) != bounds:
        st.button("Reprendre la dernière période enregistrée", on_click=previous_range, args=(previous,))
    choice = st.selectbox("Profondeur de recherche SEC", list(DEPTHS))
    limit = (st.number_input("Nombre maximal de documents", min_value=1, value=100, step=1)
             if choice == "Limite personnalisée" else DEPTHS[choice])
    state = inventory(client.path, initial) if initial else None
    if limit is None and state is None:
        st.caption("Estimation après consultation des index. Pour les documents à télécharger, compter environ 1 à 3 minutes par centaine, selon le cache et le réseau.")
    else:
        estimate = min(limit, state["pending"]) if state and limit is not None else (state["pending"] if state else limit)
        if estimate:
            st.caption(f"Estimation indicative pour {estimate:,} documents à télécharger environ "
                       f"{max(1, round(estimate / 100))} à {max(1, round(3 * estimate / 100))} min, selon le cache et le réseau.")
    active = st.session_state.get(ACTIVE)
    if active and active["bounds"] != bounds:
        st.session_state.pop(ACTIVE, None)
        active = None
    if active:
        advance(Client(client.path, offline=True) if active["offline"] else client, active)
        return None
    disabled = not client.user_agent
    start_run = st.button("Rechercher les financements récents", type="primary", disabled=disabled)
    actions = st.columns(2)
    refresh = actions[0].button("Actualiser avec les derniers dépôts", disabled=disabled or state is None)
    if (start_run and initial is None) or refresh:
        with st.spinner("Consultation des index officiels EDGAR…"):
            initial = refresh_catalogue(client, start, end, probe_missing=True, refresh=refresh)
        state = inventory(client.path, initial)
    continuing = bool(state and state["pending"] and actions[0].button("Continuer avec les index déjà récupérés"))
    saved_run = st.session_state.get("discovery-last-run")
    last_stop = saved_run[2] if saved_run and saved_run[0] == bounds else None
    network_pause = st.session_state.get("discovery-network-pause")
    network_error = network_pause[1] if network_pause and network_pause[0] == bounds else None
    index_stop = next((error for error in reversed(initial["index_errors"]) if blocked(error)), None) if initial else None
    recovered = initial and st.session_state.get("discovery-network-resumed") == (bounds, initial["checked"])
    saved_failure = next((error for error in state["document_errors"] if blocked(error)), None) if state else None
    paused = bool(network_error or ((index_stop or saved_failure) and not recovered))
    resume = actions[1].button("Reprendre les téléchargements EDGAR",
                               disabled=disabled or not paused or not state or not state["pending"]) if paused else False
    retry = actions[1].button("Réessayer les documents en échec",
                              disabled=disabled or paused or not state or not state["failed"])
    if disabled:
        st.caption("Configurez le User-Agent SEC pour actualiser les index et poursuivre le téléchargement.")
    if state is None:
        return None
    if continuing or retry or resume or start_run:
        queued = pending_entries(state, retry_only=retry)
        if not retry:
            queued.sort(key=lambda entry: entry["id"] in state["failed"])
        offline = not resume and (disabled or paused)
        cached = cached_entries(client.path, queued)
        locally_available = {entry["id"] for entry in cached}
        queued = cached if offline else cached + [entry for entry in queued if entry["id"] not in locally_available]
        queue = queued[:limit]
        if queue:
            st.session_state[ACTIVE] = {"queue": queue, "total": len(queue), "bounds": bounds, "new_ids": set(),
                                        "offline": offline, "resume": resume, "indexed_at": initial["checked"]}
            st.session_state.pop("discovery-batch", None)
            st.rerun()
        elif offline and state["pending"]:
            st.caption("Aucun document supplémentaire exploitable dans le cache. Le catalogue et les résultats locaux restent accessibles.")
    result = inventory(client.path, initial, rows=True)
    current_run = saved_run if saved_run and saved_run[0] == bounds else None
    new = current_run[1] & result["successful"] if current_run else set()
    if network_error or last_stop:
        message = f"Traitement interrompu · {network_error or last_stop} Les documents obtenus sont conservés."
        if network_error:
            st.warning(message + " Les nouveaux téléchargements sont suspendus.")
        else:
            st.caption(message)
    return {**result, "new_ids": new, "downloaded": 0 if current_run and current_run[3] else len(new)}


def coverage(result, start, end):
    total, completed = result["examined"], result["completed"]
    days = [day for day in result["days"] if start.isoformat() <= day <= end.isoformat()]
    statuses = {day: status for day, status in result["index_statuses"].items()
                if start.isoformat() <= day <= end.isoformat()}
    uncovered = {day: status for day, status in statuses.items()
                 if day not in days and not status.startswith("Jour non ouvré")}
    document_rate = completed / total if total else 0
    percent = f"{100 * document_rate:.1f}".replace(".", ",")
    st.progress(document_rate, text=f"Couverture documentaire · {percent} % ({completed}/{total})" if total
                else "Couverture documentaire · aucun dépôt recensé")
    failed = len(result["document_errors"])
    st.write(f"{total} dépôts recensés · {result['issuers']} émetteurs · {completed} documents examinés avec succès · "
             f"{completed + failed} tentés au total · {result['pending']} restant à valider, dont {failed} en échec · "
             f"{completed - result['downloaded']} déjà disponibles localement · {result['downloaded']} nouveaux documents traités")
    st.caption(f"{len(days)} jours couverts par des index analysés dans la période · Dernière consultation des index · {result['checked']}")
    if days:
        st.caption(f"Dernier index consulté avec succès · {days[-1]}")
    interruption = next((error for error in reversed(result["index_errors"]) if blocked(error)), None)
    if interruption:
        count = f"{total:,}".replace(",", " ")
        st.warning(f"Consultation des index interrompue · {interruption} Les {count} dépôts déjà recensés sont conservés. "
                   "Les documents locaux restent consultables. Reprenez les téléchargements lorsque l’accès EDGAR est rétabli.")
    partial = bool(uncovered or result["pending"] or result["index_errors"])
    if partial:
        st.warning("Recherche partielle. Des financements peuvent être absents des résultats affichés.")
    with st.expander("Couverture par date et erreurs"):
        for day in sorted(statuses):
            caption = statuses[day]
            if day in days and not caption.startswith("Consulté"):
                caption = f"Consulté lors d’une recherche précédente · actualisation : {caption}"
            st.text(f"{day} · {caption}")
        for issue in (*result["index_errors"], *result["document_errors"]):
            st.text(issue)
    return partial
