"""Incident History: search, filter, open, export and delete saved incidents."""

from collections import Counter

import pandas as pd
import streamlit as st

from src.database.db_manager import DatabaseManager

from src.risk.second_look import ACTIONS, ANALYST_WORDS

from . import ui
from .access import audit, require


def _open(incident_id: str) -> None:
    st.session_state["open_incident"] = incident_id
    st.session_state["nav"] = "Incident Analysis"


def _clear_filters() -> None:
    st.session_state.update(history_search="", history_severity=[], history_category=[])


def _flow_decisions(database: DatabaseManager) -> None:
    """What analysts decided about network alerts, next to what TriageMind had said."""
    rows = database.get_flow_decisions()
    if not rows:
        return
    st.header("Decisions on network alerts")
    clear = [r for r in rows if r["analyst_says"] != "cannot tell"]
    same = sum((r["analyst_says"] == "normal") == (r["tm_category"] == "Normal") for r in clear)
    against = sum(r["action"] == "close" and r["tm_category"] != "Normal" for r in rows)
    st.write(f"{len(rows)} saved. The analyst agreed with TriageMind on attack or normal in {same} of {len(clear)} clear answers, and closed {against} "
             f"alert{'' if against == 1 else 's'} that TriageMind calls an attack, each with a reason.")
    frame = pd.DataFrame([{"time (UTC)": r["created_at"][:16].replace("T", " "), "user": r["username"], "flow": r["flow_id"], "TriageMind": r["tm_category"],
                           "sure": r["tm_probability"], "severity": r["tm_severity"], "analyst says": ANALYST_WORDS.get(r["analyst_says"], r["analyst_says"]),
                           "action": ACTIONS.get(r["action"], r["action"]), "reason": r["reason"]} for r in rows])
    st.dataframe(frame, hide_index=True, width="stretch", column_config={"sure": st.column_config.NumberColumn(format="percent")})
    st.download_button("Export the decisions (CSV)", data=ui.csv_bytes(frame), file_name="triagemind_decisions.csv", mime="text/csv", icon=":material/download:")


def render_history() -> None:
    ui.page_header("Incident History", "Find a saved incident, open it, export the list or delete a record.")
    database = DatabaseManager()
    incidents = database.get_all_incidents()
    notice = st.session_state.pop("history_notice", None)
    if notice:
        st.success(notice)
    if not incidents:
        st.info("There are no saved incidents yet. Analyse a log on the New Incident page first.")
        _flow_decisions(database)
        return

    one, two, three = st.columns([1.4, 1, 1])
    text = one.text_input("Search title, ID or log text", placeholder="for example: ssh, 203.0.113.25", key="history_search").strip().lower()
    levels = [s for s in (*reversed(ui.SEVERITIES), "Informational") if any(i["severity"] == s for i in incidents)]
    severities = two.multiselect("Severity", levels, placeholder="All", key="history_severity")
    categories = three.multiselect("Category", sorted({i["category"] for i in incidents}), placeholder="All", key="history_category")
    shown = [i for i in incidents
             if (not text or text in f"{i['incident_id']} {i['title']} {i['raw_logs']}".lower())
             and (not severities or i["severity"] in severities) and (not categories or i["category"] in categories)]
    st.markdown(f"Showing **{len(shown)}** of **{len(incidents)}** saved incidents.")
    if not shown:
        st.info("Nothing matches these filters.")
        st.button("Clear the filters", on_click=_clear_filters)
        _flow_decisions(database)
        return

    frame = pd.DataFrame([{"severity": i["severity"], "title": i["title"], "category": i["category"], "confidence": i["confidence_score"],
                           "source": i["log_source"], "created": i["created_at"], "ID": i["incident_id"]} for i in shown])
    event = st.dataframe(frame, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="history_table",
                         column_config={"confidence": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
    rows = [r for r in event.selection.rows if r < len(shown)]
    left, right = st.columns([1, 3])
    left.download_button("Export this list (CSV)", data=ui.csv_bytes(frame), file_name="triagemind_incidents.csv",
                         mime="text/csv", icon=":material/download:", width="stretch")
    if not rows:
        right.caption("Tick a row to open it or delete it.")
    else:
        incident = shown[rows[0]]
        with st.container(border=True):
            st.markdown(f"**{ui.literal(incident['title'])}** &nbsp; {ui.badge(incident['severity'])}", unsafe_allow_html=True)
            st.write(ui.literal(incident["summary"]))
            open_, delete, _ = st.columns([1, 1, 2])
            open_.button("Open full analysis", type="primary", width="stretch", on_click=_open, args=(incident["incident_id"],))
            with delete.popover("Delete", icon=":material/delete:", width="stretch"):
                st.write("This removes the record from this computer. It cannot be undone.")
                sure = st.checkbox("Yes, delete it", key=f"confirm_delete_{incident['incident_id']}")
                if st.button("Delete this incident", disabled=not sure, key="delete_incident") and require("delete_incident"):
                    if database.delete_incident(incident["incident_id"]):
                        audit("incident_deleted", incident["incident_id"])
                        st.session_state["history_notice"] = f"Incident {incident['incident_id']} was deleted."
                        st.rerun()
                    st.error("It could not be deleted. It may already be gone.")

    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True, height="stretch"):
        ui.show(ui.severity_counts(Counter(i["severity"] for i in shown)), "Severity of the incidents shown")
    with right, st.container(border=True, height="stretch"):
        per_day = pd.DataFrame(sorted(Counter(i["created_at"][:10] for i in shown).items(), reverse=True)[:8], columns=["day", "incidents"])
        ui.show(ui.bars(per_day, "day", "incidents", fmt="d"), "Most recent days with incidents")
    _flow_decisions(database)
    ui.footer()
