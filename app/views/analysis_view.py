"""Incident Analysis: read one saved incident in full."""

import streamlit as st

from src.database.db_manager import DatabaseManager

from . import ui
from .incident import render_incident, review_notice


def _open_new_incident() -> None:
    st.session_state["nav"] = "New Incident"


def render_analysis() -> None:
    ui.page_header("Incident Analysis", "Read a saved incident: what was seen, what it could mean and what to do next.")
    database = DatabaseManager()
    incidents = {i["incident_id"]: i for i in database.get_all_incidents()}
    if not incidents:
        st.info("There are no saved incidents yet.")
        st.button("Analyse a log", type="primary", on_click=_open_new_incident)
        return
    if st.session_state.get("open_incident") not in incidents:
        st.session_state.pop("open_incident", None)
    chosen = st.selectbox("Select an incident", list(incidents), key="open_incident",
                          format_func=lambda i: f"{incidents[i]['title']}  |  {incidents[i]['severity']}  |  {incidents[i]['created_at']}  |  {i}")
    incident = incidents[chosen]
    st.header(incident["title"])
    left, middle, right = st.columns(3)
    left.metric("Severity", incident["severity"])
    middle.metric("Confidence", f"{incident['confidence_score']:.0%}")
    right.metric("Category", incident["category"])
    ui.chips([("ID", incident["incident_id"]), ("source", incident["log_source"]), ("created", incident["created_at"]),
              ("analysed by", "local rules" if incident["is_demo_mode"] else "Gemini")])
    review_notice(incident)
    render_incident(incident, "analysis")
    ui.footer()
