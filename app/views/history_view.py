"""
Triage Mind — Incident History View

Displays, searches, filters, and manages saved incident records.
"""

import pandas as pd
import streamlit as st

from src.database.db_manager import DatabaseManager


def render_history() -> None:
    """Render the saved incident history page."""

    st.title("🗂️ Incident History")
    st.caption(
        "Search, filter, and review previously recorded security incidents."
    )

    database = DatabaseManager()
    incidents = database.get_all_incidents()

    if not incidents:
        st.info(
            "No incident records are available yet. "
            "Analyze a security log from the New Incident page first."
        )
        return

    st.divider()

    # Search and filter controls.
    st.subheader("Search and Filter")

    col1, col2, col3 = st.columns(3)

    with col1:
        search_text = st.text_input(
            "Search by title or incident ID",
            placeholder="Enter a title or ID...",
        ).strip().lower()

    with col2:
        severity_options = [
            "All",
            "Critical",
            "High",
            "Medium",
            "Low",
            "Informational",
        ]

        selected_severity = st.selectbox(
            "Filter by Severity",
            severity_options,
        )

    with col3:
        categories = sorted(
            {incident["category"] for incident in incidents}
        )

        selected_category = st.selectbox(
            "Filter by Category",
            ["All"] + categories,
        )

    # Apply filters.
    filtered_incidents = []

    for incident in incidents:

        searchable_text = (
            incident["incident_id"] + " " + incident["title"]
        ).lower()

        if search_text and search_text not in searchable_text:
            continue

        if (
            selected_severity != "All"
            and incident["severity"] != selected_severity
        ):
            continue

        if (
            selected_category != "All"
            and incident["category"] != selected_category
        ):
            continue

        filtered_incidents.append(incident)

    st.divider()

    st.subheader("Incident Records")

    st.write(
        f"Showing **{len(filtered_incidents)}** of "
        f"**{len(incidents)}** saved incidents."
    )

    if not filtered_incidents:
        st.warning(
            "No incidents match your search and filter settings."
        )
        return

    # Convert the results into a table.
    table_rows = []

    for incident in filtered_incidents:
        table_rows.append(
            {
                "Incident ID": incident["incident_id"],
                "Title": incident["title"],
                "Category": incident["category"],
                "Severity": incident["severity"],
                "Confidence": (
                    f"{incident['confidence_score'] * 100:.0f}%"
                ),
                "Log Source": incident["log_source"],
                "Created At": incident["created_at"],
            }
        )

    dataframe = pd.DataFrame(table_rows)

    st.dataframe(
        dataframe,
        use_container_width=True,
        hide_index=True,
    )

    # Expandable incident details.
    st.divider()
    st.subheader("Review an Incident")

    incident_labels = {
        (
            f"{incident['incident_id']} | "
            f"{incident['title']} | "
            f"{incident['severity']}"
        ): incident["incident_id"]
        for incident in filtered_incidents
    }

    selected_label = st.selectbox(
        "Choose an incident to review",
        options=list(incident_labels.keys()),
        key="history_incident_selector",
    )

    selected_id = incident_labels[selected_label]
    selected_incident = database.get_incident_by_id(selected_id)

    if selected_incident:
        with st.expander("View Selected Incident Details"):
            st.write(f"**Title:** {selected_incident['title']}")
            st.write(f"**ID:** {selected_incident['incident_id']}")
            st.write(f"**Severity:** {selected_incident['severity']}")
            st.write(f"**Summary:** {selected_incident['summary']}")

            st.markdown("**Observed Evidence**")

            for evidence in selected_incident["observed_evidence"]:
                st.markdown(f"- {evidence}")

            st.markdown("**Recommended Actions**")

            for action in selected_incident["recommended_actions"]:
                st.markdown(f"- {action}")

            with st.expander("Original Security Logs"):
                st.code(selected_incident["raw_logs"])

    # Deletion is a separate action.
    st.divider()
    st.subheader("Delete an Incident")

    st.warning(
        "Deleting a record is permanent for this local database. "
        "Export or retain any report you need before deleting it."
    )

    incident_to_delete = st.selectbox(
        "Select an incident to delete",
        options=list(incident_labels.keys()),
        key="delete_incident_selector",
    )

    confirm_delete = st.checkbox(
        "I understand that deleting this incident removes its saved record.",
        key="confirm_delete_incident",
    )

    if st.button(
        "Delete Selected Incident",
        type="secondary",
        disabled=not confirm_delete,
    ):
        incident_id = incident_labels[incident_to_delete]

        if database.delete_incident(incident_id):
            st.success(
                f"Incident {incident_id} was deleted successfully."
            )
            st.rerun()
        else:
            st.error(
                "The incident could not be deleted. "
                "It may already have been removed."
            )