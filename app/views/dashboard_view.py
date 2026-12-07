"""
Triage Mind — Dashboard View

Displays incident statistics and recently analyzed incidents.
"""

import pandas as pd
import streamlit as st

from src.database.db_manager import DatabaseManager


def render_dashboard() -> None:
    """Render the main incident-monitoring dashboard."""

    st.title("🛡️ Triage Mind")
    st.caption(
        "AI-Assisted Cybersecurity Incident Triage and Analysis Platform"
    )

    st.divider()

    # Retrieve previously saved incidents from SQLite.
    database = DatabaseManager()
    incidents = database.get_all_incidents()

    # Calculate dashboard statistics.
    total_incidents = len(incidents)

    critical_incidents = sum(
        1 for incident in incidents
        if incident["severity"] == "Critical"
    )

    high_incidents = sum(
        1 for incident in incidents
        if incident["severity"] == "High"
    )

    medium_incidents = sum(
        1 for incident in incidents
        if incident["severity"] == "Medium"
    )

    # Display the statistics.
    st.subheader("Security Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Total Incidents",
            value=total_incidents,
        )

    with col2:
        st.metric(
            label="Critical Incidents",
            value=critical_incidents,
        )

    with col3:
        st.metric(
            label="High-Severity Incidents",
            value=high_incidents,
        )

    with col4:
        st.metric(
            label="Medium-Severity Incidents",
            value=medium_incidents,
        )

    st.divider()

    # Display recent incidents.
    st.subheader("Recent Incidents")

    if not incidents:
        st.info(
            "No incidents have been recorded yet. "
            "Use the New Incident section to analyze your first security log."
        )

    else:
        recent_incidents = incidents[:10]

        table_data = []

        for incident in recent_incidents:
            table_data.append(
                {
                    "Incident ID": incident["incident_id"],
                    "Title": incident["title"],
                    "Category": incident["category"],
                    "Severity": incident["severity"],
                    "Confidence": (
                        f"{incident['confidence_score'] * 100:.0f}%"
                    ),
                    "Created At": incident["created_at"],
                }
            )

        dataframe = pd.DataFrame(table_data)

        st.dataframe(
            dataframe,
            use_container_width=True,
            hide_index=True,
        )

    st.divider()

    # Explain the current processing mode.
    st.subheader("Analysis Engine")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🖥️ Offline Analysis")
        st.write(
            "Uses local rules to inspect submitted security logs, "
            "extract candidate indicators, and generate preliminary reports."
        )
        st.success("Available without an external AI API.")

    with col2:
        st.markdown("### 🤖 AI-Assisted Analysis")
        st.write(
            "Uses Google Gemini with retrieved MITRE ATT&CK evidence to "
            "explain security events. Suggested technique IDs are checked "
            "against the local ATT&CK corpus."
        )
        st.info(
            "Requires an API key; logs are sent to Google's API."
        )

    st.markdown(
        """
        <div class="soc-footer">
            Triage Mind | Educational Cybersecurity Project |
            Findings require analyst validation.
        </div>
        """,
        unsafe_allow_html=True,
    )