"""
Triage Mind — Incident Analysis View

Allows users to inspect previously saved incident reports.
"""

import streamlit as st

from src.database.db_manager import DatabaseManager
from src.ai.grounding_verifier_v2 import is_high_impact_action


def render_analysis() -> None:
    """Render the detailed view for a saved incident."""

    st.title("📋 Incident Analysis")
    st.caption("Inspect previously analyzed and saved security incidents.")

    database = DatabaseManager()
    incidents = database.get_all_incidents()

    if not incidents:
        st.info(
            "No saved incidents are available yet. "
            "Analyze a security log using the New Incident page first."
        )
        return

    # Create readable labels for the incident selector.
    incident_options = {
        (
            f"{incident['incident_id']} | "
            f"{incident['title']} | "
            f"{incident['severity']}"
        ): incident["incident_id"]
        for incident in incidents
    }

    selected_label = st.selectbox(
        "Select an incident",
        options=list(incident_options.keys()),
    )

    selected_id = incident_options[selected_label]
    incident = database.get_incident_by_id(selected_id)

    if incident is None:
        st.error("The selected incident could not be retrieved.")
        return

    st.divider()

    # Incident overview.
    st.subheader(incident["title"])

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Severity", incident["severity"])

    with col2:
        st.metric(
            "Confidence",
            f"{incident['confidence_score'] * 100:.0f}%",
        )

    with col3:
        st.metric("Incident ID", incident["incident_id"])

    st.caption(f"Created: {incident['created_at']}")

    st.write(f"**Category:** {incident['category']}")
    st.write(f"**Log source:** {incident['log_source']}")

    if incident["is_demo_mode"]:
        st.warning(
            "This report was generated in demonstration mode. "
            "Validate the findings before taking action."
        )
    else:
        st.error(
            "REVIEW REQUIRED: this AI-generated report has not had its semantic "
            "claims independently verified. Model severity and confidence are "
            "not validated ground truth."
        )

    # Summary.
    st.divider()
    st.subheader("Incident Summary")
    st.write(incident["summary"])

    # Evidence.
    st.subheader("Observed Evidence")

    if incident["observed_evidence"]:
        for evidence in incident["observed_evidence"]:
            st.markdown(f"- {evidence}")
    else:
        st.write("No evidence items were recorded.")

    # Hypotheses.
    st.subheader("Possible Explanations")

    if incident["ai_hypotheses"]:
        for hypothesis in incident["ai_hypotheses"]:
            st.markdown(f"- {hypothesis}")
    else:
        st.write("No hypotheses were recorded.")

    # Extracted indicators.
    st.divider()
    st.subheader("Extracted Indicators")

    iocs = incident["iocs"]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Candidate IP Addresses**")

        ips = iocs.get("ipv4_addresses", [])

        if ips:
            st.code("\n".join(ips))
        else:
            st.write("None found.")

        st.markdown("**Candidate Domains**")

        domains = iocs.get("domains", [])

        if domains:
            st.code("\n".join(domains))
        else:
            st.write("None found.")

    with col2:
        st.markdown("**Candidate File Hashes**")

        hashes = iocs.get("file_hashes", [])

        if hashes:
            st.code("\n".join(hashes))
        else:
            st.write("None found.")

        st.markdown("**Commands**")

        commands = iocs.get("commands", [])

        if commands:
            st.code("\n".join(commands))
        else:
            st.write("None recorded.")

        # MITRE ATT&CK candidate mappings.
    st.divider()
    st.subheader("MITRE ATT&CK Candidate Mappings")

    mappings = incident["mitre_mappings"]

    if mappings:
        for mapping in mappings:
            technique_id = mapping.get("technique_id", "Unknown")
            technique_name = (
                mapping.get("name")
                or mapping.get("technique_name")
                or "Unknown technique"
            )
            description = mapping.get("description")
            status = mapping.get(
                "status",
                "Status not recorded",
            )
            matched_keywords = mapping.get("matched_keywords", [])

            with st.container(border=True):
                st.markdown(
                    f"### {technique_id} — {technique_name}"
                )

                st.caption(status)

                if description:
                    st.markdown("**Description**")
                    st.write(description)

                if matched_keywords:
                    st.markdown("**Matched Keywords**")
                    st.code(", ".join(matched_keywords))

                st.caption(
                    "This is a preliminary, rule-based candidate mapping. "
                    "Validate it against the original evidence."
                )
    else:
        st.info("No candidate mappings were recorded.")
    # Recommendations.
    st.divider()
    st.subheader("Recommended Actions")

    if incident["recommended_actions"]:
        for action in incident["recommended_actions"]:
            st.markdown(f"- {action}")
            if is_high_impact_action(action):
                st.warning(
                    "This action may be consequential. Human approval is required; "
                    "the application does not execute it."
                )
    else:
        st.write("No recommendations were recorded.")

    # Original logs and limitations.
    with st.expander("View Original Security Logs"):
        st.code(incident["raw_logs"])

    with st.expander("Analysis Limitations"):
        for limitation in incident["limitations"]:
            st.markdown(f"- {limitation}")
