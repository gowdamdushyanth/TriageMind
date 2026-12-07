"""
Triage Mind — Settings and Capabilities View

Displays application status, current capabilities, and project information.
"""

import streamlit as st

from src.database.db_manager import DEFAULT_DB_PATH


def render_prototypes() -> None:
    """Render the application settings and capabilities page."""

    st.title("⚙️ Settings & Capabilities")

    st.caption(
        "Review the current implementation status and application configuration."
    )

    st.divider()

    # Current application status.
    st.subheader("Implementation Status")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### ✅ Offline Analysis")
        st.write(
            "The local rule-based engine can inspect submitted security logs, "
            "extract candidate indicators, and generate preliminary reports."
        )
        st.success("Implemented in the current development stage.")

    with col2:
        st.markdown("### 🔄 External AI Integration")
        st.write(
            "Gemini explains security events using retrieved MITRE "
            "ATT&CK evidence. Optional; requires an API key."
        )
        st.info("Implemented as a prototype; evaluation in progress.")

    st.divider()

    # Local database information.
    st.subheader("Database Configuration")

    st.write(
        "Incident reports are stored locally using Python's built-in SQLite "
        "database engine."
    )

    st.code(str(DEFAULT_DB_PATH), language="text")

    if DEFAULT_DB_PATH.exists():
        st.success("The database file currently exists.")
    else:
        st.info(
            "The database file will be created automatically when the "
            "database manager is initialized."
        )

    st.divider()

    # Technology stack.
    st.subheader("Technology Stack")

    technologies = [
        {
            "Component": "Python",
            "Purpose": "Application logic and incident analysis",
            "Status": "Implemented",
        },
        {
            "Component": "Streamlit",
            "Purpose": "Interactive web interface",
            "Status": "Implemented",
        },
        {
            "Component": "SQLite",
            "Purpose": "Local incident storage",
            "Status": "Implemented",
        },
        {
            "Component": "Rule-Based Engine",
            "Purpose": "Offline security-log analysis",
            "Status": "Implemented",
        },
        {
            "Component": "External LLM",
            "Purpose": "AI-assisted interpretation",
            "Status": "Prototype (not yet evaluated)",
        },
        {
            "Component": "MITRE ATT&CK Enrichment",
            "Purpose": "Expanded threat-technique mapping",
            "Status": "Prototype (not yet evaluated)",
        },
        {
            "Component": "RAG Knowledge Retrieval",
            "Purpose": "Retrieve relevant security knowledge",
            "Status": "Prototype (not yet evaluated)",
        },
    ]

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    # Project information.
    st.subheader("About Triage Mind")

    st.markdown(
        """
        **Triage Mind** is an educational cybersecurity project designed
        to support the preliminary investigation of security incidents.

        Its intended workflow is:

        1. Collect security log text.
        2. Extract candidate indicators of compromise.
        3. Apply local rules to identify suspicious patterns.
        4. Generate a structured preliminary incident report.
        5. Store reports for later review.
        6. Extend the system with AI-assisted interpretation and
           knowledge retrieval in later development stages.
        """
    )

    st.warning(
        "This application is a demonstration tool. Its results may contain "
        "false positives or miss suspicious activity. Validate findings "
        "before making security decisions."
    )

    st.markdown(
        """
        <div class="soc-footer">
            Triage Mind | Educational Cybersecurity Project
        </div>
        """,
        unsafe_allow_html=True,
    )