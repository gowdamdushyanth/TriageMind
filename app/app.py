"""
Triage Mind — Main Application

Entry point for the Streamlit cybersecurity incident triage platform.
"""

import sys
from pathlib import Path

import streamlit as st


# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# Import application components.
from styles import get_soc_css
from views.dashboard_view import render_dashboard
from views.new_incident_view import render_new_incident
from views.analysis_view import render_analysis
from views.history_view import render_history
from views.prototypes_view import render_prototypes
from views.network_flow_view import render_network_flow_classifier
from views.severity_framework_view import render_severity_framework


# Configure the Streamlit browser page.
st.set_page_config(
    page_title="Triage Mind | Cybersecurity Incident Triage",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Apply the shared dark cybersecurity theme.
st.markdown(
    get_soc_css(),
    unsafe_allow_html=True,
)


def main() -> None:
    """Render the application and its navigation."""

    # Sidebar branding.
    with st.sidebar:
        st.markdown(
            '<div class="brand-title">🛡️ TRIAGE MIND</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="brand-subtitle">'
            'Cybersecurity Incident Triage Platform'
            '</div>',
            unsafe_allow_html=True,
        )

        st.divider()

        # Navigation.
        selected_page = st.radio(
            "NAVIGATION",
            [
                "Dashboard",
                "New Incident",
                "Network Flow Classifier",
                "Incident Analysis",
                "Incident History",
                "Severity Framework",
                "Settings & Capabilities",
            ],
            index=0,
        )

        st.divider()

        st.caption("Analysis Modes")
        st.success("Offline rules or Gemini AI + MITRE retrieval")

        st.caption("Status")
        st.info("Research prototype under evaluation")

        st.divider()

        st.caption("Educational project — validate findings.")

    # Display the selected page.
    if selected_page == "Dashboard":
        render_dashboard()

    elif selected_page == "New Incident":
        render_new_incident()

    elif selected_page == "Network Flow Classifier":
        render_network_flow_classifier()

    elif selected_page == "Incident Analysis":
        render_analysis()

    elif selected_page == "Incident History":
        render_history()

    elif selected_page == "Settings & Capabilities":
        render_prototypes()

    elif selected_page == "Severity Framework":
        render_severity_framework()


if __name__ == "__main__":
    main()
