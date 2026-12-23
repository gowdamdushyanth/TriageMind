"""TriageMind: entry point, page navigation and sidebar."""

import importlib
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from styles import get_soc_css  # noqa: E402

# Page name -> (module, function, icon). A page's module is imported when it is first opened, so the Dashboard does not
# wait for the machine-learning libraries of the other pages.
PAGES = {
    "Dashboard": ("views.dashboard_view", "render_dashboard", "space_dashboard"),
    "Network Flow Classifier": ("views.network_flow_view", "render_network_flow_classifier", "lan"),
    "Research Results": ("views.results_view", "render_results", "monitoring"),
    "Severity Framework": ("views.severity_framework_view", "render_severity_framework", "speed"),
    "New Incident": ("views.new_incident_view", "render_new_incident", "add_circle"),
    "Incident Analysis": ("views.analysis_view", "render_analysis", "description"),
    "Incident History": ("views.history_view", "render_history", "history"),
    "Settings & Capabilities": ("views.settings_view", "render_settings", "settings"),
}
SHIELD = ('<svg width="30" height="34" viewBox="0 0 30 34" aria-hidden="true"><path d="M15 1 28 5.5v11C28 25 22.4 30.6 15 33 7.6 30.6 2 25 2 16.500v-11z" '
          'fill="#16294a" stroke="#338ced" stroke-width="2"/><path d="m9 17 4.500 4.500L21.500 12" fill="none" stroke="#e8eef7" '
          'stroke-width="2.600" stroke-linecap="round" stroke-linejoin="round"/></svg>')

st.set_page_config(page_title="TriageMind | Cybersecurity alert triage", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(get_soc_css(), unsafe_allow_html=True)


def main() -> None:
    """Render the sidebar and the chosen page. The address keeps ?page=, so a page can be bookmarked or shared."""
    from views.access import sidebar_badge, sign_in_gate

    sign_in_gate()  # on unless started with TRIAGEMIND_SIGN_IN=off (src/security/access.py)
    if "nav" not in st.session_state:
        wanted = st.query_params.get("page", "")
        st.session_state["nav"] = wanted if wanted in PAGES else "Dashboard"

    with st.sidebar:
        st.markdown(f'<div class="tm-brand">{SHIELD}<div><b>TriageMind</b><span>Cybersecurity alert triage</span></div></div>',
                    unsafe_allow_html=True)
        page = st.radio("NAVIGATION", list(PAGES), key="nav", label_visibility="collapsed", width="stretch",
                        format_func=lambda name: f":material/{PAGES[name][2]}: {name}")
        from src.ai.live_generator import gemini_configured

        gemini = gemini_configured()
        st.markdown('<div class="tm-state"><span class="tm-dot"></span>Offline analysis ready<br>'
                    f'<span class="tm-dot{"" if gemini else " off"}"></span>'
                    + ("Gemini ready, asks before each run" if gemini else "Gemini off: no key in .env") + "</div>",
                    unsafe_allow_html=True)
        st.caption("Research prototype. An analyst makes every decision.")
        sidebar_badge()

    if st.query_params.get("page") != page:
        st.query_params["page"] = page
    module, function, _ = PAGES[page]
    getattr(importlib.import_module(module), function)()


if __name__ == "__main__":
    main()
