"""TriageMind — New Incident View.

Supports:
- Offline rule-based security analysis
- Gemini AI analysis with MITRE ATT&CK retrieval
- Confidence-based human review
- Provisional operational risk assessment
- IOC extraction and MITRE technique display
- SQLite incident storage
"""

import pandas as pd
import streamlit as st

from src.database.db_manager import DatabaseManager
from src.triage.parser import LogTriageParser
from src.risk.abstention import (
    ABSTENTION_MESSAGE,
    check_abstention,
    highest_mapping_confidence,
)
from src.risk.risk_assessment import assess_risk_components
from src.ai.live_generator import gemini_configured
from src.pipeline.flow_triage import safe_error_detail
from src.triage.mitre_retrieval import load_retrieval_config

from . import data, ui
from .access import audit, require
from .incident import as_record, render_incident, review_notice


CONFIDENCE_THRESHOLD = 0.70
EXAMPLES = {
    "Failed logins": ("Repeated SSH login failures", "Authentication", "Linux Authentication Logs",
                      "Failed password for invalid user admin from 203.0.113.25 port 5222 ssh2\n"
                      "Failed password for root from 203.0.113.25 port 5223 ssh2\n"
                      "Authentication failure for user test"),
    "Encoded PowerShell": ("Encoded PowerShell started by Word", "Suspicious Execution", "Endpoint Detection",
                           "Process created: parent=WINWORD.EXE user=finance01\n"
                           "CommandLine: powershell -enc SQBFAFgAIAAoAE4AZQB3AC0ATwBiAGoAZQBjAHQA\n"
                           "Outbound connection to 198.51.100.7 (cdn.example.net)"),
    "Beacon alert": ("Possible C2 beacon", "Malware", "Network Monitoring",
                     "IDS alert: C2 beacon pattern, 60 s interval, 192.0.2.44 -> 198.51.100.23 (updates.example.org)\n"
                     "File hash 44d88612fea8a8f36de82e1278abb02f written to C:\\Users\\Public"),
}
CATEGORIES = ["Authentication", "Malware", "Suspicious Execution", "Network Activity", "Phishing", "Other"]
SOURCES = ["Linux Authentication Logs", "Windows Security Logs", "Firewall Logs", "Endpoint Detection", "Network Monitoring", "Other"]
# None = automatic: Gemini is offered only when GEMINI_API_KEY is configured.
# Tests may force True/False. Every live run also needs per-run user consent.
LIVE_GEMINI_ENABLED = None


def _live_gemini_available() -> bool:
    if LIVE_GEMINI_ENABLED is not None:
        return bool(LIVE_GEMINI_ENABLED)
    return gemini_configured()


@st.cache_resource
def get_gemini_client():
    """Cache the Gemini client to avoid reloading the retrieval model."""
    from src.ai.gemini_client import GeminiTriageClient  # slow to import; needed only for a Gemini run

    return GeminiTriageClient(data.retriever())


def _similar_attacks(title: str, logs: str) -> list[dict]:
    """The five ATT&CK techniques whose descriptions and real examples are closest to the log lines. Nothing leaves this computer."""
    from src.retrieval.line_search import search_by_line

    found = search_by_line(data.retriever(), title, logs, top_k=5)
    return [{"technique_id": t["id"], "name": t["name"], "description": t["description"], "similar_example": t["similar_example"],
             "retrieval_method": "examples", "status": "Candidate from search; analyst validation required"} for t in found]


def _start_lines(result: dict) -> None:
    from src.retrieval.line_search import EACH, findings_by_line

    try:
        result["by_line"] = findings_by_line(data.retriever(), result["incident"]["title"], result["logs"], EACH)
    except Exception as error:  # noqa: BLE001 - without the search model the result above stays as it is
        result["by_line"] = type(error).__name__


def _render_lines(result: dict) -> None:
    """What every log line points to on its own. A planted line can add an entry here, but it cannot remove one."""
    from src.retrieval.line_search import EACH, MANY, blocks

    count = len(blocks(result["logs"], 10**9))
    if count < 2:
        return
    with st.expander("What each log line points to on its own"):
        st.caption(f"The suggestions above use all lines together. Somebody who can write into your logs could plant lines to push the right technique away. Here every line is searched alone, and its "
                   f"first {EACH} techniques are listed. A planted line can add an entry to this list, but it cannot remove one.")
        found = result.get("by_line")
        if found is None:
            st.button(f"Search {'each' if count <= MANY else 'all'} of the {count} lines", key="search_lines", on_click=_start_lines, args=(result,))
            return
        if isinstance(found, str):
            st.info(f"The ATT&CK search is not available here ({found}).")
            return
        st.dataframe(pd.DataFrame([{"technique": f"{t['id']} {t['name']}", "best place": t["best_rank"], "lines": len(t["lines"]), "first line that points to it": t["lines"][0][:300]} for t in found]),
                     hide_index=True, width="stretch", height="content" if len(found) <= 15 else 560)
        st.caption(f"{len(found)} techniques from {count} different lines, in the order of the log. These are suggestions from a search, not findings."
                   + (f" The log has more than {MANY} different lines, so neighbouring lines were searched together. A planted line can then still hide a real one." if count > MANY else ""))


def _display_risk_assessment(logs, severity, confidence, category, category_criticality=None):
    """Show the keyword-based risk score next to, never instead of, the analysis severity."""

    if category_criticality is None:
        st.warning("No risk score was calculated, because you did not give a category criticality (C_A). An unknown value is not treated as zero.")
        return
    try:
        assessment = assess_risk_components(logs=logs, severity=severity, confidence=confidence, category=category,
                                            category_criticality=category_criticality)
    except (ValueError, TypeError) as error:
        st.error(f"Risk assessment could not be calculated: {error}")
        return
    result, components = assessment.result, assessment.components
    left, right = st.columns(2)
    left.metric("Calculated Risk Score", f"{result.score * 100:.1f}/100")
    right.metric("Calculated Risk Band", result.severity)
    st.caption("Separate from the analysis severity above. It uses simple keyword rules and the synopsis's starting weights, which were not "
               "validated for logs. Network alerts use the tested score on the Network Flow page.")
    values = (("Attack probability proxy", components.attack_probability), ("Category criticality (yours)", components.category_criticality),
              ("Exploitability", components.exploitability), ("Persistence / impact proxy", components.impact),
              ("Threat intensity", components.threat_intensity))
    frame = pd.DataFrame([{"part": f"{name} × {weight:.2f}", "adds": value * weight, "value": value}
                          for (name, value), weight in zip(values, result.weights)])
    ui.show(ui.bars(frame, "part", "adds", title="adds to the score", tooltip=["part", "value", "adds"]))
    with st.expander("Evidence behind each part"):
        for name, items in assessment.evidence.items():
            st.markdown(f"**{name.replace('_', ' ').capitalize()}**")
            for item in items:
                st.markdown("- " + ui.literal(item).replace("\n", " "))
    with st.expander("Limits of this score"):
        for limitation in assessment.limitations:
            st.markdown(f"- {limitation}")


def _use_example() -> None:
    chosen = st.session_state.get("incident_example")
    if chosen:
        title, category, source, logs = EXAMPLES[chosen]
        st.session_state.update(incident_title=title, incident_category=category, incident_source=source, incident_logs=logs)


def _render_result(result: dict) -> None:
    incident, offline = result["incident"], bool(result["incident"]["is_demo_mode"])
    st.header("Result")
    if not offline:
        st.warning("Gemini has answered. Human review is required before anyone acts on it.")
    if result["saved"]:
        st.success(f"Report saved successfully. Incident ID: {incident['incident_id']}")
    else:
        st.error("The analysis finished, but the report could not be saved to the database.")
    iocs = incident["iocs"]
    left, middle, right = st.columns(3)
    left.metric("Analysis Severity" if offline else "Model Severity (unverified)", incident["severity"])
    middle.metric("Confidence" if offline else "Model confidence (uncalibrated)", f"{incident['confidence_score']:.0%}")
    right.metric("Indicators Found", sum(len(items) for items in iocs.values()))

    review_notice(incident)
    abstention = result["abstention"]
    if abstention is None:
        st.warning(f"**{ABSTENTION_MESSAGE}.** The suggested techniques carry no confidence value, so they cannot be cleared automatically.")
    elif abstention.review_required:
        st.warning(f"**{abstention.message}.** The highest mapping confidence ({result['mapping_confidence']:.0%}) is below the provisional "
                   f"threshold ({abstention.threshold:.0%}). Check the evidence and the techniques before acting.")
    else:
        st.info(f"The model's own mapping confidence ({result['mapping_confidence']:.0%}) meets the provisional {abstention.threshold:.0%} "
                "threshold. The threshold is not calibrated, so a person still has to review it.")
    render_incident(incident, "new")
    _render_lines(result)
    with st.expander("Risk score", expanded=result["criticality"] is not None):
        _display_risk_assessment(logs=result["logs"], severity=incident["severity"], confidence=incident["confidence_score"],
                                 category=result["category"], category_criticality=result["criticality"])


def render_new_incident() -> None:
    """Render the incident-analysis form and results."""

    ui.page_header("New Incident", "Paste a security log and get a first reading: indicators, possible explanations, ATT&CK techniques and next steps. "
                                   "The result is saved on this computer.")
    live_available = _live_gemini_available()
    retrieval_config = load_retrieval_config()

    # Outside the form, so choosing an example fills the form straight away.
    st.pills("Start from an example", list(EXAMPLES), key="incident_example", on_change=_use_example)

    with st.form("new_incident_form"):
        title = st.text_input("Incident Title", placeholder="Example: Suspicious SSH Login Attempts", key="incident_title")
        col1, col2 = st.columns(2)
        category = col1.selectbox("Incident Category", CATEGORIES, key="incident_category")
        log_source = col2.selectbox("Log Source", SOURCES, key="incident_source")
        logs = st.text_area("Paste your security logs here", height=200, placeholder="Paste one or more security log entries here...", key="incident_logs")
        analysis_options = (
            ["Offline Analysis", "Gemini AI Analysis"]
            if live_available
            else ["Offline Analysis"]
        )
        analysis_mode = st.radio(
            "Analysis Method",
            options=analysis_options,
            index=0,
            horizontal=True,
            help=(
                "Offline Analysis uses local rules on this machine. Gemini AI "
                "Analysis sends the logs and retrieved ATT&CK passages to "
                "Google's API."
            ),
        )

        criticality_options = ["Not specified"] + [f"{value / 10:.1f}" for value in range(11)]
        with st.expander("Optional: risk score"):
            category_criticality_selection = st.selectbox(
                "Attack-category criticality (C_A), if known", options=criticality_options, index=0,
                help="From 0.0 to 1.0, taken from your organisation's own rules. Do not guess it from the severity or the number of alerts. "
                     "Without it, no score is calculated.")
        with st.expander("Options for Gemini", expanded=False):
            if live_available:
                st.caption("Logs sent to Gemini are processed by Google and may cost money. Do not send logs you are not allowed to share.")
            else:
                st.caption("Gemini appears once GEMINI_API_KEY is set in the project's .env file.")
            retrieval_labels = {
                "Descriptions and real attack examples (best in our tests)": "examples",
                "Hybrid (BM25 + Sentence-BERT on descriptions)": "hybrid",
                "Semantic (Sentence-BERT)": "semantic",
                "Hybrid (reciprocal-rank fusion)": "rrf",
                "Lexical (keyword overlap)": "keyword",
            }
            retrieval_label = st.selectbox(
                "MITRE ATT&CK retrieval method",
                options=list(retrieval_labels),
                index=0,
                help=(
                    "How candidate techniques are found. The first choice was best on "
                    "841 detection rules that Splunk's security engineers wrote "
                    "(results/example_search_splunk_v1). Offline Analysis always uses it."
                ),
            )
            retrieval_alpha = st.slider(
                "Semantic weight α for weighted hybrid",
                min_value=0.0,
                max_value=1.0,
                value=float(retrieval_config["hybrid_alpha"]),
                step=0.05,
                help=(
                    "Default selected on development-split MRR; other values are "
                    "exploratory. Applies only when hybrid retrieval is selected."
                ),
            )

            archive_research_trace = st.checkbox(
                "Archive this Gemini run locally for research review",
                value=False,
                help=(
                    "When selected, the local archive includes the supplied logs, "
                    "full prompt, retrieved ATT&CK passages, raw response, and "
                    "validation outcome. This applies only to Gemini AI Analysis. "
                    "Use only with logs you are authorized to retain."
                ),
            )

            gemini_consent = st.checkbox(
                "I approve sending these logs to the Gemini API (Gemini AI Analysis only)",
                value=False,
                help="Before sending, IP, MAC and e-mail addresses and the values of user and host fields are replaced "
                     "by placeholders such as [IP-1]. The original logs stay on this computer.",
            )

        submitted = st.form_submit_button(
            "Analyze Incident",
            width="stretch",
            type="primary",
        )

    if not submitted:
        # Keep the last result on screen while the user reads tabs or downloads it.
        if "incident_result" in st.session_state:
            _render_result(st.session_state["incident_result"])
        ui.footer()
        return
    st.session_state.pop("incident_result", None)

    # ---------------------------------------------------------
    # INPUT VALIDATION
    # ---------------------------------------------------------
    if not title.strip():
        st.error("Please enter an incident title.")
        return

    if not logs.strip():
        st.error("Please provide security logs for analysis.")
        return

    if analysis_mode != "Offline Analysis" and not gemini_consent:
        st.warning(
            "Open Options for Gemini and tick the approval box, or choose "
            "Offline Analysis."
        )
        return

    if not require("triage"):
        return
    if analysis_mode != "Offline Analysis":
        if not require("use_llm"):
            return
        audit("llm_run_approved", title.strip()[:80], "Gemini, typed incident; addresses and names masked before sending")

    # ---------------------------------------------------------
    # INCIDENT ANALYSIS
    # ---------------------------------------------------------
    try:
        if analysis_mode == "Offline Analysis":
            with st.spinner("Analyzing security logs with local rules..."):
                report = LogTriageParser.analyze_offline(
                    title=title.strip(),
                    category=category,
                    log_source=log_source,
                    logs=logs,
                )
            # The search adds to the keyword rules; without its model or the ATT&CK file the rules still work.
            try:
                with st.spinner("Searching ATT&CK and real attack examples. The first search on a computer takes a minute or two..."):
                    report.mitre_mappings.extend(_similar_attacks(title.strip(), logs))
            except Exception as error:
                st.info(f"The ATT&CK search is not available here, so only the keyword rules were used ({type(error).__name__}).")
        else:
            with st.spinner(
                "Analyzing logs with Gemini AI and retrieving "
                "MITRE ATT&CK evidence..."
            ):
                client = get_gemini_client()

                report = client.analyze_logs(
                    title=title.strip(),
                    category=category,
                    log_source=log_source,
                    logs=logs,
                    retrieval_method=retrieval_labels[retrieval_label],
                    retrieval_alpha=retrieval_alpha,
                    archive_research_trace=archive_research_trace,
                )

        # -----------------------------------------------------
        # CONFIDENCE-BASED HUMAN REVIEW
        # -----------------------------------------------------
        mappings = getattr(report, "mitre_mappings", None) or []
        mapping_confidence = highest_mapping_confidence(mappings)
        abstention = (
            check_abstention(
                confidence=mapping_confidence,
                threshold=CONFIDENCE_THRESHOLD,
            )
            if mapping_confidence is not None
            else None
        )

        saved = require("save_incident") and DatabaseManager().save_incident(report)
        audit("incident_analysis", title.strip()[:80], analysis_mode)
        if saved:
            audit("incident_saved", getattr(report, "incident_id", ""))
        st.session_state["incident_result"] = {
            "incident": as_record(report), "mode": analysis_mode, "saved": saved, "mapping_confidence": mapping_confidence,
            "abstention": abstention, "category": category, "logs": logs,
            "criticality": None if category_criticality_selection == "Not specified" else float(category_criticality_selection)}
        _render_result(st.session_state["incident_result"])

    except ValueError as error:
        st.error(f"Could not analyze the logs: {ui.literal(error)}")

    except Exception as error:
        st.error(
            f"{analysis_mode} failed. Check the error details below."
        )
        st.code(safe_error_detail(error))

        print(
            f"[New Incident View] Unexpected error: "
            f"{safe_error_detail(error)}"
        )
