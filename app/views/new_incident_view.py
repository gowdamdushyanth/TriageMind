"""TriageMind — New Incident View.

Supports:
- Offline rule-based security analysis
- Gemini AI analysis with MITRE ATT&CK retrieval
- Confidence-based human review
- Provisional operational risk assessment
- IOC extraction and MITRE technique display
- SQLite incident storage
"""

import streamlit as st

from src.database.db_manager import DatabaseManager
from src.triage.parser import LogTriageParser
from src.ai.gemini_client import GeminiTriageClient
from src.risk.abstention import (
    ABSTENTION_MESSAGE,
    check_abstention,
    highest_mapping_confidence,
)
from src.risk.risk_assessment import assess_risk_components
from src.ai.grounding_verifier_v2 import is_high_impact_action


CONFIDENCE_THRESHOLD = 0.70


@st.cache_resource
def get_gemini_client():
    """Cache the Gemini client to avoid reloading the retrieval model."""
    return GeminiTriageClient()


def _display_risk_assessment(logs, severity, confidence, category):
    """Display the provisional risk assessment without replacing AI severity."""

    st.markdown("---")
    st.subheader("Provisional Operational Risk Assessment")

    try:
        assessment = assess_risk_components(
            logs=logs,
            severity=severity,
            confidence=confidence,
            category=category,
        )
    except (ValueError, TypeError) as error:
        st.error(f"Risk assessment could not be calculated: {error}")
        return

    result = assessment.result
    components = assessment.components

    st.warning(
        "Research prototype: this score uses provisional keyword-based "
        "heuristics and unvalidated weights. It is not a validated "
        "probability of attack or a substitute for analyst judgment."
    )

    score_col, band_col = st.columns(2)

    with score_col:
        st.metric("Calculated Risk Score", f"{result.score * 100:.1f}/100")

    with band_col:
        st.metric("Calculated Risk Band", result.severity)

    st.caption(
        "This calculated risk band is separate from the AI/offline "
        "analysis severity shown above."
    )

    st.markdown("### Risk Components")

    component_rows = [
        ("Attack probability proxy", components.attack_probability),
        ("Consequence", components.consequence),
        ("Exploitability", components.exploitability),
        ("Impact", components.impact),
        ("Threat intensity", components.threat_intensity),
    ]

    for label, value in component_rows:
        st.progress(float(value), text=f"{label}: {value:.2f} / 1.00")

    st.markdown("### Component Evidence")

    for component_name, evidence_items in assessment.evidence.items():
        with st.expander(component_name.replace("_", " ").title()):
            for item in evidence_items:
                st.markdown(f"- {item}")

    st.markdown("### Risk Model Details")

    st.write(
        "**Formula:** R(x) = 0.30Pₐ + 0.20Cₐ + 0.15Eₓ + "
        "0.20Iₚ + 0.15Tᵢ"
    )

    st.write(f"**Weights:** {result.weights}")
    st.write(f"**Provisional assessment:** {assessment.is_provisional}")

    with st.expander("Risk Assessment Limitations"):
        for limitation in assessment.limitations:
            st.markdown(f"- {limitation}")


def render_new_incident() -> None:
    """Render the incident-analysis form and results."""

    st.title("🔎 Analyze a New Incident")

    st.write(
        "Submit security logs for preliminary analysis. "
        "Choose local rule-based analysis or Gemini AI analysis."
    )

    st.info(
        "Security logs sent to Gemini are processed by Google's API. "
        "Do not submit sensitive production logs unless you are "
        "authorized to share them with the external service."
    )

    st.divider()

    # ---------------------------------------------------------
    # INCIDENT INPUT FORM
    # ---------------------------------------------------------
    with st.form("new_incident_form"):

        title = st.text_input(
            "Incident Title",
            placeholder="Example: Suspicious SSH Login Attempts",
        )

        col1, col2 = st.columns(2)

        with col1:
            category = st.selectbox(
                "Incident Category",
                [
                    "Authentication",
                    "Malware",
                    "Suspicious Execution",
                    "Network Activity",
                    "Phishing",
                    "Other",
                ],
            )

        with col2:
            log_source = st.selectbox(
                "Log Source",
                [
                    "Linux Authentication Logs",
                    "Windows Security Logs",
                    "Firewall Logs",
                    "Endpoint Detection",
                    "Network Monitoring",
                    "Other",
                ],
            )

        st.markdown("### Security Logs")

        use_sample = st.checkbox(
            "Load sample authentication logs",
            value=False,
        )

        sample_logs = (
            "Failed password for invalid user admin "
            "from 203.0.113.25 port 5222 ssh2\n"
            "Failed password for root from 203.0.113.25 "
            "port 5223 ssh2\n"
            "Authentication failure for user test"
        )

        logs = st.text_area(
            "Paste your security logs here",
            value=sample_logs if use_sample else "",
            height=220,
            placeholder="Paste one or more security log entries here...",
        )

        analysis_mode = st.radio(
            "Analysis Method",
            options=[
                "Offline Analysis",
                "Gemini AI Analysis",
            ],
            index=0,
            horizontal=True,
            help=(
                "Offline Analysis uses local rules. Gemini AI Analysis "
                "sends the submitted logs to Google's Gemini API."
            ),
        )

        retrieval_labels = {
            "Semantic (Sentence-BERT)": "semantic",
            "Hybrid (alpha-weighted)": "hybrid",
            "Hybrid (reciprocal-rank fusion)": "rrf",
            "Lexical (keyword overlap)": "keyword",
        }
        retrieval_label = st.selectbox(
            "MITRE ATT&CK retrieval method",
            options=list(retrieval_labels),
            index=0,
            help=(
                "Select how candidate techniques are retrieved. Alpha-weighted "
                "fusion follows the synopsis; its default alpha is exploratory "
                "until selected on a labelled validation set. This setting is "
                "used only for Gemini AI Analysis."
            ),
        )
        retrieval_alpha = st.slider(
            "Semantic weight α for weighted hybrid",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help=(
                "This exploratory setting is not calibrated or selected from "
                "a held-out evaluation set. It applies only when weighted "
                "hybrid retrieval is selected."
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

        submitted = st.form_submit_button(
            "Analyze Incident",
            use_container_width=True,
        )

    if not submitted:
        return

    # ---------------------------------------------------------
    # INPUT VALIDATION
    # ---------------------------------------------------------
    if not title.strip():
        st.error("Please enter an incident title.")
        return

    if not logs.strip():
        st.error("Please provide security logs for analysis.")
        return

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
        confidence = float(
            getattr(report, "confidence_score", 0.0)
        )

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

        # -----------------------------------------------------
        # SAVE INCIDENT — preserve existing database behavior
        # -----------------------------------------------------
        database = DatabaseManager()
        saved = database.save_incident(report)

        # -----------------------------------------------------
        # ANALYSIS RESULTS
        # -----------------------------------------------------
        if getattr(report, "is_demo_mode", False):
            st.success(f"{analysis_mode} completed successfully.")
        else:
            st.warning(
                "Gemini output generated. Human review is required; the output "
                "has not been semantically verified."
            )

        st.subheader("Analysis Results")

        if getattr(report, "is_demo_mode", False):
            st.caption("Analysis method: Offline rule-based analysis")
        else:
            st.caption("Analysis method: Gemini AI")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Analysis Severity" if getattr(report, "is_demo_mode", False) else "Model Severity (unverified)",
                getattr(report, "severity", "Unknown"),
            )

        with col2:
            st.metric(
                "Confidence" if getattr(report, "is_demo_mode", False) else "Model confidence (uncalibrated)",
                f"{confidence:.0%}",
            )

        with col3:
            iocs = getattr(report, "iocs", None)

            ipv4_addresses = (
                getattr(iocs, "ipv4_addresses", []) or []
            )
            domains = getattr(iocs, "domains", []) or []
            file_hashes = getattr(iocs, "file_hashes", []) or []

            indicator_count = (
                len(ipv4_addresses)
                + len(domains)
                + len(file_hashes)
            )

            st.metric("Indicators Found", indicator_count)

        # -----------------------------------------------------
        # HUMAN REVIEW STATUS
        # -----------------------------------------------------
        st.markdown("### Review Status")

        if not getattr(report, "is_demo_mode", True):
            st.error(
                "**REVIEW REQUIRED — semantic support has not been verified.** "
                "The system checks response structure and source-reference IDs; "
                "it does not prove that claims follow from the evidence. Do not "
                "treat the displayed severity as independently validated."
            )

        if abstention is None:
            st.warning(
                f"**{ABSTENTION_MESSAGE}**\n\n"
                "No candidate technique has an explicit mapping-confidence "
                "value, so this workflow cannot clear the MITRE mapping for "
                "review. Retrieval similarity scores are rankings, not "
                "probabilities."
            )
        elif abstention.review_required:
            st.warning(
                f"**{abstention.message}**\n\n"
                f"Highest mapping confidence ({mapping_confidence:.0%}) is below the "
                f"provisional threshold ({abstention.threshold:.0%}). "
                "Verify the evidence and ATT&CK mappings "
                "manually before taking consequential action."
            )
        else:
            st.info(
                f"The model-reported mapping confidence ({mapping_confidence:.0%}) "
                f"meets the provisional {abstention.threshold:.0%} threshold. "
                "This threshold is uncalibrated and does not clear the mandatory "
                "semantic human review."
            )

        st.caption(
            "Mapping confidence is model-reported and has not been calibrated "
            "against an independently labelled validation set. It is not a "
            "validated probability or an approval to take action."
        )

        # -----------------------------------------------------
        # PROVISIONAL RISK ASSESSMENT
        # -----------------------------------------------------
        _display_risk_assessment(
            logs=logs,
            severity=getattr(report, "severity", "Informational"),
            confidence=confidence,
            category=category,
        )

        # -----------------------------------------------------
        # INCIDENT SUMMARY
        # -----------------------------------------------------
        st.markdown("### Incident Summary")
        st.write(
            getattr(report, "summary", "")
            or "No summary was returned."
        )

        # -----------------------------------------------------
        # OBSERVED EVIDENCE
        # -----------------------------------------------------
        st.markdown("### Observed Evidence")
        evidence_items = (
            getattr(report, "observed_evidence", None) or []
        )

        if evidence_items:
            for evidence in evidence_items:
                st.markdown(f"- {evidence}")
        else:
            st.write("No evidence items were returned.")

        # -----------------------------------------------------
        # POSSIBLE EXPLANATIONS
        # -----------------------------------------------------
        st.markdown("### Possible Explanations")
        hypotheses = getattr(report, "ai_hypotheses", None) or []

        if hypotheses:
            for hypothesis in hypotheses:
                st.markdown(f"- {hypothesis}")
        else:
            st.write("No hypotheses were returned.")

        # -----------------------------------------------------
        # EXTRACTED INDICATORS
        # -----------------------------------------------------
        st.markdown("### Extracted Indicators")

        ioc_col1, ioc_col2 = st.columns(2)

        with ioc_col1:
            st.write("**Candidate IP Addresses**")

            if ipv4_addresses:
                st.code("\n".join(map(str, ipv4_addresses)))
            else:
                st.write("None found.")

            st.write("**Candidate Domains**")

            if domains:
                st.code("\n".join(map(str, domains)))
            else:
                st.write("None found.")

        with ioc_col2:
            st.write("**Candidate File Hashes**")

            if file_hashes:
                st.code("\n".join(map(str, file_hashes)))
            else:
                st.write("None found.")

            st.write("**MITRE ATT&CK Candidate Mappings**")
            mappings = getattr(report, "mitre_mappings", None) or []

            if mappings:
                for mapping in mappings:
                    if isinstance(mapping, dict):
                        technique_id = (
                            mapping.get("technique_id")
                            or mapping.get("id")
                            or "Unknown ID"
                        )
                        technique_name = (
                            mapping.get("name")
                            or mapping.get("technique_name")
                            or "Unknown technique"
                        )
                        evidence_text = (
                            mapping.get("evidence")
                            or mapping.get("description")
                            or "Candidate technique; requires verification."
                        )
                        retrieval_score = mapping.get("retrieval_score")
                        mapping_confidence_value = mapping.get("confidence")
                        retrieval_method_value = mapping.get("retrieval_method")
                        retrieval_alpha_value = mapping.get("retrieval_alpha")
                    else:
                        technique_id = getattr(
                            mapping,
                            "technique_id",
                            getattr(mapping, "id", "Unknown ID"),
                        )
                        technique_name = getattr(
                            mapping,
                            "name",
                            getattr(mapping, "technique_name", "Unknown technique"),
                        )
                        evidence_text = getattr(
                            mapping,
                            "evidence",
                            "Candidate technique; requires verification.",
                        )
                        retrieval_score = getattr(mapping, "retrieval_score", None)
                        mapping_confidence_value = getattr(mapping, "confidence", None)
                        retrieval_method_value = getattr(mapping, "retrieval_method", None)
                        retrieval_alpha_value = getattr(mapping, "retrieval_alpha", None)

                    st.markdown(f"**{technique_id}** — {technique_name}")
                    st.caption(str(evidence_text))

                    if retrieval_method_value:
                        st.caption(f"Retrieval method: {retrieval_method_value}")
                    if isinstance(retrieval_alpha_value, (int, float)):
                        st.caption(f"Weighted-hybrid semantic α: {retrieval_alpha_value:.2f}")
                    if isinstance(retrieval_score, (int, float)):
                        st.caption(
                            f"Retrieval similarity/rank score: {retrieval_score:.3f}"
                        )
                    if isinstance(mapping_confidence_value, (int, float)):
                        st.caption(
                            "Model-reported mapping confidence: "
                            f"{mapping_confidence_value:.0%} (uncalibrated)"
                        )
            else:
                st.write("No candidate mappings produced.")

        # -----------------------------------------------------
        # RECOMMENDED ACTIONS
        # -----------------------------------------------------
        st.markdown("### Recommended Actions")
        actions = getattr(report, "recommended_actions", None) or []

        if actions:
            for action in actions:
                st.markdown(f"- {action}")
                if is_high_impact_action(action):
                    st.warning(
                        "This action may be consequential. It requires explicit "
                        "human approval and is not executed by TriageMind."
                    )
        else:
            st.write("No recommended actions were returned.")

        # -----------------------------------------------------
        # ORIGINAL LOGS
        # -----------------------------------------------------
        with st.expander("View Original Security Logs"):
            st.code(
                getattr(report, "raw_logs", None) or logs,
                language=None,
            )

        # -----------------------------------------------------
        # ANALYSIS LIMITATIONS
        # -----------------------------------------------------
        with st.expander("Analysis Limitations"):
            limitations = getattr(report, "limitations", None) or []

            if limitations:
                for limitation in limitations:
                    st.markdown(f"- {limitation}")
            else:
                st.write("No limitations were provided.")

        # -----------------------------------------------------
        # DATABASE SAVE STATUS
        # -----------------------------------------------------
        if saved:
            st.success(
                "Report saved successfully. "
                f"Incident ID: {report.incident_id}"
            )
        else:
            st.error(
                "Analysis completed, but the report could not "
                "be saved to the database."
            )

    except ValueError as error:
        st.error(f"Could not analyze the logs: {error}")

    except Exception as error:
        st.error(
            f"{analysis_mode} failed. Check the error details below."
        )
        st.code(f"{type(error).__name__}: {error}")

        print(
            f"[New Incident View] Unexpected error: "
            f"{type(error).__name__}: {error}"
        )
