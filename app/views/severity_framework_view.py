"""Evidence-first severity framework used by the annotation study."""

import streamlit as st

from src.severity.rubric import IMPACT_DIMENSIONS, SEVERITY_LABELS


_BAND_SUMMARIES = {
    "LOW": "Evidence supports a failed/prevented event or a narrow, contained low-consequence effect.",
    "MEDIUM": "Evidence supports a real but limited incident with bounded impact and recovery.",
    "HIGH": "Evidence supports substantial harm, such as meaningful sensitive-data exposure, serious compromise, or significant disruption.",
    "CRITICAL": "Evidence supports exceptional, widespread, destructive, essential-service, or safety-critical harm.",
}


def render_severity_framework() -> None:
    """Explain the human reference rubric without auto-labeling incidents."""

    st.title("Evidence-Based Severity Framework")
    st.warning(
        "This page explains the human research rubric. It does not assign a severity "
        "label, calculate an incident risk score, or validate the rubric."
    )
    st.write(
        "Reviewers assign one severity band only when the incident evidence supports it. "
        "Missing information is not evidence of low impact. If the outcome or scope is "
        "unclear, reviewers record insufficient evidence and leave severity blank."
    )

    for band in SEVERITY_LABELS:
        with st.expander(band, expanded=(band == "LOW")):
            st.write(_BAND_SUMMARIES[band])

    with st.expander("Evidence dimensions"):
        st.write(
            "Each annotation considers technical, confidentiality, integrity, availability, "
            "business, scope, privilege, exploitation, persistence, data exposure, asset "
            "criticality, disruption, recovery, and regulatory/safety evidence."
        )
        st.dataframe(
            [{"dimension": item.replace("_", " ")} for item in IMPACT_DIMENSIONS],
            hide_index=True,
            width="stretch",
        )

    st.subheader("Numeric risk index")
    st.code("100 × (likelihood rating / 4) × (impact rating / 4)")
    st.write(
        "The research annotation index is computed only after a complete, sufficient "
        "evidence review and cited numeric ratings. It is an unvalidated index, not a "
        "probability or a severity label. The application's separate five-component "
        "operational score is also provisional and is not shown to independent reviewers."
    )
    st.caption(
        "The full rubric and reviewer procedure are in docs/SEVERITY_FRAMEWORK.md and "
        "docs/REVIEWER_ANNOTATION_GUIDE.md. The current blank paired review files are "
        "under data/risk_assessment/severity_review_v1/."
    )
