"""One layout for an analysed incident, used right after the analysis and for saved incidents."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import streamlit as st

from src.ai.grounding_verifier_v2 import is_high_impact_action

from . import data, ui

SEARCH_TEST = "results/example_search_splunk_v1/summary.json"


def as_record(report: Any) -> dict[str, Any]:
    """A TriageReport as the same dictionary the database returns."""
    fields = ("incident_id", "title", "category", "log_source", "severity", "confidence_score", "summary", "observed_evidence", "ai_hypotheses",
              "mitre_mappings", "recommended_actions", "limitations", "raw_logs", "created_at", "is_demo_mode")
    record = {name: getattr(report, name) for name in fields}
    record["iocs"] = {name: list(getattr(report.iocs, name, None) or []) for name in ("ipv4_addresses", "domains", "file_hashes", "commands")}
    return record


def _bullets(items: list[Any], empty: str) -> None:
    st.markdown("\n".join("- " + ui.literal(item).replace("\n", " ") for item in items) if items else empty)


def _found_by_search(mappings: list[dict[str, Any]]) -> None:
    st.markdown("**Closest techniques, found by searching ATT&CK and real attacks**")
    ui.text_table(pd.DataFrame([{"technique": f"{m['technique_id']} {m['name']}", "most similar real example": (example["text"].replace("\n", " ")[:220] if example else "none"),
                                 "from": example["source"] if example else "", "similarity": f"{example['similarity']:.2f}" if example else ""}
                                for m in mappings for example in [m.get("similar_example")]]))
    test = data.load(SEARCH_TEST)
    measured = (f" In a test with {test['rules']['test_half']:,} detection rules the right technique was among the first five in "
                f"{test['test_half']['form'][test['chosen']]['recall_at_5']:.0%} of cases, so read these as hints.") if test else " Read these as hints."
    st.caption("Best match first, counting words and meaning together." + measured
               + " Examples come from ATT&CK (named group or malware), Atomic Red Team's test commands and Sigma's detection rules.")


def _techniques(mappings: list[dict[str, Any]], offline: bool) -> None:
    searched = [m for m in mappings if offline and m.get("retrieval_method") == "examples"]
    mappings = [m for m in mappings if m not in searched]
    if searched:
        _found_by_search(searched)
        st.markdown("**Suggested by keyword rules**")
    if not mappings:
        st.info("No keyword rule matched." if searched else "No technique was suggested.")
        return
    rows = []
    for m in mappings:
        technique = m.get("technique_id") or m.get("id") or "Unknown ID"
        rows.append({"ID": technique, "technique": m.get("name") or m.get("technique_name") or "Unknown technique",
                     "why": ", ".join(m.get("matched_keywords") or []) or m.get("evidence") or m.get("description") or "",
                     "confidence": m.get("confidence"), "similarity": m.get("retrieval_score"),
                     "similar real example": (m.get("similar_example") or {}).get("text"), "status": m.get("status", ""),
                     "MITRE page": f"https://attack.mitre.org/techniques/{str(technique).replace('.', '/')}" if str(technique).startswith("T") else None})
    frame = pd.DataFrame(rows).dropna(axis=1, how="all")
    frame = frame.loc[:, [c for c in frame if not (frame[c].astype(str) == "").all()]]
    st.dataframe(frame, hide_index=True, width="stretch", column_config={
        "MITRE page": st.column_config.LinkColumn(display_text="open"), "confidence": st.column_config.NumberColumn("model's own confidence", format="percent"),
        "similarity": st.column_config.NumberColumn("search score", format="%.3f")})
    details = [m for m in mappings if m.get("description")]
    if details:
        with st.expander("What these techniques are"):
            for m in details:
                st.markdown(f"**{ui.literal(m.get('technique_id', ''))} {ui.literal(m.get('name') or m.get('technique_name') or '')}**")
                st.write(ui.literal(m["description"]))
    st.caption("Suggested by simple keyword rules. Check them against the original evidence." if offline else
               "Found in ATT&CK and proposed by Gemini. The confidence is the model's own and is not calibrated. Check them against the original evidence.")


def review_notice(incident: dict[str, Any]) -> None:
    """Shown wherever a Gemini analysis is read, now or later."""
    if not incident["is_demo_mode"]:
        st.error("**REVIEW REQUIRED: semantic support has not been verified.** The system checks the answer's structure and its source "
                 "references. It does not prove that a claim follows from the evidence.")


def render_incident(incident: dict[str, Any], key: str) -> None:
    """Summary, indicators, techniques and actions of one incident, with a download."""
    offline = bool(incident["is_demo_mode"])
    iocs = incident["iocs"]
    summary, techniques, actions, logs = st.tabs(["Summary", "ATT&CK techniques", "What to do", "Original log"])
    with summary:
        st.write(ui.literal(incident["summary"] or "No summary was returned."))
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**What was seen**")
            _bullets(incident["observed_evidence"], "No evidence items were recorded.")
            st.markdown("**What it could mean**")
            _bullets(incident["ai_hypotheses"], "No explanations were recorded.")
        with right:
            st.markdown("**Indicators found in the log**")
            found = False
            for name, label in (("ipv4_addresses", "IP addresses"), ("domains", "Domains"), ("file_hashes", "File hashes"), ("commands", "Commands")):
                if iocs.get(name):
                    found = True
                    st.caption(label)
                    st.code("\n".join(map(str, iocs[name])), language=None, wrap_lines=True)
            if not found:
                st.write("None found.")
            else:
                st.caption("Taken from the text. They have not been checked against threat intelligence.")
    with techniques:
        _techniques(incident["mitre_mappings"], offline)
    with actions:
        if not incident["recommended_actions"]:
            st.write("No actions were recorded.")
        for action in incident["recommended_actions"]:
            st.markdown("- " + ui.literal(action).replace("\n", " ") + ("  \n  :orange[Needs a person's approval. TriageMind never carries it out.]" if is_high_impact_action(action) else ""))
        if incident["limitations"]:
            with st.expander("Limits of this analysis"):
                _bullets(incident["limitations"], "")
    with logs:
        st.code(incident["raw_logs"], language=None, wrap_lines=True)
    st.download_button("Download this incident (JSON)", data=json.dumps(incident, indent=2, default=str).encode("utf-8"),
                       file_name=f"{incident['incident_id']}.json", mime="application/json", icon=":material/download:", key=f"{key}_download")
