"""Dashboard: what TriageMind does, how well it was shown to work, and the incidents saved on this computer."""

from collections import Counter

import pandas as pd
import streamlit as st

from src.database.db_manager import DatabaseManager

from . import data, ui

CLASSIFIER = "results/app_classifier_v5/summary.json"


def _go(page: str) -> None:
    st.session_state["nav"] = page


def _headline_cards() -> None:
    cards = []
    rated = data.load(data.SEVERITY_SETTINGS)
    if rated:
        rows = data.severity_rows(rated).set_index("settings")
        now, start = rows.loc[data.SEVERITY_NOW], rows.loc[data.SEVERITY_WAYS["r_x_synopsis_start"]]
        cards.append(("Serious alerts caught", f"{now['serious alerts caught']} of {rated['levels']['High+']}", f"among {rated['alerts']} alerts rated by people, each scored by a "
                      "model that had not seen it"))
        cards.append(("Severity score (macro-F1)", f"{now['macro-F1']:.2f}", f"against {start['macro-F1']:.2f} with the synopsis's starting weights"))
    study = data.grounding_study()
    if study:
        rag = study["rates"]["rag"]
        cards.append(("Gemini claims backed by evidence", f"{rag['grounded_claim_rate_percent']:.1f}%",
                      f"of {rag['claims']} claims judged by people"))
    classifier = data.load(CLASSIFIER)
    if classifier:
        point = classifier["models"]["app"]
        cards.append(("Attack type decided automatically", f"{point['coverage_at_threshold']:.0%}",
                      f"of alerts, {1 - point['error_at_threshold']:.0%} of them right; the rest go to an analyst"))
    people = data.load("results/human_study_v1/workload_v2_third/summary.json")
    if people:
        gain = people["three_people"]["decision_right"]
        cards.append(("People decide better with it", f"+{gain['estimate'] * 100:.1f} points", f"more right answers in a study with 3 people and 80 alerts (95% interval "
                      f"{gain['low'] * 100:.1f} to {gain['high'] * 100:.1f}); no time saved"))
    speed = data.load(data.latest("results/flow_pipeline_efficiency_v1/run_*/summary.json"))
    if speed:
        cards.append(("Time per alert", f"{speed['per_stage_wall_seconds']['total']['median'] * 1000:.0f} ms", "median, offline, on the development computer"))
    if cards:
        ui.kpis(cards)


def _severity_chart() -> None:
    result = data.load(data.SEVERITY_SETTINGS)
    if not result:
        return
    rows = data.severity_rows(result)
    rows = rows[rows["settings"].isin([data.SEVERITY_NOW, data.SEVERITY_WAYS["r_x_app"], data.SEVERITY_WAYS["r_x_synopsis_start"]])].reset_index(drop=True)
    serious = result["levels"]["High+"]
    for column, title, top in (("serious alerts caught", f"Serious alerts caught (of {serious})", serious * 1.15), ("false High alerts", "False High alerts", 310)):
        ui.show(ui.bars(rows, "settings", column, fmt="d", highlight=data.SEVERITY_NOW, domain=(0, top), title="alerts"), title)
    st.caption(f"{result['alerts']} alerts labelled by independent reviewers. The starting weights catch every serious alert only by calling most alerts High. "
               "Each alert was scored by a model trained without it.")


def _deferral_chart() -> None:
    curves, result = data.load_csv(f"{CLASSIFIER.rpartition('/')[0]}/risk_coverage.csv"), data.load(CLASSIFIER)
    if curves is None or not result:
        return
    curve = curves[curves["model"] == "app"]
    at = result["models"]["app"]["coverage_at_threshold"] * 100
    share = st.slider("Share of alerts TriageMind answers on its own", 30, 100, int(round(at)), 1, format="%d%%", key="dash_coverage")
    wrong = float(curve.loc[(curve["coverage"] * 100 - share).abs().idxmin(), "error_rate"]) * 100
    st.markdown(f"Answering **{share}%** of alerts, **{wrong:.1f}%** of those answers are wrong. An analyst gets the other **{100 - share}%**.")
    ui.show(ui.deferral(curve, share, wrong, height=210))
    st.caption(f"The app uses {at:.0f}%, set on held-out training flows. The curve itself comes from the official test file.")


def _incidents() -> None:
    incidents = DatabaseManager().get_all_incidents()
    st.header("Incidents saved on this computer")
    if not incidents:
        st.info("Nothing saved yet. Analyse a log on the New Incident page and it will appear here.")
        return
    severities = Counter(i["severity"] for i in incidents)
    categories = Counter(i["category"] for i in incidents)
    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True, height="stretch"):
        ui.show(ui.severity_counts(severities), "By severity")
    with right, st.container(border=True, height="stretch"):
        frame = pd.DataFrame(categories.most_common(6), columns=["category", "incidents"])
        ui.show(ui.bars(frame, "category", "incidents", fmt="d"), "By category")
    frame = pd.DataFrame([{"severity": i["severity"], "title": i["title"], "category": i["category"],
                           "confidence": i["confidence_score"], "created": i["created_at"], "ID": i["incident_id"]}
                          for i in incidents[:8]])
    st.markdown(f"**Latest {len(frame)} of {len(incidents)}**")
    st.dataframe(frame, hide_index=True, width="stretch",
                 column_config={"confidence": st.column_config.ProgressColumn("confidence", format="percent", min_value=0, max_value=1)})
    st.caption("These come from free-text logs analysed on the New Incident page. Network-flow reports are kept for your session on the "
               "Network Flow page and can be downloaded there; the decisions you save on them are listed under Incident History.")


def render_dashboard() -> None:
    ui.page_header("Dashboard", "TriageMind reads a network alert, says what kind of attack it looks like and how serious it is, links it to "
                                "MITRE ATT&CK, and hands it to an analyst when it is not sure.")
    one, two, three, _ = st.columns([1.25, 1.1, 1.1, 1.6])
    one.button("Triage a network alert", type="primary", icon=":material/lan:", width="stretch", on_click=_go, args=("Network Flow Classifier",))
    two.button("Analyse a log", icon=":material/add_circle:", width="stretch", on_click=_go, args=("New Incident",))
    three.button("See all results", icon=":material/monitoring:", width="stretch", on_click=_go, args=("Research Results",))

    _headline_cards()
    st.markdown('<div class="tm-flow"><div><b>Classify</b><span>Two Random Forests and XGBoost together, 10 traffic types</span></div>'
                '<div><b>Score severity</b><span>A model that learned from human ratings, with the formula R(x) next to it</span></div>'
                '<div><b>Link to ATT&amp;CK</b><span>Sentence-BERT finds the closest techniques</span></div>'
                '<div><b>Verify</b><span>Technique IDs and citations are checked</span></div>'
                '<div><b>Decide or defer</b><span>Unsure cases go to an analyst</span></div></div>', unsafe_allow_html=True)

    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True, height="stretch"):
        st.subheader("Finding the serious ones")
        _severity_chart()
    with right, st.container(border=True, height="stretch"):
        st.subheader("Knowing when not to answer")
        _deferral_chart()
    _incidents()
    ui.footer()
