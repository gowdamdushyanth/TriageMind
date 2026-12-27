"""Severity framework: the model behind the level, the formula R(x) with a live calculator, and the reviewers' rubric."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.pipeline.flow_triage import load_pipeline_config
from src.risk.risk_model import RiskComponents, calculate_risk
from src.severity.rubric import IMPACT_DIMENSIONS, SEVERITY_LABELS

from . import data, ui

COMPONENTS = ("P_A", "C_A", "E_X", "I_P", "T_I")
PLAIN = {"P_A": ("Attack probability", "How sure the classifier is that this is an attack"),
         "C_A": ("Category criticality", "How dangerous this kind of attack usually is"),
         "E_X": ("Exploitability", "Signs that a service was reached: logins, commands, content returned"),
         "I_P": ("Repetition and loss", "How often the same source or service appears nearby, and how many packets were resent or lost"),
         "T_I": ("Traffic intensity", "How much data moved, and how fast, in both directions")}
STARTING_CONFIG = "configs/flow_risk_v1.json"
# The level table of the flow reviewers' guide (data/human_study_v1/severity_v2_main300/reviewer_*/main/REVIEWER_GUIDE.html).
FLOW_LEVELS = [
    ("Low", "Little or no consequence, even if malicious. Would be logged, not acted on.",
     "Normal-looking traffic, or a single probe with no reply, no repetition and ordinary volumes."),
    ("Medium", "Suspicious or malicious attempt with no sign of success and limited impact. Review when time permits.",
     "Scanning, fuzzing or repeated probing; little or no data returned."),
    ("High", "Likely malicious with a plausible path to harm. Investigate promptly.",
     "An exploitation attempt against an important service that answered; payload delivered; or sustained unusual "
     "volume that could disrupt a service."),
    ("Critical", "Strong signs of compromise or severe impact. Respond immediately.",
     "Exploitation or payload with a completed session and data returned on an important service; signs of spreading "
     "to many machines; hidden access; or very intense traffic likely to cause an outage."),
]
_INCIDENT_BANDS = {
    "LOW": "Evidence supports a failed/prevented event or a narrow, contained low-consequence effect.",
    "MEDIUM": "Evidence supports a real but limited incident with bounded impact and recovery.",
    "HIGH": "Evidence supports substantial harm, such as meaningful sensitive-data exposure, serious compromise, or significant disruption.",
    "CRITICAL": "Evidence supports exceptional, widespread, destructive, essential-service, or safety-critical harm.",
}


def cut_points(risk: dict) -> tuple[float, float, float]:
    cuts = risk["severity_thresholds"]
    return float(cuts["low_medium"]), float(cuts["medium_high"]), float(cuts["high_critical"])


def score_scale(score: float, cuts: tuple[float, float, float]) -> alt.LayerChart:
    """The 0-1 score line with the four severity bands and a marker at the score."""
    edges = [0.0, *cuts, 1.0]
    bands = pd.DataFrame([{"severity": s, "from": edges[i], "to": edges[i + 1], "middle": (edges[i] + edges[i + 1]) / 2}
                          for i, s in enumerate(ui.SEVERITIES)])
    scale = alt.Scale(domain=[0, 1])
    strip = alt.Chart(bands).mark_bar(height=14, cornerRadius=3, stroke=ui.SURFACE, strokeWidth=2).encode(
        x=alt.X("from:Q", scale=scale, title=None, axis=None), x2="to:Q",
        color=alt.Color("severity:N", scale=alt.Scale(domain=ui.SEVERITIES, range=list(ui.SEVERITY_COLORS.values())), legend=None),
        tooltip=["severity", alt.Tooltip("from", format=".2f"), alt.Tooltip("to", format=".2f")], y=alt.value(44))
    names = alt.Chart(bands).mark_text(color=ui.INK, fontSize=12).encode(x=alt.X("middle:Q", scale=scale), y=alt.value(66), text="severity:N")
    marks = pd.DataFrame([{"at": e} for e in edges])
    ticks = alt.Chart(marks).mark_text(color=ui.INK_2, fontSize=11).encode(x=alt.X("at:Q", scale=scale), y=alt.value(84), text=alt.Text("at:Q", format=".2f"))
    at = pd.DataFrame({"score": [score]})
    marker = alt.Chart(at).mark_point(shape="triangle-down", size=150, filled=True, color=ui.INK).encode(
        x=alt.X("score:Q", scale=scale), y=alt.value(27), tooltip=[alt.Tooltip("score", format=".3f", title="R(x)")])
    value = alt.Chart(at).mark_text(color=ui.INK, fontSize=14, fontWeight="bold").encode(
        x=alt.X("score:Q", scale=scale), y=alt.value(10), text=alt.Text("score:Q", format=".2f"))
    return alt.layer(strip, names, ticks, marker, value).properties(height=94)


def _calculator(risk: dict) -> None:
    st.header("Try the formula")
    stored = st.session_state.get("integrated_report")
    last = stored[1]["severity"]["components"] if stored else None
    for name in COMPONENTS:
        st.session_state.setdefault(f"sev_{name}", 0.5)

    def fill() -> None:
        for name in COMPONENTS:
            st.session_state[f"sev_{name}"] = round(float(last[name]), 2)

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        values = {}
        for name in COMPONENTS:
            title, meaning = PLAIN[name]
            values[name] = st.slider(f"{title} ({name})", 0.0, 1.0, step=0.01, key=f"sev_{name}", help=meaning)
        st.button("Use the last alert I triaged", icon=":material/download:", disabled=last is None, on_click=fill,
                  help="Run a triage on the Network Flow page first." if last is None else "Fills in that alert's five values.")
    weights = {c: float(risk["weights"][c]) for c in COMPONENTS}
    components = RiskComponents(*(values[c] for c in COMPONENTS))
    result = calculate_risk(components, tuple(weights[c] for c in COMPONENTS), cut_points(risk))
    with right, st.container(border=True, height="stretch"):
        st.markdown(f"The formula calls this {ui.badge(result.severity)}", unsafe_allow_html=True)
        ui.show(score_scale(result.score, cut_points(risk)))
        parts = pd.DataFrame([{"part": f"{PLAIN[c][0]} × {weights[c]:.2f}", "adds": weights[c] * values[c]} for c in COMPONENTS])
        ui.show(ui.bars(parts, "part", "adds", domain=(0, max(0.65, max(weights.values()) * 1.1)), title="adds to R(x)"), "Where the score comes from")
        start = data.load(STARTING_CONFIG)
        if start:
            old = calculate_risk(components, tuple(float(start["weights"][c]) for c in COMPONENTS), cut_points(start))
            st.markdown(f"With the synopsis's starting settings: {ui.badge(old.severity)} &nbsp;R(x) = {old.score:.2f}", unsafe_allow_html=True)


LEVEL_MODEL = "results/severity_model_v5/summary.json"
ROUND4 = "results/human_study_v1/severity_round4/summary.json"
LEVEL_ROWS = (("chosen_inside", "Model in the app"), ("v3_with_new_classifier", "Formula R(x) alone"))


def _critical_words(level: dict, critical_from: float) -> str:
    """The rule that turns High into Critical, in words, with how it was checked."""
    if not level.get("critical_rule_dir"):
        return f"when R(x) is at least {critical_from:.2f}. This step is not validated, because people rated only 4 alerts Critical."
    rule = data.load(f"{level['critical_rule_dir']}/metadata.json") or {}
    decided = data.load(rule.get("results")) if rule.get("tested_on") else None
    if decided and "round_6" in decided:  # since v9
        fifth, groups, before = data.load("results/critical_rule_v8/summary.json")["round_5_reading"], decided["round_6"]["groups"], decided["earlier_rounds"]["v9"]["earlier_610"]
        return (f"when the session was open or completed on an important service ({', '.join(rule['services'])}) and the server returned at least "
                f"{float(rule['setting']):,.0f} bytes, or {float(rule['lower']['setting']):,.0f} bytes if the classifier says {' or '.join(rule['lower']['categories'])}. On new alerts, people rated "
                f"{fifth['critical'] + groups['strong']['critical']} of {fifth['alerts'] + groups['strong']['alerts']} very large replies Critical and {groups['medium']['critical']} of "
                f"{groups['medium']['alerts']} between the two limits. These last ratings used a guide with a clear border between High and Critical. In the 610 ratings made before that, only "
                f"{before['right']} of the {before['called']} alerts that the rule calls Critical were rated so. Smaller replies stay High, and the app says that they may be Critical.")
    if decided:
        test, old, new = decided["round_5_reading"], decided["earlier_610"]["v6"], decided["earlier_610"]["v8"]
        return (f"when the session was open or completed on an important service ({', '.join(rule['services'])}) and the server returned at least "
                f"{float(rule['setting']):,.0f} bytes. On new alerts that reach this limit (round 5), people rated {test['critical']} of {test['alerts']} Critical. "
                f"On the 610 earlier ratings, {new['right']} of its {new['called']} Critical calls are right; for the rule before it, with "
                f"{float(rule['hint']['setting']):,.0f} bytes or an FTP login, it was {old['right']} of {old['called']}. The price: it finds only {new['right']} of the "
                f"{new['critical']} Critical alerts there. The others stay High, and the app says that they may be Critical, because people called such alerts "
                "Critical in one round and High in another.")
    words = (f"when the session was completed on an important service ({', '.join(rule.get('services', []))}) and the server returned at least "
             f"{float(rule.get('setting', 0)):,.0f} bytes or there was an FTP login. This follows the reviewers' guide for Critical and was learned "
             "from 530 rated alerts. The earlier rule, R(x) at least 0.75, found none of the 11 Critical alerts of the third rating round.")
    checked = (data.load(rule.get("results")) or {}).get("cross_validated", {}).get("chosen_inside")
    if checked:
        words += (f" Cross-validated, the new rule finds {checked['critical_recall']:.0%} of the Critical alerts, and {checked['critical_precision']:.0%} "
                  "of the alerts it calls Critical are Critical for the reviewers.")
    round4 = data.load(ROUND4)
    if round4:
        app = round4["models"]["app_v6"]
        words += (f" On {round4['flows']} new alerts (round 4) it called {app['critical_precision'][1]} alerts Critical, and the reviewers rated "
                  f"{app['critical_precision'][0]} of them Critical. They rated only {round4['level_counts']['Critical']} alerts Critical in all, so the rule "
                  "could not be judged there. Treat Critical as a strong hint, not as a tested level.")
    return words


def _level_model(critical_from: float, level: dict) -> None:
    """How the model that gives the level works and how it was checked."""
    st.header("Where the level comes from")
    result = data.load(LEVEL_MODEL)
    steps = ("**People rated 450 alerts.** Two people rated each alert alone and a third settled the differences. Their ratings were used as given.",
             "**A model learned from them.** For each alert it reads the five parts of R(x), the classifier's ten chances and the flow's own numbers. It never "
             "sees the data set's attack type.",
             "**It gives each level a chance** and the highest one wins. The Network Flow page shows what moved it there.",
             f"**High becomes Critical** {_critical_words(level, critical_from)}")
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.markdown("\n".join(f"{i}. {step}" for i, step in enumerate(steps, 1)))
    with right:
        if result:
            scores = result["cross_validated"]
            rows = pd.DataFrame([{"severity from": name, "agrees with people": scores[key]["accuracy"]["mean"], "macro-F1": scores[key]["macro_f1"]["mean"],
                                  "serious alerts caught": scores[key]["serious_caught"]["mean"]} for key, name in LEVEL_ROWS])
            long = rows.melt("severity from", var_name="measure", value_name="score")
            ui.show(ui.grouped_bars(long, "measure", "score", "severity from", [n for _, n in LEVEL_ROWS], fmt=".0%", domain=(0, 1)),
                    "On alerts the model had not seen (cross-validation)")
            ui.table(rows)
    st.caption("High and Critical count as one level here. Cross-validation means that every alert was scored by a model trained without it. The tests on "
               "new alerts are under Research Results, Severity.")


def render_severity_framework() -> None:
    ui.page_header("Severity Framework", "Severity never comes from a language model. A model that learned from independent ratings made by people gives the level, and the "
                                         "synopsis's open formula, R(x), is always shown next to it.")
    try:
        relative = load_pipeline_config()["artifacts"]["risk_config"]
        risk = data.load(relative)
        if risk is None:
            raise FileNotFoundError(relative)
    except Exception as error:  # Show a missing configuration in the page.
        st.error(f"The risk configuration could not be read: {error}")
        return
    weights = risk["weights"]
    level = risk.get("severity_level")
    if level:
        _level_model(cut_points(risk)[2], level)
        st.header("The formula R(x)")
        st.write("R(x) is the synopsis's severity formula. It is easy to check by hand, so every report shows it as a second opinion. Where the two differ, look at the "
                 "alert yourself.")
    st.latex(r"R(x) = " + " + ".join(f"{weights[c]:.2f}\\,{c.replace('_', '_{')}{'}'}" for c in COMPONENTS))
    if float(weights.get("C_A", 1)) == 0:
        st.caption("Category criticality got no weight when the weights were learned, so the attack type does not change R(x) by itself. It stays in the formula "
                   "because the synopsis defines it.")
    _calculator(risk)

    st.header("The details")
    parts, levels, chosen, pilot = st.tabs(["The five parts", "What the levels mean", "How it was chosen", "Criticality table"])
    with parts:
        rows = []
        for name in COMPONENTS:
            spec = (risk.get("components") or {}).get(name, {})
            rows.append({"part": name, "meaning": spec.get("meaning", ""), "weight": weights.get(name),
                         "how it is measured": spec.get("definition", ""), "caution": spec.get("limitation", spec.get("note", "")).replace("; report this when interpreting fitted weights", "")})
        ui.text_table(pd.DataFrame(rows))
        st.caption("Every part runs from 0 to 1. " + (risk.get("normalisation") or {}).get("rule", ""))
    with levels:
        st.write("Reviewers used these levels. They rated each alert on its own, without seeing any TriageMind output, and were told that the "
                 "dataset's attack type is not the severity.")
        cuts = cut_points(risk)
        ranges = [f"below {cuts[0]:.2f}", f"{cuts[0]:.2f} to {cuts[1]:.2f}", f"{cuts[1]:.2f} to {cuts[2]:.2f}", f"{cuts[2]:.2f} or more"]
        for (name, meaning, picture), span in zip(FLOW_LEVELS, ranges):
            with st.container(border=True):
                st.markdown(f"{ui.badge(name)} &nbsp; R(x) {span}", unsafe_allow_html=True)
                st.markdown(f"{meaning}  \n*Typical:* {picture}")
        st.caption(data.REVIEWERS)
        st.caption("Guide: data/human_study_v1/severity_v2_main300/reviewer_1/main/REVIEWER_GUIDE.html")
    with chosen:
        fitted = risk.get("fitted_from") or {}
        st.write("People rated the alerts independently, and their ratings were never changed. To learn from them, the computer tried many settings and kept those "
                 "whose levels agree best with the ratings.")
        if level:
            st.markdown("**The model that gives the level**")
            st.markdown(f"- **Model:** {level['source']}\n- **It reads:** {level['inputs']}\n- **Ratings used:** {level['labels']}\n"
                        f"- **High or Critical:** {level['critical_rule']}\n- **Chosen by:** {level['chosen_by']}")
            st.info(level["validation_status"])
            st.markdown("**The weights and cut-offs of R(x)**")
        if fitted:
            st.markdown(f"- **Ratings used:** {fitted.get('labels', '')}\n- **Procedure:** {fitted.get('procedure', '')}\n"
                        f"- **Rule fixed before the run:** {fitted.get('selection_rule', '')}")
        st.info(risk.get("formula_validation_status") or risk.get("validation_status", ""))
        test = data.load(data.SEVERITY_TEST)
        if test:
            now = data.severity_test_rows(test).iloc[0]
            st.success(f"The formula was tested on {test['flows']} new alerts before any of them was used for learning: {now['right']} right, macro-F1 "
                       f"{now['macro-F1']:.2f} (95% interval {now['95% interval']}). More on the Research Results page.")
        st.caption(f"Configuration: {relative}" + (f"; fitting run: {fitted.get('summary')}" if fitted.get("summary") else ""))
    with pilot:
        criticality = risk.get("category_criticality") or {}
        values, rationale = criticality.get("values") or {}, criticality.get("rationale") or {}
        st.write(criticality.get("status", ""))
        st.dataframe(pd.DataFrame([{"category": c, "criticality": v, "reason": rationale.get(c, "")} for c, v in values.items()]),
                     hide_index=True, width="stretch")
        with st.expander("Earlier rubric for free-text incidents (not used for network alerts)"):
            for band in SEVERITY_LABELS:
                st.markdown(f"- **{band.title()}**: {_INCIDENT_BANDS[band]}")
            st.caption("Impact dimensions: " + ", ".join(item.replace("_", " ") for item in IMPACT_DIMENSIONS))
    ui.footer()
