"""Network-flow triage: run the whole pipeline on one flow or a batch, and read the report."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from src.triage.network_classifier import (
    MAX_CSV_UPLOAD_BYTES,
    build_training_reference_row,
    format_flow_context,
    load_attack_classifier,
    predict_attack_categories,
    single_feature_reference_sensitivity,
    validate_upload_size,
)
from src.ai.grounding_verifier_v2 import decode_model_response
from src.ai.live_generator import DEFAULT_MODEL, gemini_configured, make_gemini_generator
from src.pipeline.flow_triage import DECISION_NO_ATTACK, DEFAULT_CONFIG, FlowInputError, FlowTriagePipeline
from src.risk.priority import IMPORTANCE, organisational_priority
from src.risk.abstention import ABSTENTION_MESSAGE

from . import data as store
from . import ui
from .access import audit, require
from .severity_framework_view import PLAIN, score_scale

PIPELINE_EXCLUDED = ["id", "label", "attack_cat"]
MAX_BATCH_TRIAGE = 100
MODE_OFFLINE = "Offline analysis (extractive explanation)"
MODE_GEMINI = "Gemini analysis (grounded narrative, live API)"
SESSION_GEMINI_CALL_LIMIT = 30
SOURCE_SAMPLE = "Sample flows (local UNSW-NB15 test file)"
SOURCE_UPLOAD = "Upload a CSV file"
SAMPLE_PER_CATEGORY = 5
SAMPLE_SEED = 42
TEST_FILE = Path(__file__).resolve().parents[2] / "data" / "datasets" / "unsw_nb15" / "UNSW_NB15_testing-set.csv"


@st.cache_resource
def _load_classifier():
    return load_attack_classifier()


@st.cache_resource(show_spinner="Loading calibrated classifier, ATT&CK corpus and encoder (offline)...")
def _load_pipeline():
    return FlowTriagePipeline.from_defaults(retriever=store.retriever())


@st.cache_data(show_spinner=False)
def _load_training_reference(feature_names: tuple[str, ...]) -> pd.DataFrame:
    """Load the local training predictors and compute median/mode references."""

    project_root = Path(__file__).resolve().parents[2]
    training_path = (
        project_root
        / "data"
        / "datasets"
        / "unsw_nb15"
        / "UNSW_NB15_training-set.csv"
    )
    if not training_path.is_file():
        raise FileNotFoundError(
            "The local UNSW-NB15 training file is required for the "
            "reference-substitution diagnostic."
        )
    training = pd.read_csv(
        training_path,
        usecols=list(feature_names),
        low_memory=False,
    )
    return build_training_reference_row(training, list(feature_names))


@st.cache_data(show_spinner="Reading sample flows from the local test file...")
def _load_sample_flows() -> pd.DataFrame:
    """A fixed demonstration set: SAMPLE_PER_CATEGORY flows of every dataset category, seed SAMPLE_SEED."""

    test = pd.read_csv(TEST_FILE, low_memory=False)
    test["attack_cat"] = test["attack_cat"].astype(str).str.strip()
    picked = test.groupby("attack_cat").sample(n=SAMPLE_PER_CATEGORY, random_state=SAMPLE_SEED)
    return picked.sort_values(["attack_cat", "id"]).reset_index(drop=True)


def render_network_flow_classifier() -> None:
    """Render the integrated network-flow triage workflow."""

    ui.page_header("Network Alert Triage", "Pick a network flow and run the full pipeline on it. Offline analysis stays on this computer. Gemini "
                                           "adds a written explanation if you approve it; the decision is the same either way.")

    source = st.radio("Flow records", [SOURCE_SAMPLE, SOURCE_UPLOAD], horizontal=True, key="flow_source")
    if source == SOURCE_SAMPLE:
        if not TEST_FILE.is_file():
            st.error("The local UNSW-NB15 test file is missing (data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv). "
                     "Run scripts/fetch_and_verify_data_v1.py or upload a CSV instead.")
            return
        frame = _load_sample_flows()
        st.caption(f"{len(frame)} flows from the official UNSW-NB15 test file, {SAMPLE_PER_CATEGORY} of each type (seed {SAMPLE_SEED}). "
                   "The dataset's own label is shown for reference and never given to the pipeline.")
    else:
        uploaded = st.file_uploader(
            "Upload a CSV file of network-flow records (UNSW-NB15 columns; not an image)",
            type=["csv"],
            help=(
                "One row per network connection with the 42 UNSW-NB15 flow features (dur, proto, service, state, "
                "spkts, dpkts, sbytes, dbytes, ...). Optional id, label and attack_cat columns are excluded from "
                "inference. Files up to 50 MiB. Example: data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv."
            ),
        )
        if uploaded is None:
            st.info(
                "Choose a CSV of flow records, for example the official UNSW-NB15 test file in "
                "data/datasets/unsw_nb15/, or switch to the sample flows above."
            )
            return
        try:
            validate_upload_size(int(uploaded.size), MAX_CSV_UPLOAD_BYTES)
            uploaded.seek(0)
            frame = pd.read_csv(uploaded, low_memory=False)
        except Exception as error:  # Show parsing failures in the page.
            st.error(f"Could not read this CSV: {error}")
            return
    if frame.empty:
        st.error("The uploaded file contains no flow records.")
        return

    triage_tab, diagnostics_tab = st.tabs(["Triage", "Classifier diagnostics (original model)"])
    with triage_tab:
        _render_integrated_triage(frame)
    with diagnostics_tab:
        # Opened on request: it loads a second model and scores every row.
        if st.toggle("Run the original, uncalibrated classifier on these flows", key="flow_diagnostics_on"):
            _render_classifier_diagnostics(frame)
        else:
            st.caption("For comparison only. The Triage tab uses the calibrated model.")
    ui.footer()


def _render_classifier_diagnostics(frame: pd.DataFrame) -> None:
    st.warning(
        "This tab uses the original Random Forest trained on the full UNSW-NB15 "
        "training file (models/unsw_nb15_multiclass). Its scores are uncalibrated. "
        "The Triage tab uses the separately saved calibrated model."
    )
    try:
        model = _load_classifier()
        results = predict_attack_categories(model, frame)
    except FileNotFoundError:
        st.info("The original Random Forest is not on this computer. Triage does not need it. To compare with it here, train it with scripts/train_unsw_multiclass.py.")
        return
    except Exception as error:  # Show model/data compatibility failures in the page.
        st.error(f"Could not classify this CSV: {error}")
        return

    distribution = (
        results["predicted_attack_category"]
        .value_counts()
        .rename_axis("Attack category")
        .rename("Flows")
        .reset_index()
    )

    st.success(f"Classified {len(results):,} flow records.")
    st.dataframe(distribution, width="stretch", hide_index=True)
    st.caption(
        "The `model_score_uncalibrated` and candidate scores are raw model "
        "scores. They are not calibrated probabilities."
    )
    st.dataframe(results.head(500), width="stretch", hide_index=True)

    model_feature_names = list(model.feature_names_in_)
    inspect_rows = min(500, len(results))
    selected_row_index = st.selectbox(
        "Inspect a flow representation",
        options=range(inspect_rows),
        format_func=lambda index: (
            f"Row {index + 1}: "
            f"{results.iloc[index]['predicted_attack_category']}"
        ),
    )
    selected_row = results.iloc[selected_row_index]
    flow_context = format_flow_context(
        row=selected_row,
        feature_names=model_feature_names,
        predicted_category=str(selected_row["predicted_attack_category"]),
        model_score=float(selected_row["model_score_uncalibrated"]),
    )
    with st.expander("Evidence-preserving contextual representation"):
        st.code(flow_context, language="text")
        st.caption(
            "Feature names and values are retained verbatim for retrieval. "
            "The classifier's category and score are explicitly marked as model outputs."
        )

    with st.expander("Single-feature reference sensitivity (not SHAP)"):
        st.warning(
            "This diagnostic replaces one predictor at a time with its median "
            "(numeric) or mode (categorical) in the UNSW-NB15 training data, "
            "then reports the change in the selected flow's top-class model "
            "score. It is not a causal explanation, SHAP attribution, or proof "
            "that a behavior occurred. Correlated features and interactions "
            "are not handled."
        )
        if st.button(
            "Calculate sensitivity for selected flow",
            key="flow_reference_sensitivity_button",
        ):
            try:
                reference = _load_training_reference(tuple(model_feature_names))
                sensitivity = single_feature_reference_sensitivity(
                    model,
                    selected_row,
                    reference,
                )
            except Exception as error:
                st.error(f"Sensitivity diagnostic could not run: {error}")
            else:
                sensitivity_display = sensitivity.head(10).copy()
                for value_column in ("observed_value", "training_reference_value"):
                    sensitivity_display[value_column] = sensitivity_display[
                        value_column
                    ].map(str)
                st.dataframe(
                    sensitivity_display,
                    width="stretch",
                    hide_index=True,
                )
                st.caption(
                    "The table ranks one-at-a-time score changes. Its reference "
                    "uses training-set marginal statistics, which may create "
                    "feature combinations not observed together in real flows."
                )

    csv_data = results.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download predictions as CSV",
        data=csv_data,
        file_name="triagemind_unsw_attack_category_predictions.csv",
        mime="text/csv",
    )

    st.info(
        "UNSW-NB15 attack categories are not Low/Medium/High/Critical "
        "severity labels. ATT&CK retrieval for a flow is shown in the "
        "Triage tab (Sentence-BERT ranking over the flow evidence card, "
        "the ranking the two reviewers rated best for flows)."
    )


def _label_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in PIPELINE_EXCLUDED if column in frame.columns]


def _flow_facts(row: pd.Series) -> None:
    """The few fields a person looks at first."""
    names = (("proto", "protocol"), ("service", "service"), ("state", "state"), ("dur", "seconds"), ("spkts", "packets sent"),
             ("dpkts", "packets back"), ("sbytes", "bytes sent"), ("dbytes", "bytes back"))
    facts = []
    for field, label in names:
        if field not in row.index:
            continue
        value = row[field]
        if field in ("dur", "spkts", "dpkts", "sbytes", "dbytes"):
            number = pd.to_numeric(value, errors="coerce")  # an uploaded file can hold anything; the pipeline rejects it with a reason
            if pd.notna(number):
                value = f"{number:,.0f}" if float(number).is_integer() else f"{number:,.4g}"
        facts.append((label, "not named" if value == "-" else value))
    ui.chips(facts)


def _render_report(report: dict, frame_row: pd.Series) -> None:
    decision = report["decision"]["outcome"]
    box = st.error if decision == ABSTENTION_MESSAGE else st.success if decision == "Recommendation" else st.info
    box(f"Decision: {decision}")
    for reason in report["decision"]["reasons"]:
        st.caption(f"- {reason}")

    category = report["attack_category"]
    severity = report["severity"]
    left, middle, right = st.columns(3)
    left.metric("Attack category", category["predicted"], f"p = {category['probability']:.3f}", delta_color="off", delta_arrow="off")
    formula = f"R(x) = {severity['risk_score']:.3f}"
    if "formula_severity" in severity:
        formula = f"formula says {severity['formula_severity']}, {formula}"
    middle.metric("Severity", severity["severity"], formula, delta_color="off", delta_arrow="off")
    mapping = report["confidence"]["mapping_confidence"]
    tau_map = report["confidence"]["mapping_threshold"]
    right.metric("ATT&CK mapping confidence C(x)", "n/a" if mapping is None else f"{mapping:.3f}",
                 "no threshold" if tau_map is None else f"needs {tau_map:.3f}", delta_color="off", delta_arrow="off")
    if decision == DECISION_NO_ATTACK:
        st.caption("The classifier sees no attack, so this severity leads to no action. It is shown for openness. A busy normal flow can still get Medium or High, "
                   "because severity also looks at how much traffic there is.")
    labels = {c: frame_row[c] for c in ("attack_cat", "label") if c in frame_row.index}
    if labels:
        st.caption("Dataset label, for reference only: " + ", ".join(f"{k} = {v}" for k, v in labels.items()))

    why, attack, explanation, evidence, technical = st.tabs(["Why this severity", "ATT&CK techniques", "Explanation and actions",
                                                             "Evidence", "Technical details"])
    with why:
        _render_severity(report)
    with attack:
        _render_techniques(report)
    with explanation:
        st.markdown(f"**Recommendation.** {report['recommendation']['text']}")
        if report["recommendation"].get("actions"):
            st.dataframe(pd.DataFrame(report["recommendation"]["actions"]), hide_index=True, width="stretch")
        st.markdown("#### Explanation")
        st.write(report["explanation"]["text"])
        st.caption(report["explanation"]["type"] + ". " + report["explanation"]["note"])
        if report.get("generation") is not None:
            _render_generation(report)
    with evidence:
        st.dataframe(pd.DataFrame(report["evidence"]["flow_evidence_card"]), hide_index=True, width="stretch")
        st.caption("'Attack probability' is the calibrated probability that the flow is an attack of any category "
                   "(1 - P(Normal)), not the probability of the predicted category shown above. Both lines are "
                   "classifier outputs, not observations.")
    with technical:
        st.markdown("**Confidence sources**")
        st.json(report["confidence"], expanded=False)
        st.markdown("**Trace: input hash, file hashes, settings and timings**")
        st.json(report["trace"], expanded=False)
    st.download_button(
        "Download this report (JSON)",
        data=json.dumps(report, indent=2, default=str).encode("utf-8"),
        file_name=f"triagemind_flow_report_{report['trace']['input_sha256'][:12]}.json",
        mime="application/json", icon=":material/download:",
    )


FIELD_WORDS = {
    "dur": "Length in seconds", "spkts": "Packets sent", "dpkts": "Packets back", "sbytes": "Bytes sent", "dbytes": "Bytes back", "rate": "Packets per second",
    "sttl": "Time to live, sender", "dttl": "Time to live, receiver", "sload": "Sending speed", "dload": "Answering speed", "sloss": "Packets lost, sender",
    "dloss": "Packets lost, receiver", "sinpkt": "Gap between packets sent", "dinpkt": "Gap between packets back", "sjit": "Jitter, sender",
    "djit": "Jitter, receiver", "swin": "TCP window, sender", "dwin": "TCP window, receiver", "tcprtt": "TCP set-up time", "synack": "TCP set-up, first half",
    "ackdat": "TCP set-up, second half", "smean": "Average packet size sent", "dmean": "Average packet size back", "trans_depth": "Depth of web requests",
    "response_body_len": "Size of the web answer", "ct_srv_src": "Recent flows, same sender and service", "ct_state_ttl": "Recent flows, same state and lifetime",
    "ct_dst_ltm": "Recent flows to the same receiver", "ct_src_dport_ltm": "Recent flows, same sender and port",
    "ct_dst_sport_ltm": "Recent flows, receiver and source port", "ct_dst_src_ltm": "Recent flows between the same two",
    "is_ftp_login": "FTP login", "ct_ftp_cmd": "FTP commands", "ct_flw_http_mthd": "Web requests", "ct_src_ltm": "Recent flows from the same sender",
    "ct_srv_dst": "Recent flows, same receiver and service", "is_sm_ips_ports": "Same address and port on both sides"}


def _field_words(name: str) -> str:
    if name in PLAIN:
        return f"{PLAIN[name][0]} ({name})"
    if name.startswith("P("):
        return f"Chance of {name[2:-1]}"
    return FIELD_WORDS.get(name, name)


def _render_level(severity: dict) -> None:
    """The level from the model that learned from people's ratings, and what moved it there."""
    chances = severity["level_probabilities"]
    st.markdown(f"#### The level: {ui.badge(severity['severity'])}", unsafe_allow_html=True)
    st.caption("From a model trained on 450 alerts rated by people.")
    frame = pd.DataFrame([{"level": k, "chance": v} for k, v in chances.items()])
    ui.show(ui.bars(frame, "level", "chance", fmt=".0%", domain=(0, 1.15), colors={k: ui.SEVERITY_COLORS[k] for k in chances}), "How likely each level is")
    if severity["severity"] == "Critical":
        if severity.get("critical_reason"):
            st.caption(f"High becomes Critical because of a rule learned from 530 rated alerts: {severity['critical_reason']}.")
        else:
            st.caption(f"High becomes Critical because R(x) is at least {severity['severity_thresholds'][2]:.2f}.")
    reasons = pd.DataFrame([{"reason": _field_words(r["field"]), "field": r["field"], "value": f"{r['value']:,.6g}", "adds": r["moved"]} for r in severity["level_reasons"]])
    if not reasons.empty:
        ui.show(ui.bars(reasons, "reason", "adds", fmt="+.1%", title="adds to the chance of this level", tooltip=["reason", "field", "value", "adds"],
                        domain=(0, reasons["adds"].max() * 1.3)),
                f"What speaks for {'High' if severity['severity'] == 'Critical' else severity['severity']}")


def _render_formula(severity: dict) -> None:
    ui.show(score_scale(severity["risk_score"], tuple(severity["severity_thresholds"])), None if "level_probabilities" in severity else "Where this alert falls")
    parts = pd.DataFrame([{"part": f"{PLAIN[k][0]} ({k})", "adds": severity["weighted_contributions"][k], "value": severity["components"][k],
                           "weight": severity["weights"][k]} for k in severity["components"]])
    ui.show(ui.bars(parts, "part", "adds", fmt=".3f", title="adds to R(x)", tooltip=["part", "value", "weight", "adds"],
                    domain=(0, max(parts["adds"].max(), .01) * 1.2)), "What adds up to R(x)")


def _render_success_signs(severity: dict) -> None:
    """Signs in the flow record that the attack may have worked (src/risk/priority.py). Signs, not proof."""
    signs = severity.get("success_signs")
    if not signs:
        return
    met = sum(s["met"] for s in signs)
    st.markdown(f"#### Signs that the attack may have worked: {met} of {len(signs)}")
    st.markdown("\n".join(f"- {'✔' if s['met'] else '–'} {s['text']}" for s in signs))
    st.caption("A flow record cannot show that an attack worked; these are only signs. On the 530 alerts rated by people, "
               "about 2% of alerts with 0 or 1 sign were rated High or Critical, and 86% of those with 3 signs "
               "(results/success_signs_v1). The reviewers' guide names these signs, so this is not an independent test.")


PRIORITY_TESTED = ("Tested once with two reviewers on 48 cases (results/human_study_v1/priority_v1): the table did not agree with them better than "
                   "the flow severity alone. They lowered the priority for unimportant machines more, and raised it less for important ones. "
                   "Use it as a rough guide; you set the importance of the target.")


def _render_priority(report: dict) -> None:
    """Flow severity combined with the importance of the target, which only the analyst knows (src/risk/priority.py)."""
    choice = st.selectbox("How important is the targeted machine to your organisation? (what the business loses if it is harmed)",
                          ("not given", *IMPORTANCE), key=f"importance_{report.get('flow_id', '')}",
                          help="The data set has no information about the machines, so you choose it. The table is fixed by hand.")
    result = organisational_priority(report["severity"]["severity"], None if choice == "not given" else choice)
    st.markdown(f"#### Priority for your organisation: {ui.badge(result['priority'])}", unsafe_allow_html=True)
    st.caption(f"{result['explanation']} {PRIORITY_TESTED}")


def _render_severity(report: dict) -> None:
    severity = report["severity"]
    left, right = st.columns(2, gap="large")
    if "level_probabilities" in severity:
        with left:
            _render_level(severity)
        with right:
            st.markdown(f"#### The formula R(x): {ui.badge(severity['formula_severity'])}", unsafe_allow_html=True)
            st.caption("The synopsis's formula, shown as a second opinion." + (
                "" if severity["formula_severity"] == severity["severity"] else " Here the two differ, so look at this alert yourself."))
            _render_formula(severity)
    else:
        with left:
            _render_formula(severity)
    _render_success_signs(severity)
    _render_priority(report)
    left, right = st.columns(2, gap="large")
    with left:
        top = pd.DataFrame(report["attack_category"]["top3"])
        ui.show(ui.bars(top, "category", "probability", fmt=".1%", domain=(0, 1.15)), "Most likely types")
    with right:
        features = pd.DataFrame(report["supporting_features"]).head(6)
        if not features.empty:
            features["value"] = features["value"].astype(str)
            features["field"] = features["feature"]
            features["feature"] = features["feature"].map(_field_words)
            ui.show(ui.bars(features, "feature", "normalised", domain=(0, 1.2), title="0 = quiet, 1 = very high",
                            tooltip=["feature", "field", "value", "normalised", "component"]), "Strongest signals in this flow",
                    "1 means as high as the top 1% of training flows. Hover over a bar for the field's name and value.")
    status = severity.get("validation_status", "")
    parts_text = ""
    if severity.get("provisional") and "level_probabilities" not in severity:
        names = {"weights": "weights", "severity_thresholds": "severity cut-offs", "category_criticality": "category-criticality table"}
        parts_text = "Still provisional: " + ", ".join(names.get(part, part) for part in severity.get("provisional_reasons", [])) + ". "
    with st.expander("How far to trust this severity"):
        st.write(f"{parts_text}{status}. Treat it as a suggestion, not as ground truth.")


def _render_techniques(report: dict) -> None:
    selected = report["selected_technique"]
    if selected:
        st.success(f"Selected: {selected.get('technique_id', '')} {selected.get('name', '')}")
    else:
        st.info("No technique was selected for this flow. The closest matches are listed for the analyst.")
    method = (report["trace"].get("retrieval_config") or {}).get("method") or "not run"
    if report["mitre_candidates"]:
        table = pd.DataFrame(report["mitre_candidates"])
        table["tactics"] = [", ".join(t) if isinstance(t, (list, tuple)) else str(t) for t in table["tactics"]]
        st.dataframe(
            table[["rank", "technique_id", "name", "tactics", "retrieval_score", "reference_url"]], hide_index=True, width="stretch",
            column_config={"technique_id": "ID", "name": "technique",
                           "retrieval_score": st.column_config.ProgressColumn("text similarity", format="%.2f", min_value=0, max_value=1),
                           "reference_url": st.column_config.LinkColumn("MITRE page", display_text="open")})
    else:
        st.write("No verified candidate was retrieved.")
    if report["rejected_technique_ids"]:
        st.warning(f"Withheld unverifiable IDs: {report['rejected_technique_ids']}")
    st.caption(f"Ranking: {method}. These are text matches to ATT&CK descriptions, not proof that a technique was used.")


def _render_generation(report: dict) -> None:
    generation = report["generation"]
    st.markdown("#### Gemini grounded narrative")
    status = generation["status"]
    if status == "REVIEW_REQUIRED":
        st.success("Verifier: PASSED (every citation and technique ID checked). Human review is still required.")
    elif status.startswith("GENERATION_FAILED"):
        st.error(f"Gemini call failed ({status}). The offline triage above is unaffected.")
        return
    else:
        st.error("Verifier: REJECTED. The narrative is withheld because it cited evidence or "
                 "technique IDs that could not be verified.")
        issues = (generation.get("verifier") or {}).get("issues") or []
        if issues:
            with st.expander("Verifier issues"):
                st.json(issues)
        return
    data = decode_model_response(generation["response_text"])
    if data is None:
        st.write(generation["response_text"])
        return
    sections = (("summary_claims", "Summary"), ("observed_facts", "Observed facts"),
                ("hypotheses", "Hypotheses"), ("recommended_actions", "Suggested actions"))
    for field, heading in sections:
        items = data.get(field) or []
        if items:
            st.markdown(f"**{heading}**")
            for item in items:
                refs = ", ".join(item.get("evidence_refs", []) or [])
                extra = f" _(uncertainty: {item['uncertainty']})_" if item.get("uncertainty") else ""
                st.markdown(f"- {item.get('text', '')}{extra} `[{refs}]`")
    if data.get("mitre_mappings"):
        st.markdown("**Model-proposed ATT&CK mappings (from retrieved candidates only)**")
        st.dataframe(pd.DataFrame(data["mitre_mappings"]).astype(str), hide_index=True, width="stretch")
    st.caption(
        f"Model {generation.get('model', DEFAULT_MODEL)} (temperature sent as 0 but ignored by this model), latency "
        f"{(generation.get('latency_seconds') or 0):.2f} s. Self-reported confidence "
        f"{generation.get('llm_self_reported_confidence')} is uncalibrated and is NOT used for the "
        "decision. Gemini's own severity field is ignored; the severity shown above never comes from a language model."
    )


def _gemini_generator_for_session():
    """One live generator per browser session, with a hard call cap."""
    generator = st.session_state.get("gemini_generator")
    if generator is None:
        generator = make_gemini_generator(max_calls=SESSION_GEMINI_CALL_LIMIT)
        st.session_state["gemini_generator"] = generator
    return generator


def _analysis_mode_selector() -> tuple[str, bool]:
    configured = gemini_configured()
    options = [MODE_OFFLINE, MODE_GEMINI] if configured else [MODE_OFFLINE]
    mode = st.radio("Analysis mode", options, index=0, horizontal=True, key="flow_analysis_mode")
    if not configured:
        st.caption("Gemini analysis is available once GEMINI_API_KEY is set in the project's .env file.")
        return MODE_OFFLINE, False
    consent = False
    if mode == MODE_GEMINI:
        st.info(
            "Gemini analysis sends this flow's feature values (evidence card) and the retrieved "
            "ATT&CK candidates to Google's Gemini API. It may incur API charges. Batch triage "
            f"always runs offline. Session limit: {SESSION_GEMINI_CALL_LIMIT} calls."
        )
        consent = st.checkbox("I approve sending this flow to the Gemini API", key="flow_gemini_consent")
    return mode, consent


def _row_key(row: pd.Series) -> str:
    """Identifies a flow by its content, so a report is never shown for a different flow in the same position."""
    return hashlib.sha256(row.to_json(default_handler=str).encode("utf-8")).hexdigest()


def _choose_flow(frame: pd.DataFrame) -> tuple[int, list[int]]:
    """The chosen row, and the rows the filter leaves."""
    positions = list(range(min(500, len(frame))))
    if "attack_cat" in frame.columns:
        kinds = sorted(frame["attack_cat"].iloc[positions].astype(str).str.strip().unique())
        if len(kinds) > 1:
            chosen = st.pills("Only show", kinds, selection_mode="multi", key="flow_kind_filter")
            if chosen:
                positions = [i for i in positions if str(frame.iloc[i]["attack_cat"]).strip() in chosen]
    if st.session_state.get("integrated_flow_row") not in positions:
        # Set it, do not just forget it: otherwise the box keeps showing the old row while another one is triaged.
        st.session_state["integrated_flow_row"] = positions[0]
    index = st.selectbox(
        "Flow to triage",
        options=positions,
        format_func=lambda i: f"Row {i + 1}" + (f" (id {frame.iloc[i]['id']})" if "id" in frame.columns else "")
        + (f" - dataset label {frame.iloc[i]['attack_cat']}" if "attack_cat" in frame.columns else ""),
        key="integrated_flow_row",
    )
    if len(frame) > 500:
        st.caption(f"The list shows the first 500 of {len(frame):,} rows.")
    return index, positions


def _render_integrated_triage(frame: pd.DataFrame) -> None:
    try:
        pipeline = _load_pipeline()
    except Exception as error:  # Missing artifacts or offline model cache.
        st.error(f"The integrated pipeline could not load: {error}")
        st.caption(f"The files it needs are listed in configs/{DEFAULT_CONFIG.name}. Missing models can be rebuilt with scripts/build_app_models_v5.py.")
        return
    index, shown = _choose_flow(frame)
    row = frame.iloc[index]
    _flow_facts(row)
    mode, consent = _analysis_mode_selector()
    key = _row_key(row)
    if st.button("Run triage on this flow", key="integrated_triage_button", type="primary", icon=":material/play_arrow:"):
        flow_id = str(row["id"]) if "id" in frame.columns else f"row-{index + 1}"
        generator = None
        if not require("triage"):
            return
        if mode == MODE_GEMINI:
            if not consent:
                st.warning("Tick the approval box to use Gemini analysis, or switch to offline analysis.")
                return
            if not require("use_llm"):
                return
            audit("llm_run_approved", f"flow {flow_id}", "Gemini, network flow")
            try:
                generator = _gemini_generator_for_session()
            except Exception as error:  # Missing key or client library problem.
                st.error(f"Gemini could not be initialised: {error}")
                return
        try:
            with st.spinner("Running triage" + (" and Gemini generation..." if generator else "...")):
                report = pipeline.triage(row.drop(labels=_label_columns(frame)).to_dict(), flow_id=flow_id,
                                         generator=generator)
            if report.get("generation") is not None:
                report["generation"]["model"] = getattr(generator, "model", DEFAULT_MODEL)
                report["analysis_mode"] = "gemini"
            else:
                report["analysis_mode"] = "offline"
        except FlowInputError as error:
            st.error(f"Input rejected: {error}")
        except Exception as error:  # Keep the page usable on unexpected failures.
            st.error(f"Triage failed: {error}")
        else:
            st.session_state["integrated_report"] = (key, report)
            audit("flow_triage", f"flow {flow_id}", f"{report['decision']['outcome']}; {report['analysis_mode']}")
            st.session_state.setdefault("triage_history", []).append(_summary_row(report, flow_id) | {
                "time": pd.Timestamp.now().strftime("%H:%M:%S"), "mode": report["analysis_mode"]})
    stored = st.session_state.get("integrated_report")
    if stored and stored[0] == key:
        _render_report(stored[1], row)
    _render_batch(frame.iloc[shown], pipeline)
    _render_session_history()


def _summary_row(report: dict, name: str) -> dict:
    candidates = report["mitre_candidates"]
    return {"flow": name, "attack type": report["attack_category"]["predicted"], "probability": report["attack_category"]["probability"],
            "severity": report["severity"]["severity"], "formula": report["severity"].get("formula_severity", ""), "R(x)": report["severity"]["risk_score"],
            "closest technique": candidates[0]["technique_id"] if candidates else "",
            "mapping confidence": report["confidence"]["mapping_confidence"], "decision": report["decision"]["outcome"]}


SUMMARY_COLUMNS = {"probability": st.column_config.NumberColumn(format="%.3f"), "R(x)": st.column_config.NumberColumn(format="%.3f"),
                   "mapping confidence": st.column_config.NumberColumn(format="%.3f")}


def _render_batch(frame: pd.DataFrame, pipeline: FlowTriagePipeline) -> None:
    with st.expander(f"Triage many flows at once (offline, up to {MAX_BATCH_TRIAGE})", icon=":material/stacks:",
                     expanded="batch_result" in st.session_state):
        limit = min(MAX_BATCH_TRIAGE, len(frame))
        count = int(st.number_input("How many of the flows shown above, from the top", min_value=1, max_value=limit, value=min(20, limit)))
        source = f"{len(frame)}-{_row_key(frame.iloc[0])}-{_row_key(frame.iloc[-1])}"
        if st.button("Run batch triage", key="batch_triage_button") and require("triage"):
            audit("batch_triage", f"{count} flows", "offline")
            rows, progress = [], st.progress(0.0, text="Starting...")
            for i in range(count):
                record = frame.iloc[i]
                name = str(record["id"]) if "id" in frame.columns else str(i + 1)
                try:
                    rows.append(_summary_row(pipeline.triage(record.drop(labels=_label_columns(frame)).to_dict(), flow_id=name), name))
                except FlowInputError as error:
                    rows.append({"flow": name, "decision": f"INPUT REJECTED: {error}"})
                progress.progress((i + 1) / count, text=f"{i + 1} of {count}")
            progress.empty()
            st.session_state["batch_result"] = (source, pd.DataFrame(rows))
        stored = st.session_state.get("batch_result")
        if not stored or stored[0] != source:
            return
        result = stored[1]
        left, right = st.columns(2, gap="large")
        with left:
            decisions = pd.DataFrame(result["decision"].value_counts().reset_index().to_numpy(), columns=["decision", "flows"]).astype({"flows": int})
            ui.show(ui.bars(decisions, "decision", "flows", fmt="d"), "Decisions")
        with right:
            if "severity" in result:
                ui.show(ui.severity_counts(Counter(result["severity"].dropna()), "flows"), "Severity")
        st.dataframe(result, hide_index=True, width="stretch", column_config=SUMMARY_COLUMNS)
        st.download_button("Download these results (CSV)", data=result.to_csv(index=False).encode("utf-8"),
                           file_name="triagemind_batch_triage.csv", mime="text/csv", icon=":material/download:")


def _render_session_history() -> None:
    history = st.session_state.get("triage_history")
    if not history:
        return
    with st.expander(f"Triaged in this session ({len(history)})", icon=":material/history:"):
        table = pd.DataFrame(history[::-1])
        st.dataframe(table, hide_index=True, width="stretch", column_config=SUMMARY_COLUMNS)
        left, right = st.columns([1, 3])
        left.download_button("Download (CSV)", data=table.to_csv(index=False).encode("utf-8"),
                             file_name="triagemind_session_history.csv", mime="text/csv")
        if right.button("Clear this list"):
            del st.session_state["triage_history"]
            st.rerun()
        st.caption("Kept only until you close or refresh this browser tab.")
