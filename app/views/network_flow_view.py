"""Network-flow triage: run the whole pipeline on one flow or a batch, and read the report."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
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
from src.database.db_manager import DatabaseManager
from src.pipeline import joined_detector, local_detector, network_check, ordinary_traffic
from src.pipeline import own_limit
from src.pipeline.alert_groups import ReviewQueue
from src.pipeline.flow_triage import DECISION_NO_ATTACK, DEFAULT_CONFIG, NO_OWN_LIMIT, OTHER_NETWORK, PORT_FIELDS, FlowInputError, FlowTriagePipeline, destination_port
from src.risk import second_look
from src.risk.priority import IMPORTANCE
from src.risk.priority_v2 import HARM, NIST_TABLE, QUESTIONS, checked, importance_from_harm, load_table, organisational_priority
from src.risk.abstention import ABSTENTION_MESSAGE

from . import data as store
from . import ui
from .access import audit, current_user, require
from .machines_view import machine_list, render_found, render_machines, with_priorities
from .severity_framework_view import PLAIN, score_scale

PIPELINE_EXCLUDED = ["id", "label", "attack_cat"]
MAX_BATCH_TRIAGE = 500
MIN_TEACH_FLOWS = 100
GROUP_ANSWERS = ("All shown are attacks", "None shown is an attack", "Only the ones I ticked")
LEAST_CHANCE = 0.70  # configs/technique_feedback_v1.json
SEVERAL_NAMES = {"Backdoor": 0.85, "Analysis": 0.78, "DoS": 0.77, "Exploits": 0.37}  # results/recording_truth_v1, at least 30%
MODE_OFFLINE = "Offline analysis (extractive explanation)"
MODE_GEMINI = "Gemini analysis (grounded narrative, live API)"
SESSION_GEMINI_CALL_LIMIT = 30
SOURCE_SAMPLE = "Sample flows (local UNSW-NB15 test file)"
SOURCE_UPLOAD = "Upload a CSV file"
SAMPLE_PER_CATEGORY = 5
SAMPLE_SEED = 42
NETWORK_CHECK_ROWS = 5000
TEST_FILE = Path(__file__).resolve().parents[2] / "data" / "datasets" / "unsw_nb15" / "UNSW_NB15_testing-set.csv"


@st.cache_resource
def _load_classifier():
    return load_attack_classifier()


@st.cache_resource(show_spinner="Loading calibrated classifier, ATT&CK corpus and encoder (offline)...")
def _load_pipeline():
    return FlowTriagePipeline.from_defaults(retriever=store.retriever())


@st.cache_resource(show_spinner=False)
def _load_network_check():
    """The check for data from another network and its settings, or None when its file is not on this computer."""
    root = Path(__file__).resolve().parents[2]
    settings = json.loads((root / json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))["network_check"]).read_text(encoding="utf-8"))
    check = network_check.load(settings, root)
    return None if check is None else (check, settings)


def _render_network_check(frame: pd.DataFrame) -> bool:
    """Say whether an uploaded file looks like the network the classifier learned from (results/network_check_v1). True if it does not: then every alert
    goes to a person."""
    try:
        loaded = _load_network_check()
    except ValueError as error:  # the file is not the recorded one
        st.error(f"The check for files from another network did not run: {ui.literal(error)}")
        return False
    if loaded is None:
        st.caption("The check for files from another network is not on this computer. scripts/build_app_models_v5.py builds it.")
        return False
    fields = list(network_check.FIELDS)
    if not set(fields) <= set(frame.columns):
        return False
    check, settings = loaded
    part = frame[fields].head(NETWORK_CHECK_ROWS).copy()
    for name in fields[1:]:
        part[name] = pd.to_numeric(part[name], errors="coerce")
    part = part[(part[fields[1:]] >= 0).all(axis=1)]  # the pipeline rejects the other rows with a reason
    if len(part) < settings["file_at_least"]:
        return False
    flags = check.unfamiliar(part)
    count = f"{int(flags.sum()):,} of {len(flags):,} flows"
    if network_check.file_warning(flags, settings["file_share"], settings["file_at_least"]):
        st.error(f"**This file does not look like the network TriageMind learned from.** {count} are unlike its training data. On three other networks a "
                 "model trained on the same data was worse than guessing until it got examples from there. **So every alert of this file goes to a person: TriageMind "
                 "closes nothing and recommends nothing here.** Do not rely on the attack types and levels below.", icon=":material/warning:")
        _render_ordinary_traffic(frame)
        _render_teach_network(frame)
        return True
    st.caption(f"Network check: this file looks like the training data ({count} look unusual). That is no proof that every answer is right.")
    return False


def _render_ordinary_traffic(frame: pd.DataFrame) -> None:
    """Order the flows by how unusual they are for this network, learned from a recording of its ordinary traffic (src/pipeline/ordinary_traffic.py)."""
    if not ordinary_traffic.ready():
        st.caption("Learning from ordinary traffic is not available on this computer. scripts/build_app_models_v5.py builds its file.")
        return
    flows = local_detector.usable(frame.head(local_detector.LARGEST))
    if flows.empty:
        return
    with st.expander("No attack labels? Show TriageMind this network's ordinary traffic", icon=":material/network_check:"):
        st.write(f"Record the network for a while when nothing special happens, and upload that recording here (CSV with the fields {', '.join(local_detector.FIELDS)}; at least "
                 f"{ordinary_traffic.LEAST:,} different flows). TriageMind learns what is usual **here** and puts the most unusual alerts first. You label nothing.")
        file = st.file_uploader("Recording of ordinary traffic", type="csv", key="ordinary_file")
        if file is not None and st.button("Learn what is usual here", key="ordinary_button") and require("triage"):
            try:
                validate_upload_size(file.size)
                uploaded = pd.read_csv(file, low_memory=False)
                ordinary, alerts = _same_fields(ordinary_traffic.recording(uploaded), frame)
                with st.spinner("Learning..."):
                    values, limit = ordinary_traffic.how_unusual(ordinary, alerts)
            except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
                st.session_state.pop("ordinary_result", None)
                st.error(ui.literal(str(error)))
            else:
                audit("learn_ordinary_traffic", f"{len(flows)} flows", f"learned from {len(ordinary)} ordinary flows")
                _start_joined(ordinary, alerts, flows)
                scored = flows.assign(**{"how unusual": values, "stands out": values > limit})
                scored.insert(0, "row", np.flatnonzero(frame.index.isin(flows.index)) + 1)
                st.session_state["ordinary_result"] = (store_key(flows), scored.sort_values("how unusual", ascending=False), len(ordinary))
        saved = st.session_state.get("ordinary_result")
        if saved is not None and saved[0] == store_key(flows):
            result, learned = saved[1], saved[2]
            st.success(f"Learned from {learned:,} ordinary flows. {int(result['stands out'].sum()):,} of {len(result):,} flows stand out. Look at the top of the list first.")
            st.dataframe(result.head(500), hide_index=True, width="stretch", column_config=_FLOW_COLUMNS | {
                "how unusual": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
                "stands out": st.column_config.CheckboxColumn("Stands out", help="More unusual than 99 of 100 ordinary flows")})
            st.download_button("Download all flows in this order (CSV)", data=ui.csv_bytes(result), file_name="triagemind_unusual_flows.csv", mime="text/csv",
                               icon=":material/download:", key="ordinary_download")
            _render_joined(frame, store_key(flows))
        st.caption("If both files also hold the seven counts over the last connections (ct_src_ltm and the other ct_ fields), these are used too. That matters most for scans: on a real home network the "
                   "ROC-AUC was 0.80 and 0.92 in two recordings with them, 0.44 and 0.75 without (1.0 is perfect, 0.5 is guessing), but almost no scan flow there stood out: for scans, add the 20 answers. With the six fields only, on six recordings of other "
                   "networks: 0.98, 0.99, 1.00, 0.99, 0.81 and 0.76. \"Unusual\" does not mean \"attack\", and an attack that looks like ordinary traffic is not found. If the recording holds many attacks (5%), few attacks stand out any more: "
                   "then add the 20 answers. It is an order for your work: nothing is closed.")


def _same_fields(ordinary: pd.DataFrame, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The recording and the alerts with the same fields: with the seven counts only if both hold them."""
    alerts = ordinary_traffic.with_counts(frame.head(local_detector.LARGEST))
    if set(ordinary.columns) != set(alerts.columns):
        fields = list(local_detector.FIELDS)
        ordinary, alerts = ordinary[fields].drop_duplicates().reset_index(drop=True), alerts[fields]
    return ordinary, alerts


def _start_joined(ordinary: pd.DataFrame, alerts: pd.DataFrame, flows: pd.DataFrame) -> None:
    """Keep the recording and pick the 20 flows whose answers help most."""
    st.session_state.pop("joined_result", None)
    st.session_state["joined"] = (store_key(flows), ordinary, alerts, joined_detector.flows_to_ask(ordinary, alerts) if len(alerts) >= MIN_TEACH_FLOWS else None)


def _render_joined(frame: pd.DataFrame, key: str) -> None:
    """Twenty answers on top of the ordinary traffic, learned together (src/pipeline/joined_detector.py)."""
    kept = st.session_state.get("joined")
    if kept is None or kept[0] != key or kept[3] is None:
        return
    _, ordinary, alerts, rows = kept
    st.markdown(f"**Much better: add {len(rows)} answers.** Tick every flow that is an attack. The others count as ordinary.")
    table = alerts.iloc[rows][list(local_detector.FIELDS)].reset_index(drop=True)
    table.insert(0, "attack", False)
    edited = st.data_editor(table, hide_index=True, width="stretch", height="content", key=f"joined_{key}", disabled=list(local_detector.FIELDS), column_config=_FLOW_COLUMNS | {
        "attack": st.column_config.CheckboxColumn("Attack?")})
    looked = st.checkbox(f"I looked at all {len(rows)} flows", key=f"joined_looked_{key}")
    if st.button("Learn from the recording and my answers", key="joined_button", disabled=not looked) and require("triage"):
        with st.spinner("Learning..."):
            answers = {row: bool(a) for row, a in zip(rows, edited["attack"])}
            chance = joined_detector.attack_chances(ordinary, alerts, answers)
            limit = None if chance is None else joined_detector.attack_limit(ordinary, alerts, answers)
        if chance is None:
            st.info("None of these flows is an attack, so nothing new can be learned. The order above, made from the ordinary traffic, stays the best one.")
        else:
            audit("learn_recording_and_answers", f"{len(alerts)} flows", f"{int(edited['attack'].sum())} of {len(rows)} answered flows are attacks, {len(ordinary)} ordinary flows")
            scored = alerts[list(local_detector.FIELDS)].assign(**{"like an attack": chance, "marked": joined_detector.marks(chance, limit)})
            scored.insert(0, "row", np.flatnonzero(frame.index.isin(alerts.index)) + 1)
            st.session_state["joined_result"] = (key, scored.sort_values("like an attack", ascending=False))
    saved = st.session_state.get("joined_result")
    if saved is not None and saved[0] == key:
        st.success(f"Learned from {len(ordinary):,} ordinary flows and {len(rows)} answers. {int(saved[1]['marked'].sum()):,} of {len(saved[1]):,} flows are marked as attacks. Look at the top of the list first.")
        st.dataframe(saved[1].head(500), hide_index=True, width="stretch", column_config=_FLOW_COLUMNS | {
            "like an attack": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
            "marked": st.column_config.CheckboxColumn("Marked", help="More like an attack than 99 of 100 flows of your recording, or at least 0.5")})
        st.download_button("Download all flows in this order (CSV)", data=ui.csv_bytes(saved[1]), file_name="triagemind_recording_and_answers.csv", mime="text/csv",
                           icon=":material/download:", key="joined_download")
    counts = joined_detector.has_counts(ordinary, alerts)
    st.caption(("Both files hold the counts over the last connections (ct_src_ltm and the others), so these are used too. " if counts else "The counts over the last connections (ct_src_ltm and the "
                "other ct_ fields) are not in both files. With them the order gets better. ")
               + "Tested once on 14 recordings of two other collections, CTU-13 and IoT-23: with the counts the ROC-AUC was 0.98 on average and 0.90 on the hardest recording, and 0.97 when 5% of the "
               "\"ordinary\" recording were attacks. With the six fields only it was 0.95, 0.75 and 0.94. Two wrong answers cost about 0.02. Marks, with the counts: in two recordings of a real home network 91% and 96% of the scan flows were marked and "
               "0.8% and 4.4% of the ordinary flows, on GeNIS 98% and 0.3%. A flow without a mark can still be an attack.")


def store_key(flows: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(flows).to_numpy().tobytes()).hexdigest()[:16]


def _render_teach_network(frame: pd.DataFrame) -> None:
    """Twenty typical flows for the analyst to label, and a small detector for this network trained on them (src/pipeline/local_detector.py)."""
    flows = local_detector.usable(frame.head(local_detector.LARGEST))
    count = local_detector.LABELS
    if len(flows) < MIN_TEACH_FLOWS:
        st.caption(f"What helps: labels from this network. With at least {MIN_TEACH_FLOWS} flows in the file, this page picks {count} typical ones to label.")
        return
    with st.expander(f"Teach TriageMind this network with {count} answers", icon=":material/school:"):
        st.write(f"These {count} flows stand for {count} groups of similar flows in your file. **Tick every flow that is an attack.** The others count as normal traffic. "
                 "A small detector then learns from your answers and scores every flow of the file.")
        key = store_key(flows)
        if st.session_state.get("teach_key") != key:
            st.session_state["teach_key"], st.session_state["teach_rows"] = key, local_detector.flows_to_label(flows)
            st.session_state.pop("teach_result", None)
        rows = st.session_state["teach_rows"]
        table = flows.iloc[rows].reset_index(drop=True)
        table.insert(0, "attack", False)
        edited = st.data_editor(table, hide_index=True, width="stretch", height="content", key=f"teach_{key}", disabled=list(local_detector.FIELDS), column_config=_FLOW_COLUMNS | {
            "attack": st.column_config.CheckboxColumn("Attack?")})
        looked = st.checkbox(f"I looked at all {count} flows", key=f"teach_looked_{key}")
        if st.button("Learn from my answers", key="teach_button", disabled=not looked) and require("triage"):
            given = {row: bool(a) for row, a in zip(rows, edited["attack"])}
            if (chance := local_detector.attack_chances(flows, given)) is None:
                st.error("All answers are the same, so nothing can be learned. Use a file that holds both normal flows and attacks.")
            else:
                audit("teach_network", f"{len(flows)} flows", f"{sum(given.values())} of {count} labelled flows are attacks")
                scored = flows.assign(**{"chance of an attack": chance})
                scored.insert(0, "row", np.flatnonzero(frame.index.isin(flows.index)) + 1)
                st.session_state["teach_result"] = scored.sort_values("chance of an attack", ascending=False)
        result = st.session_state.get("teach_result")
        if result is not None:
            found = int((result["chance of an attack"] >= 0.5).sum())
            st.success(f"{found:,} of {len(result):,} flows look like attacks to the new detector.")
            st.dataframe(result.head(500), hide_index=True, width="stretch", column_config=_FLOW_COLUMNS | {
                "chance of an attack": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
            st.download_button("Download all flows with their score (CSV)", data=ui.csv_bytes(result), file_name="triagemind_new_network.csv", mime="text/csv", icon=":material/download:")
        st.caption("Tested on three public networks: with 20 answers picked this way, the detector's ROC-AUC was 0.92 to 0.93 on average, and 0.73 in the worst of 60 repeats "
                   "(1.0 is perfect, 0.5 is guessing). It says only whether a flow looks like an attack, not which type. It is kept until you close this tab.")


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
            st.error(f"Could not read this CSV: {ui.literal(error)}")
            return
    if frame.empty:
        st.error("The uploaded file contains no flow records.")
        return
    other_network = source == SOURCE_UPLOAD and _render_network_check(frame)

    triage_tab, diagnostics_tab = st.tabs(["Triage", "Classifier diagnostics (original model)"])
    with triage_tab:
        _render_integrated_triage(frame, other_network)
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
        st.error(f"Could not classify this CSV: {ui.literal(error)}")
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
                st.error(f"Sensitivity diagnostic could not run: {ui.literal(error)}")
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

    csv_data = ui.csv_bytes(results)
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


REASON_WORDS = (  # the pipeline's reasons, in words; the downloaded report keeps the exact ones
    (r"classifier confidence ([\d.]+) < validated threshold ([\d.]+)", "The classifier is only {0:.0%} sure of the type. It needs {1:.0%}."),
    (r"classifier confidence ([\d.]+) < own limit ([\d.]+)", "The classifier is {0:.0%} sure. Your own saved decisions show that it needs {1:.0%} here."),
    (re.escape(NO_OWN_LIMIT), "Your own saved decisions show that the classifier is wrong too often here, at every level of certainty. So a person decides every alert."),
    (r"classifier predicts Normal with confidence ([\d.]+) >= ([\d.]+)", "The classifier sees normal traffic and is {0:.0%} sure. It needs {1:.0%}."),
    (r"classifier ([\d.]+) >= ([\d.]+)", "The classifier is {0:.0%} sure of the type. It needs {1:.0%}."),
    (r"mapping confidence ([\d.]+) < threshold ([\d.]+)", "The best technique is not certain enough: C(x) is {0:.2f} and must be at least {1:.2f}."),
    (r"mapping ([\d.]+) >= ([\d.]+)", "The best technique is certain enough: C(x) is {0:.2f} and must be at least {1:.2f}."),
    (r"(T[\d.]+) was accepted for (\d+) of (\d+) rated (\w+) alerts: chance ([\d.]+) >= ([\d.]+)",
     "People accepted {0} for {1} of {2} rated {3} alerts. The chance that it fits is {4:.2f} and must be at least {5:.2f}."),
    (r"(T[\d.]+) was accepted for (\d+) of (\d+) rated (\w+) alerts: chance ([\d.]+) < ([\d.]+); mapping confidence .*",
     "The best technique is not certain enough: people accepted {0} for {1} of {2} rated {3} alerts. The chance that it fits is {4:.2f} and must be at least {5:.2f}."),
    (r"(T[\d.]+) was not rated yet for (\w+) alerts: chance ([\d.]+) < ([\d.]+); mapping confidence .*",
     "The best technique is not certain enough: nobody has rated {0} for {1} alerts yet. The chance that it fits is {2:.2f} and must be at least {3:.2f}."),
    (r"nobody has rated a technique for (\w+) alerts yet", "No technique is recommended, because people have not rated any {0} alert yet."),
    (re.escape(OTHER_NETWORK), "This file does not look like the network TriageMind learned from. So it closes nothing and recommends nothing here: a person decides."),
    (r"technique ID verified in local corpus", "The technique exists in MITRE ATT&CK."))


def reason_words(reason: str) -> str:
    for pattern, words in REASON_WORDS:
        if found := re.fullmatch(pattern, reason):
            return words.format(*(float(g) if "." in g and not g.startswith("T") else g for g in found.groups()))
    return reason


def _render_report(report: dict, frame_row: pd.Series) -> None:
    decision = report["decision"]["outcome"]
    box = st.error if decision == ABSTENTION_MESSAGE else st.success if decision == "Recommendation" else st.info
    box(f"Decision: {decision}")
    st.caption("\n".join(f"- {reason_words(reason)}" for reason in report["decision"]["reasons"]))

    category = report["attack_category"]
    severity = report["severity"]
    left, middle, right = st.columns(3)
    left.metric("Attack category", category["predicted"], f"p = {category['probability']:.3f}", delta_color="off", delta_arrow="off")
    others = category.get("possible", [])[1:]
    if others and category.get("possible_from") == "all names":
        left.caption(f"Also fits: **{', '.join(others)}**", help="The dataset lists many connections under several attack names, so the app gives every name that fits. "
                     "In the one report on the test data, the mean F1 of the nine attack names is 0.78 with all names (0.79 if the destination port is known), 0.66 with the earlier short list and 0.51 with one name."
                     + (f" The destination port {category['destination_port_used']} was used." if category.get("destination_port_used") is not None else ""))
    elif others:
        left.caption(f"Could also be: **{', '.join(others)}**", help="Some attack types look the same in the flow data, so one name is often not "
                     "enough. In the test data the right type was in this short list for 87% of attacks, and was the single answer for 77%.")
    if category["predicted"] in SEVERAL_NAMES:
        left.caption(f"One of several names: {SEVERAL_NAMES[category['predicted']]:.0%} of the {category['predicted']} records in the dataset's full recording are "
                     "listed there under at least one other attack name too.")
    formula = f"R(x) = {severity['risk_score']:.3f}"
    if "formula_severity" in severity:
        formula = f"formula says {severity['formula_severity']}, {formula}"
    middle.metric("Severity", severity["severity"], formula, delta_color="off", delta_arrow="off")
    mapping = report["confidence"]["mapping_confidence"]
    tau_map = report["confidence"]["mapping_threshold"]
    ranked, chosen_by = report.get("technique_ranking") or [], (report["selected_technique"] or {}).get("chosen_by")
    if ranked and chosen_by != "present":  # since v10 the ratings of earlier alerts count
        right.metric(f"Chance that {ranked[0]['technique_id']} fits", f"{ranked[0]['chance']:.2f}", f"needs {LEAST_CHANCE:.2f}", delta_color="off", delta_arrow="off")
    else:
        right.metric("ATT&CK mapping confidence C(x)", "n/a" if mapping is None else f"{mapping:.3f}",
                     "no threshold" if tau_map is None else f"needs {tau_map:.3f}", delta_color="off", delta_arrow="off")
    if decision == DECISION_NO_ATTACK:
        st.caption("The classifier sees no attack, so this severity leads to no action. It is shown for openness. A busy normal flow can still get Medium or High, "
                   "because severity also looks at how much traffic there is.")
    labels = {c: frame_row[c] for c in ("attack_cat", "label") if c in frame_row.index}
    if labels:
        st.caption("Dataset label, for reference only: " + ", ".join(f"{k} = {ui.literal(v)}" for k, v in labels.items()))

    why, attack, explanation, evidence, technical = st.tabs(["Why this severity", "ATT&CK techniques", "Explanation and actions",
                                                             "Evidence", "Technical details"])
    with why:
        _render_severity(report, frame_row)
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
    _render_decision(report)
    st.download_button(
        "Download this report (JSON)",
        data=json.dumps(report, indent=2, default=str).encode("utf-8"),
        file_name=f"triagemind_flow_report_{report['trace']['input_sha256'][:12]}.json",
        mime="application/json", icon=":material/download:",
    )


def _render_decision(report: dict) -> None:
    """The analyst's own answer, saved next to TriageMind's. Closing an alert that it calls an attack needs a written reason."""
    fingerprint, category = report["trace"]["input_sha256"], report["attack_category"]
    key = fingerprint[:16]
    with st.container(border=True):
        st.markdown("#### Your decision")
        earlier = DatabaseManager().get_flow_decisions(fingerprint, limit=1)
        if earlier:
            last = earlier[0]
            st.success(f"Saved: **{second_look.ANALYST_WORDS[last['analyst_says']]}**, **{second_look.ACTIONS[last['action']].lower()}** "
                       f"({last['username']}, {last['created_at'][:16].replace('T', ' ')} UTC). A new answer is added; the old one stays in the list.")
        left, right = st.columns(2)
        says = left.radio("Is this an attack?", list(second_look.ANALYST_WORDS), index=None, horizontal=True, key=f"says_{key}", format_func=second_look.ANALYST_WORDS.get)
        action = right.radio("What do you do with the alert?", list(second_look.ACTIONS), index=None, horizontal=True, key=f"action_{key}", format_func=second_look.ACTIONS.get)
        asked = second_look.needs_reason(action, category["predicted"])
        if asked:
            signals = ", ".join(f"{_field_words(f['feature'])} ({f['value']:,.6g})" if isinstance(f["value"], (int, float)) else _field_words(f["feature"]) for f in report["supporting_features"][:3])
            st.warning(f"**Take a second look.** TriageMind calls this an attack: {category['predicted']}, {category['probability']:.0%} sure. "
                       + (f"Strongest signals: {signals}. " if signals else "")
                       + "In our timed study, people closed 40 of 60 real attacks, and TriageMind had called 39 of those 40 an attack.")
        reason = st.text_input("Why is it safe to close?" if asked else "Note (optional)", key=f"reason_{key}", max_chars=500,
                               placeholder="for example: nightly backup between two known servers" if asked else "")
        if st.button("Save my decision", key="save_decision", icon=":material/save:") and require("triage"):
            missing = second_look.problem(says, action, reason, category["predicted"])
            if missing:
                st.error(missing)
            elif DatabaseManager().save_flow_decision(current_user(), {
                    "input_sha256": fingerprint, "flow_id": str(report.get("flow_id") or ""), "tm_category": category["predicted"],
                    "tm_probability": float(category["probability"]), "tm_severity": report["severity"]["severity"],
                    "tm_decision": report["decision"]["outcome"], "analyst_says": says, "action": action, "reason": reason.strip()}):
                audit("analyst_decision", f"flow {report.get('flow_id') or key}", f"{action}; says {says}; TriageMind: {category['predicted']}")
                st.rerun()
            else:
                st.error("The decision could not be saved.")
        st.caption(_own_limit_words(_own_limit()))


def _own_limit() -> dict:
    """The limit that follows from the decisions saved on this computer (src/pipeline/own_limit.py)."""
    return own_limit.from_decisions(DatabaseManager().get_flow_decisions(limit=5000))


def _own_limit_words(found: dict) -> str:
    counted = f"{found['judged']} alerts have a clear answer from you or your team"
    if found["limit"] is None:
        return f"{counted}. From {found['needed']} on, TriageMind works out from them how sure it must be **in your organisation**, and sends more alerts to a person if needed."
    if found["limit"] > 1:
        return f"{counted}, and TriageMind was wrong in {found['wrong']}. No limit keeps its errors at 5%, so every alert goes to a person."
    return (f"{counted}, and TriageMind was wrong in {found['wrong']}. To stay at 5% errors here it must be at least {found['limit']:.0%} sure; alerts below that go to a person. "
            "Tested on real incidents of 159 organisations: with their own limit 2.5% of the recommendations were wrong, without a limit 33%.")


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
            origin = f"tested on {severity['critical_rule_tested_on']}" if severity.get("critical_rule_tested_on") else "learned from 530 rated alerts"
            st.caption(f"High becomes Critical because of a rule {origin}: {severity['critical_reason']}.")
        else:
            st.caption(f"High becomes Critical because R(x) is at least {severity['severity_thresholds'][2]:.2f}.")
    if severity.get("possible_critical"):
        st.warning(f"This High alert may be Critical: {severity['possible_critical']}. Reviewers called such alerts Critical in one round and High in "
                   "another, so the level stays High. Read it first.")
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


PRIORITY_TESTED = ("The table is learned from two reviewers. On cases left out of the learning it gave exactly their answer in 38 and 40 of 48 cases; the earlier "
                   "table, set by hand, in 26 and 24 (results/learned_priority_v1).")


def _render_priority(report: dict, alert: pd.Series | None = None) -> None:
    """Flow severity combined with the importance of the target: from the organisation's own list of machines, or chosen by the analyst (src/risk/priority_v2.py)."""
    flow, questions = report.get("flow_id", ""), "three questions"
    machines = machine_list() if alert is not None else None
    found = machines.find(alert.to_dict()) if machines else None
    choice = render_found(found, flow) if found else None
    if choice is None:
        choice = st.selectbox("How important is the targeted machine to your organisation? (what the business loses if it is harmed)",
                              ("not given", *IMPORTANCE, questions), key=f"importance_{flow}",
                              format_func=lambda c: "I am not sure: ask me three questions" if c == questions else c,
                              help="The data set has no information about the machines, so you choose it. With a list of your machines (above) TriageMind finds it by itself.")
    if choice == questions:
        columns = st.columns(3)
        given = {name: column.selectbox(text, tuple(HARM), key=f"harm_{name}_{flow}") for column, (name, text) in zip(columns, QUESTIONS.items())}
        found = importance_from_harm(**given)
        choice = found["importance"]
        st.caption(f"Importance: **{choice}**, because of {found['because_of']}. The highest of the three counts, as in the US standard FIPS 200.")
    table, said = _priority_table() if choice != "not given" else (None, PRIORITY_TESTED)
    result = organisational_priority(report["severity"]["severity"], None if choice == "not given" else choice, table)
    st.markdown(f"#### Priority for your organisation: {ui.badge(result['priority'])}", unsafe_allow_html=True)
    st.caption(f"{result['explanation']} {said}")


TABLES = ("Learned from two reviewers", "NIST SP 800-30", "Our own table")


def _priority_table() -> tuple[dict, str]:
    """The table that combines severity and importance: the learned one, the published one of NIST, or the organisation's own."""
    chosen = st.radio("Table for the priority", TABLES, horizontal=True, key="priority_table", help="The learned table comes from 48 cases of an imagined company. NIST SP 800-30 (Table I-2) is a US standard for "
                      "risk assessments. The learned table is never more than one level away from it.")
    if chosen == TABLES[0]:
        return load_table(), PRIORITY_TESTED
    if chosen == TABLES[1]:
        return NIST_TABLE, "From NIST SP 800-30, Table I-2: the flow severity stands for the likelihood of harm, the importance for the impact."
    st.caption("Fill in what your organisation wants: one priority for each severity (rows) and importance (columns). It is kept until you close this tab.")
    if "own_priority_table" not in st.session_state:
        st.session_state["own_priority_table"] = pd.DataFrame(load_table()).T.rename_axis("flow severity").reset_index()
    edited = st.data_editor(st.session_state["own_priority_table"], hide_index=True, width="stretch", key="own_priority_editor", disabled=["flow severity"],
                            column_config={level: st.column_config.SelectboxColumn(f"importance {level}", options=list(IMPORTANCE), required=True) for level in IMPORTANCE})
    try:
        own = checked({row["flow severity"]: {level: row[level] for level in IMPORTANCE} for row in edited.to_dict("records")})
        st.session_state["own_priority_checked"] = own  # also for the list of many alerts
        return own, "From your own table."
    except ValueError:
        st.warning("Your table has an empty cell, so the learned table is used.")
        return load_table(), PRIORITY_TESTED


def _table_in_use() -> tuple[dict, str]:
    """The table that was last chosen beside an alert, for the list of many alerts."""
    chosen = st.session_state.get("priority_table", TABLES[0])
    tables = {TABLES[1]: NIST_TABLE, TABLES[2]: st.session_state.get("own_priority_checked")}
    return (tables[chosen], chosen) if tables.get(chosen) else (load_table(), TABLES[0])


def _render_severity(report: dict, alert: pd.Series | None = None) -> None:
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
    _render_priority(report, alert)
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


def _technique_table(rows: list[dict]) -> None:
    table = pd.DataFrame(rows)
    table["tactics"] = [", ".join(t) if isinstance(t, (list, tuple)) else str(t) for t in table["tactics"]]
    st.dataframe(
        table[["rank", "technique_id", "name", "tactics", "retrieval_score", "reference_url"]], hide_index=True, width="stretch",
        column_config={"technique_id": "ID", "name": "technique",
                       "retrieval_score": st.column_config.ProgressColumn("text similarity", format="%.2f", min_value=0, max_value=1),
                       "reference_url": st.column_config.LinkColumn("MITRE page", display_text="open")})


def _render_techniques(report: dict) -> None:
    selected = report["selected_technique"]
    if selected:
        st.success(f"Selected: {selected.get('technique_id', '')} {selected.get('name', '')}")
    else:
        st.info("No technique was selected for this flow. The closest matches are listed for the analyst.")
    method = (report["trace"].get("retrieval_config") or {}).get("method") or "not run"
    if report.get("technique_ranking"):  # since v10
        _render_ranking(report)
        with st.expander("The text search alone"):
            _technique_table(report["mitre_candidates"] + report.get("more_candidates", []))
            st.caption(f"Ranking: {method}. These are text matches to ATT&CK descriptions. Gemini gets the first five of this list.")
    elif report["mitre_candidates"]:
        _technique_table(report["mitre_candidates"])
        if report.get("more_candidates"):
            with st.expander(f"{len(report['more_candidates'])} more suggestions"):
                _technique_table(report["more_candidates"])
                st.caption("For the analyst only: the decision and Gemini use the first five. In the study with 60 alerts, the first five held a "
                           "technique that both reviewers accept for 33 alerts, and the first ten for 41.")
        st.caption(f"Ranking: {method}. These are text matches to ATT&CK descriptions, not proof that a technique was used.")
    else:
        st.write("No verified candidate was retrieved.")
    before = report.get("accepted_before")
    if before:
        st.markdown(f"**What reviewers accepted for {report['attack_category']['predicted']} alerts**")
        st.markdown("\n".join(f"- [{t['technique_id']}](https://attack.mitre.org/techniques/{t['technique_id'].replace('.', '/')}) {t['name']}: "
                              f"{t['accepted']} of {before['alerts']} rated alerts" for t in before["techniques"]))
        st.caption("A second list for you, from what two reviewers accepted in our study. In a check on 43 alerts, a list made from the other alerts put an accepted "
                   "technique first for 34; the search did for 19. The decision and Gemini do not use it.")
    if report["rejected_technique_ids"]:
        st.warning(f"Withheld unverifiable IDs: {report['rejected_technique_ids']}")


def _render_ranking(report: dict) -> None:
    category = report["attack_category"]["predicted"]
    rows = [{"technique_id": r["technique_id"], "name": r["name"], "tactics": ", ".join(r["tactics"]), "chance": r["chance"],
             "ratings": f"{r['accepted']} of {r['rated']}" if r["rated"] else "none yet", "search": str(r["search_rank"] or "not listed"),
             "reference_url": f"https://attack.mitre.org/techniques/{r['technique_id'].replace('.', '/')}/"} for r in report["technique_ranking"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "technique_id": "ID", "name": "technique", "chance": st.column_config.ProgressColumn("chance it fits", format="%.2f", min_value=0, max_value=1),
        "ratings": st.column_config.TextColumn("accepted", help=f"For how many of the rated {category} alerts two reviewers accepted this technique"),
        "search": st.column_config.TextColumn("search place", help="Place in the text search alone"), "reference_url": st.column_config.LinkColumn("MITRE", display_text="open")})
    st.caption("The order comes from the text search and from what two reviewers accepted for earlier alerts of the same type. In a check on 60 alerts, leaving out one at a "
               "time, the first technique was accepted for 34; with the search alone, for 19. A technique is a suggestion, not proof that it was used.")


MARKS = {  # the verifier's advisory flags about one statement, in words for the analyst
    "field_not_in_cited_evidence": "names a field that its lines do not show", "value_not_in_cited_evidence": "gives a number that its lines do not show",
    "category_not_in_cited_evidence": "names an attack type that its lines do not show", "technique_not_in_cited_evidence": "names a technique that its lines do not show",
    "indicator_not_in_cited_evidence": "names an address or a hash that its lines do not show", "timestamp_not_in_cited_evidence": "gives a time that its lines do not show",
    "weak_support_by_entailment": "may not follow from its lines", "second_reader_says_no": "a second reading found that its lines do not support it",
    "no_reason_in_cited_evidence": "its lines give no reason for this step", "possible_source_outcome_contradiction": "may contradict its lines",
    "absence_claim_requires_human_review": "says that something is missing", "causal_claim_requires_human_review": "claims a cause",
    "absolute_claim_requires_human_review": "sounds certain", "instruction_like_text_requires_review": "reads like an instruction"}


def review_marks(flags: list[str], field: str, index: int) -> list[str]:
    """What the analyst should check in one statement, from the verifier's flags such as 'value_not_in_cited_evidence:hypotheses[0]'."""
    names = [flag.split(":", 1)[0] for flag in flags if flag.endswith(f":{field}[{index}]")]
    return list(dict.fromkeys(MARKS[name] for name in names if name in MARKS))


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
    added = sum(len(a["added"]) for a in generation.get("citations_added") or [])
    if added:
        st.caption(f"{added} missing citation{'s were' if added > 1 else ' was'} added by a rule, because the statement names what the line says. "
                   "The words are Gemini's and were not changed.")
    data = decode_model_response(generation["response_text"])
    if data is None:
        st.write(ui.literal(generation["response_text"]))
        return
    flags = (generation.get("verifier") or {}).get("flags") or []
    sections = (("summary_claims", "Summary"), ("observed_facts", "Observed facts"),
                ("hypotheses", "Hypotheses"), ("recommended_actions", "Suggested actions"))
    for field, heading in sections:
        items = data.get(field) or []
        if items:
            st.markdown(f"**{heading}**")
            for index, item in enumerate(items):
                refs = ", ".join(item.get("evidence_refs", []) or [])
                extra = f" _(uncertainty: {ui.literal(item['uncertainty'])})_" if item.get("uncertainty") else ""
                check = review_marks(flags, field, index)
                st.markdown("- " + ui.literal(item.get("text", "")).replace("\n", " ") + f"{extra} `[{refs}]`" + (f"  \n  :orange[**Check:** {'; '.join(check)}.]" if check else ""))
    if (generation.get("verifier") or {}).get("entailment_check") == "MODEL_NOT_ON_THIS_COMPUTER":
        st.caption("The model that checks whether a claim follows from its lines is not on this computer, so this check was skipped. "
                   "`python -m src.ai.entailment_check` downloads it once (about 700 MB).")
    second = (generation.get("verifier") or {}).get("second_reader")
    if second == "DONE":
        st.caption("Gemini read each statement again in a second request that showed only the statement and its evidence lines. Recommended steps are not read again.")
    elif second:
        st.caption(f"The second reading of the statements did not work ({second}), so only the other checks were made.")
    if data.get("mitre_mappings"):
        st.markdown("**Model-proposed ATT&CK mappings (from retrieved candidates only)**")
        first = report["mitre_candidates"][0]["technique_id"] if report.get("mitre_candidates") else None
        rows = [{**mapping, "first in the search too": "yes" if mapping.get("technique_id") == first else "no"} for mapping in data["mitre_mappings"] if isinstance(mapping, dict)]
        st.dataframe(pd.DataFrame(rows).astype(str), hide_index=True, width="stretch")
        st.caption("Look twice at a technique that is not first in the search. In a test with 196 sentences whose technique is known, Gemini was right in 81 of 107 answers (76%) when the search "
                   "put the same technique first, and in 47 of 89 (53%) when it did not.")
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
            "ATT&CK candidates to Google's Gemini API. A second request sends the statements and their "
            "evidence lines again, to check them. It may incur API charges. Batch triage "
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


def _render_integrated_triage(frame: pd.DataFrame, other_network: bool) -> None:
    try:
        pipeline = _load_pipeline()
    except Exception as error:  # Missing artifacts or offline model cache.
        st.error(f"The integrated pipeline could not load: {error}")
        st.caption(f"The files it needs are listed in configs/{DEFAULT_CONFIG.name}. Missing models can be rebuilt with scripts/build_app_models_v5.py.")
        return
    render_machines(frame)
    index, shown = _choose_flow(frame)
    row = frame.iloc[index]
    _flow_facts(row)
    port = _known_port(row)
    mode, consent = _analysis_mode_selector()
    key = f"{_row_key(row)}-{other_network}-{port}"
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
                report = pipeline.triage(row.drop(labels=_label_columns(frame)).to_dict() | ({} if port is None else {PORT_FIELDS[0]: port}), flow_id=flow_id,
                                         generator=generator, other_network=other_network, own_limit=_own_limit()["limit"])
            if report.get("generation") is not None:
                report["generation"]["model"] = getattr(generator, "model", DEFAULT_MODEL)
                report["analysis_mode"] = "gemini"
            else:
                report["analysis_mode"] = "offline"
        except FlowInputError as error:
            st.error(f"Input rejected: {ui.literal(error)}")
        except Exception as error:  # Keep the page usable on unexpected failures.
            st.error(f"Triage failed: {ui.literal(error)}")
        else:
            st.session_state["integrated_report"] = (key, report)
            audit("flow_triage", f"flow {flow_id}", f"{report['decision']['outcome']}; {report['analysis_mode']}")
            st.session_state.setdefault("triage_history", []).append(_summary_row(report, flow_id) | {
                "time": pd.Timestamp.now().strftime("%H:%M:%S"), "mode": report["analysis_mode"]})
    stored = st.session_state.get("integrated_report")
    if stored and stored[0] == key:
        _render_report(stored[1], row)
    _render_batch(frame.iloc[shown], pipeline, other_network)
    _render_session_history()


def _known_port(row: pd.Series) -> int | None:
    """The destination port from the record or from the analyst. The official files of the data set leave it out; every firewall knows it."""
    if (port := destination_port(row)) is not None:
        ui.chips([("destination port", str(port))])
        return port
    text = st.text_input("Destination port, if you know it (optional)", key=f"port_{_row_key(row)}", max_chars=5,
                         help="Used only for the list of attack names. It mostly helps to recognise Shellcode.").strip()
    if not text:
        return None
    if (port := destination_port({PORT_FIELDS[0]: text})) is None:
        st.warning("A port is a whole number from 0 to 65535. It was not used.")
    return port


def _summary_row(report: dict, name: str) -> dict:
    techniques = report.get("technique_ranking") or report["mitre_candidates"]
    return {"flow": name, "attack type": report["attack_category"]["predicted"], "probability": report["attack_category"]["probability"],
            "severity": report["severity"]["severity"], "formula": report["severity"].get("formula_severity", ""), "R(x)": report["severity"]["risk_score"],
            "best technique": techniques[0]["technique_id"] if techniques else "",
            "mapping confidence": report["confidence"]["mapping_confidence"], "decision": report["decision"]["outcome"]}


_FLOW_COLUMNS = {"proto": "protocol", "dur": "seconds", "spkts": "packets sent", "dpkts": "packets back", "sbytes": "bytes sent", "dbytes": "bytes back"}
SUMMARY_COLUMNS = {"probability": st.column_config.NumberColumn(format="%.3f"), "R(x)": st.column_config.NumberColumn(format="%.3f"),
                   "mapping confidence": st.column_config.NumberColumn(format="%.3f")}


def _render_batch(frame: pd.DataFrame, pipeline: FlowTriagePipeline, other_network: bool) -> None:
    with st.expander(f"Triage many flows at once (offline, up to {MAX_BATCH_TRIAGE})", icon=":material/stacks:",
                     expanded="batch_result" in st.session_state):
        limit = min(MAX_BATCH_TRIAGE, len(frame))
        count = int(st.number_input("How many of the flows shown above, from the top", min_value=1, max_value=limit, value=min(20, limit)))
        source = f"{len(frame)}-{_row_key(frame.iloc[0])}-{_row_key(frame.iloc[-1])}-{other_network}"
        if st.button("Run batch triage", key="batch_triage_button") and require("triage"):
            audit("batch_triage", f"{count} flows", "offline")
            rows, chances, progress, own = [], [], st.progress(0.0, text="Starting..."), _own_limit()["limit"]
            for i in range(count):
                record = frame.iloc[i]
                name = str(record["id"]) if "id" in frame.columns else str(i + 1)
                try:
                    report = pipeline.triage(record.drop(labels=_label_columns(frame)).to_dict(), flow_id=name, other_network=other_network, own_limit=own)
                    rows.append(_summary_row(report, name))
                    chances.append(report["severity"]["components"]["P_A"])
                except FlowInputError as error:
                    rows.append({"flow": name, "decision": f"INPUT REJECTED: {error}"})
                    chances.append(float("nan"))
                progress.progress((i + 1) / count, text=f"{i + 1} of {count}")
            progress.empty()
            st.session_state["batch_result"] = (source, pd.DataFrame(rows))
            _start_group_review(frame.iloc[:count], pd.DataFrame(rows), np.asarray(chances, float))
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
        table, table_name = _table_in_use()
        listed = with_priorities(result, frame.iloc[:len(result)], table)
        if "priority" in listed:
            st.caption("The most urgent alerts for your organisation come first. The priority joins the flow severity and the importance of the machine in your list. "
                       f"Table used: {table_name}.")
        st.dataframe(listed, hide_index=True, width="stretch", column_config=SUMMARY_COLUMNS)
        st.download_button("Download these results (CSV)", data=ui.csv_bytes(listed),
                           file_name="triagemind_batch_triage.csv", mime="text/csv", icon=":material/download:")
        _render_group_review()


def _start_group_review(flows: pd.DataFrame, result: pd.DataFrame, chances: np.ndarray) -> None:
    """Put the alerts that need an analyst into groups that look the same (src/pipeline/alert_groups.py)."""
    wanted = np.flatnonzero(((result["decision"] == ABSTENTION_MESSAGE) & np.isfinite(chances)).to_numpy())
    st.session_state.pop("group_review", None)
    if len(wanted) < 2:
        return
    part, said = flows.iloc[wanted].reset_index(drop=True), result.iloc[wanted].reset_index(drop=True)
    queue = ReviewQueue(part, said["attack type"], chances[wanted], urgency=said["severity"].map({"Low": 0, "Medium": 1, "High": 2, "Critical": 3}))
    st.session_state["group_review"] = {"queue": queue, "said": said, "flows": part, "round": 0}


def _render_group_review() -> None:
    state = st.session_state.get("group_review")
    if not state:
        return
    queue, said, flows = state["queue"], state["said"], state["flows"]
    st.markdown("#### Check the alerts that look the same together")
    step, total = queue.next(), len(flows)
    st.progress(1 - queue.left() / total, text=f"{total - queue.left()} of {total} alerts have an answer; you opened {len(queue.answers)}. {queue.groups_at_start} groups at the start.")
    if step is None:
        answers = said[["flow", "attack type", "severity"]].assign(**{"your answer": ["Attack" if queue.decided[i] else "Not an attack" for i in range(total)],
                                                                     "opened": ["yes" if i in queue.answers else "no, same as its group" for i in range(total)]})
        st.success(f"All {total} alerts have an answer: {sum(queue.decided.values())} attacks and {total - sum(queue.decided.values())} others. You opened {len(queue.answers)} of them ({len(queue.answers) / total:.0%}).")
        st.dataframe(answers, hide_index=True, width="stretch")
        st.download_button("Download the answers (CSV)", data=ui.csv_bytes(answers), file_name="triagemind_group_review.csv", mime="text/csv", icon=":material/download:")
        return
    group, wanted = step
    first = flows.iloc[wanted[0]]
    st.write(f"This group has **{len(group)} alert{'s' if len(group) > 1 else ''}**: {said['attack type'].iloc[wanted[0]]}, {first['proto']}, service "
             f"{'not named' if str(first['service']) == '-' else ui.literal(first['service'])}, state {ui.literal(first['state'])}. "
             + (f"Open these {len(wanted)}." if len(wanted) < len(group) else "Open all of them."))
    table = pd.DataFrame({"attack": False, "flow": said["flow"].iloc[wanted].to_numpy(), "severity": said["severity"].iloc[wanted].to_numpy(),
                          "chance of an attack": queue.chance[wanted], **{c: flows[c].iloc[wanted].to_numpy() for c in ("dur", "spkts", "dpkts", "sbytes", "dbytes", "sttl", "ct_dst_src_ltm") if c in flows}})
    edited = st.data_editor(table, hide_index=True, width="stretch", height="content", key=f"group_{state['round']}", disabled=[c for c in table if c != "attack"], column_config=_FLOW_COLUMNS | {
        "chance of an attack": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1), "sttl": "time to live", "ct_dst_src_ltm": "recent flows, same two",
        "attack": st.column_config.CheckboxColumn("Attack?")})
    same = st.radio("Your answer", GROUP_ANSWERS, index=None, horizontal=True, key=f"group_same_{state['round']}")
    if st.button("Save and go on", key=f"group_save_{state['round']}", icon=":material/arrow_forward:") and require("triage"):
        given = {int(a): bool(v) if same == GROUP_ANSWERS[2] else same == GROUP_ANSWERS[0] for a, v in zip(wanted, edited["attack"])}
        if same is None:
            st.error("Choose one of the three answers first.")
        elif same != GROUP_ANSWERS[2] and edited["attack"].any():
            st.error(f"You ticked alerts and chose \"{same}\". Choose \"{GROUP_ANSWERS[2]}\" or remove the ticks.")
        else:
            queue.answer(given)
            audit("group_review", f"group of {len(group)} alerts", f"{sum(given.values())} of {len(given)} opened alerts are attacks")
            state["round"] += 1
            st.rerun()
    st.caption("If every opened alert is an attack, the whole group counts as one. If the answers differ, the group is split and you see more of it. An alert is only closed after you "
               "looked at it. On the 47,401 alerts of the official test file, 39% had to be opened this way, and no attack was closed by mistake when the answers were right.")


def _render_session_history() -> None:
    history = st.session_state.get("triage_history")
    if not history:
        return
    with st.expander(f"Triaged in this session ({len(history)})", icon=":material/history:"):
        table = pd.DataFrame(history[::-1])
        st.dataframe(table, hide_index=True, width="stretch", column_config=SUMMARY_COLUMNS)
        left, right = st.columns([1, 3])
        left.download_button("Download (CSV)", data=ui.csv_bytes(table),
                             file_name="triagemind_session_history.csv", mime="text/csv")
        if right.button("Clear this list"):
            del st.session_state["triage_history"]
            st.rerun()
        st.caption("Kept only until you close or refresh this browser tab.")
