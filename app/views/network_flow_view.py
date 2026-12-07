"""Streamlit demonstration for UNSW-NB15 attack-category classification."""

import pandas as pd
import streamlit as st

from src.triage.network_classifier import (
    MAX_CSV_UPLOAD_BYTES,
    format_flow_context,
    load_attack_classifier,
    predict_attack_categories,
    validate_upload_size,
    verify_flow_candidates,
)
from src.triage.mitre_retrieval import MitreRetriever


@st.cache_resource
def _load_classifier():
    return load_attack_classifier()


@st.cache_resource
def _load_mitre_retriever():
    return MitreRetriever()


def render_network_flow_classifier() -> None:
    """Render a separate structured-flow classification workflow."""

    st.title("UNSW-NB15 Network-Flow Classification")
    st.write(
        "Classify structured network-flow rows with the saved Random Forest "
        "attack-category model. This research demonstration is separate from "
        "log triage and does not assign operational severity."
    )
    st.warning(
        "The model was trained for the UNSW-NB15 attack-category label space. "
        "Its output score is uncalibrated and must not be interpreted as a "
        "severity estimate or probability of compromise."
    )

    uploaded = st.file_uploader(
        "Upload a CSV with UNSW-NB15 compatible feature columns",
        type=["csv"],
        help=(
            "The model expects the 42 flow features used during training. "
            "Optional id, label, and attack_cat columns are excluded from inference. "
            "The research UI accepts files up to 50 MiB."
        ),
    )

    if uploaded is None:
        st.info(
            "Upload a compatible CSV to see attack-category predictions. "
            "The official UNSW-NB15 testing file is in "
            "data/datasets/unsw_nb15/ if you want to demonstrate the workflow."
        )
        return

    try:
        validate_upload_size(int(uploaded.size), MAX_CSV_UPLOAD_BYTES)
        uploaded.seek(0)
        frame = pd.read_csv(uploaded, low_memory=False)
        model = _load_classifier()
        results = predict_attack_categories(model, frame)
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
    st.dataframe(distribution, use_container_width=True, hide_index=True)
    st.caption(
        "The `model_score_uncalibrated` and candidate scores are raw model "
        "scores. They are not calibrated probabilities."
    )
    st.dataframe(results.head(500), use_container_width=True, hide_index=True)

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

    st.markdown("### Retrieve ATT&CK Candidates for This Flow")
    retrieval_methods = {
        "Semantic (Sentence-BERT)": "semantic",
        "Hybrid (alpha-weighted)": "hybrid",
        "Hybrid (RRF)": "rrf",
        "Lexical": "keyword",
    }
    retrieval_label = st.selectbox(
        "Flow retrieval method",
        options=list(retrieval_methods),
        key="flow_retrieval_method",
    )
    retrieval_alpha = st.slider(
        "Flow hybrid semantic α",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        key="flow_retrieval_alpha",
        disabled=retrieval_methods[retrieval_label] != "hybrid",
    )
    if st.button("Retrieve candidate techniques for selected flow"):
        try:
            retriever = _load_mitre_retriever()
            candidates = retriever.retrieve(
                query=flow_context,
                top_k=5,
                method=retrieval_methods[retrieval_label],
                alpha=retrieval_alpha,
            )
            candidates, rejected_candidates = verify_flow_candidates(
                candidates, retriever.verify_technique_id
            )
        except Exception as error:  # Show model/corpus setup failures in the page.
            st.error(f"ATT&CK retrieval could not run: {error}")
        else:
            if rejected_candidates:
                st.warning(
                    f"Withheld {len(rejected_candidates)} candidate(s) whose "
                    "ATT&CK identifier could not be verified in the local corpus."
                )
            if candidates:
                st.caption(
                    "Displayed identifiers were checked against the local ATT&CK "
                    "corpus; candidate relevance remains unverified."
                )
            for candidate in candidates:
                st.markdown(f"**{candidate['id']} — {candidate['name']}**")
                st.caption(
                    f"Candidate only · score {candidate['score']:.4f} · "
                    f"method {candidate['retrieval_method']}"
                )
                with st.expander(f"Description for {candidate['id']}"):
                    st.write(candidate["description"])
            st.warning(
                "Network-flow similarity to ATT&CK descriptions is not proof "
                "that a technique occurred. Validate every candidate against "
                "behavioral evidence."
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
        "severity labels. Severity assessment requires the separate, "
        "independently validated risk methodology described in the synopsis."
    )
