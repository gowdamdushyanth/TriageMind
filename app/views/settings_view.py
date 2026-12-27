"""Settings and capabilities: the active configuration of every TriageMind stage, read from the project files."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.ai.live_generator import DEFAULT_MODEL, gemini_configured
from src.database.db_manager import DEFAULT_DB_PATH, DatabaseManager
from src.security.access import IDLE_MINUTES, LOCKOUT_MINUTES, MAX_FAILURES, allowed, sign_in_required
from src.security.storage_crypto import key_file
from src.pipeline.flow_triage import load_pipeline_config

from . import ui
from .access import current_user
from .network_flow_view import SESSION_GEMINI_CALL_LIMIT

ROOT = Path(__file__).resolve().parents[2]
HUB = Path.home() / ".cache/huggingface/hub"
EMBEDDING_CACHE = HUB / "models--sentence-transformers--all-MiniLM-L6-v2/snapshots"
# Synopsis section 35 (implementation environment): component, purpose, Python distribution.
STACK = [
    ("Programming", "Python", None),
    ("Data processing", "pandas, NumPy", ("pandas", "numpy")),
    ("Machine learning", "scikit-learn (Random Forest, calibration, baselines), XGBoost", ("scikit-learn", "xgboost")),
    ("Explainability", "SHAP, permutation importance", ("shap",)),
    ("Embeddings", "Sentence-Transformers / Sentence-BERT (all-MiniLM-L6-v2)", ("sentence-transformers", "torch")),
    ("Vector retrieval", "FAISS for the attack-example search; exact NumPy ranking for network alerts", ("faiss-cpu",)),
    ("Statistics", "SciPy", ("scipy",)),
    ("Storage", "SQLite (incidents), JSON/CSV experiment files", None),
    ("Visualization", "Altair (app), Matplotlib (report figures)", ("altair", "matplotlib")),
    ("Interface", "Streamlit", ("streamlit",)),
    ("Live generation (optional)", "Google Gen AI SDK (Gemini)", ("google-genai",)),
]


def _critical_setting(rule: dict) -> str:
    """The rule for Critical in one sentence, from its own settings."""
    if not rule.get("setting"):
        return "?"
    lower = rule.get("lower") or {}
    states = [rule["state"]] if isinstance(rule.get("state"), str) else rule.get("state", [])
    return (f"level High, service {', '.join(rule.get('services', []))}, state {' or '.join(states)}, and at least {rule['setting']:,.0f} bytes returned"
            + (f", or {lower['setting']:,.0f} if the classifier says {' or '.join(lower['categories'])}" if lower else ""))


def _read_json(relative: str) -> dict | None:
    path = ROOT / relative
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def _sha256(path: str, modified: float) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _artifact_row(label: str, relative: str, expected_sha256: str | None = None) -> dict:
    path = ROOT / relative
    if not path.is_file():
        return {"artifact": label, "path": relative, "present": "MISSING", "size": "", "integrity": ""}
    size = path.stat().st_size
    integrity = "no recorded hash"
    if expected_sha256:
        actual = _sha256(str(path), path.stat().st_mtime)
        integrity = "SHA-256 matches record" if actual.lower() == expected_sha256.lower() else "SHA-256 DIFFERS from record"
    return {"artifact": label, "path": relative, "present": "yes",
            "size": f"{size / 1e6:.1f} MB" if size >= 1e5 else f"{size / 1e3:.1f} kB", "integrity": integrity}


def render_settings() -> None:
    """Render the active configuration of the application."""

    ui.page_header("Settings & Capabilities", "What each stage uses right now, read from the project's own files. Settings are shown here and changed only in "
                                              "the files named below, so every result can be traced to its settings.")

    try:
        pipeline = load_pipeline_config()
    except Exception as error:  # Show a missing or broken configuration in the page.
        st.error(f"The pipeline configuration could not be read: {error}")
        return
    artifacts = pipeline.get("artifacts", {})
    classifier = _read_json(artifacts.get("classifier_metadata", "")) or {}
    risk = _read_json(artifacts.get("risk_config", "")) or {}
    retrieval = _read_json(artifacts.get("retrieval_config", "")) or {}
    mapping = _read_json(artifacts.get("mapping_confidence_metadata", "")) or {}
    severity = _read_json(str(Path(artifacts.get("severity_model", "")).with_name("metadata.json"))) or {} if artifacts.get("severity_model") else {}

    critical = _read_json(artifacts.get("critical_rule", "")) or {}
    network_file = (_read_json(pipeline.get("network_check", "")) or {}).get("model", "")
    network = _read_json(str(Path(network_file).with_name("metadata.json"))) or {} if network_file else {}

    # ------------------------------------------------------------------ modes
    st.subheader("Analysis modes")
    configured = gemini_configured()
    ui.text_table(pd.DataFrame([
        {"mode": "Offline analysis", "status": "Available",
         "what it does": "Classifier, severity, Sentence-BERT ATT&CK retrieval, identifier verification, "
                         "confidence-based abstention and an extractive explanation, all on this machine."},
        {"mode": "Gemini analysis", "status": "Available (per-run approval)" if configured else "Not configured",
         "what it does": f"Adds a narrative from {DEFAULT_MODEL} (default sampling: the model ignores temperature) grounded on the evidence card and "
                         f"the retrieved ATT&CK candidates; the verifier withholds it if any citation or technique ID "
                         f"cannot be checked. At most {SESSION_GEMINI_CALL_LIMIT} calls per browser session. The "
                         "triage decision never depends on it."},
    ]))
    if not configured:
        st.caption("To enable Gemini analysis, put GEMINI_API_KEY in the project's .env file and restart the app.")

    # ------------------------------------------------------------------ pipeline
    st.subheader(f"Network-flow pipeline ({pipeline.get('pipeline_version', 'unknown version')})")
    weights = risk.get("weights", {})
    cuts = risk.get("severity_thresholds", {})
    level = risk.get("severity_level") or {}
    weight_text = ", ".join(f"{k} {weights[k]:.2f}" for k in ("P_A", "C_A", "E_X", "I_P", "T_I") if k in weights)
    cut_text = ", ".join(f"{k.replace('_', '/')} {cuts[k]:.2f}" for k in ("low_medium", "medium_high", "high_critical") if k in cuts)
    tau = classifier.get("abstention_threshold")
    tau_map = mapping.get("tau_map")
    details = "; not on this machine yet, see scripts/build_app_models_v5.py"
    if classifier:
        share = classifier.get("expected_share_of_normal_traffic")
        details = (f"; calibration: {classifier.get('calibration_method', '?')}; " + (f"expects {share:.0%} normal traffic; " if share is not None else "")
                   + f"{len(classifier.get('classes', []))} UNSW-NB15 categories, {len(classifier.get('feature_columns', []))} flow features")
    stages = [
        {"stage": "1. Attack classification",
         "active setting": pipeline.get("classifier_description", "Random Forest") + details,
         "chosen on": f"held-out folds of the official training file; final model trained on the {classifier.get('trained_on', 'whole official training file')}"},
        {"stage": "2. Classifier abstention",
         "active setting": "review if max calibrated probability < " + (f"{tau:.4f}" if tau is not None else "?"),
         "chosen on": pipeline.get("classifier_threshold_source", "")},
        {"stage": "3a. Severity level",
         "active setting": f"{level.get('source', 'cut-offs of R(x)')}; reads {level.get('inputs', 'R(x)')}",
         "chosen on": level.get("labels", "")},
        {"stage": "3b. Step from High to Critical", "active setting": _critical_setting(critical),
         "chosen on": critical.get("tested_on", "")},
        {"stage": "3c. Formula R(x), shown next to it",
         "active setting": f"{risk.get('formula', '')}; weights {weight_text}; cut-offs {cut_text}",
         "chosen on": (risk.get("fitted_from") or {}).get("labels", "")},
        {"stage": "4. ATT&CK retrieval",
         "active setting": f"{pipeline.get('retrieval_method', '?')} ranking ({retrieval.get('embedding_model', '?')}, "
                           f"exact cosine ranking) over ATT&CK Enterprise {retrieval.get('corpus_version_expected', '?')}; "
                           f"top {pipeline.get('top_k', '?')} candidates",
         "chosen on": "two reviewers' relevance ratings of flow candidates (results/human_study_v1/relevance)"},
        {"stage": "5. Identifier verification",
         "active setting": "every technique ID is checked against the local ATT&CK corpus; unverifiable IDs are withheld",
         "chosen on": "fixed rule"},
        {"stage": "6. Mapping confidence C(x)",
         "active setting": f"{mapping.get('model', '?')} on {', '.join(mapping.get('feature_names', []))}; "
                           "review if C(x) < " + (f"{tau_map:.4f}" if tau_map is not None else "?"),
         "chosen on": f"{mapping.get('tau_selection', '')} ({mapping.get('status', '')})"},
        {"stage": "7. Live generation", "active setting": "off unless the user picks Gemini analysis and a key is set; severity and decision never depend on it"
                                                          + ("; the prompt asks to cite every line used" if pipeline.get("strict_evidence") else "")
                                                          + (" and to give the reason of every recommended step" if pipeline.get("reasoned_actions") else ""),
         "chosen on": "191 recommended steps judged by people (results/human_study_v1/grounding_actions_v1); approval per run"},
        {"stage": "8. Checks of Gemini's answer", "active setting": "citations and technique IDs must exist, or the answer is withheld" + (", also inside its sentences" if pipeline.get("refuse_unknown_numbers") else "") + "; a rule adds missing citations; "
                                                                    "marks for unsupported mentions, steps without a reason and claims that may not follow from their lines"
                                                                    + ("; a second request reads every statement again" if pipeline.get("second_reader") else "")
                                                                    + ("; a good guess that names the category of its own line keeps no mark" if pipeline.get("clear_category_guesses") else ""),
         "chosen on": "statements judged by people, and planted errors (results/human_study_v1/grounding, grounding_strict_v1, results/second_reader_v1, guess_rule_v1, invented_numbers_v1)"},
    ]
    ui.text_table(pd.DataFrame(stages))
    with st.expander("Decision rule"):
        for rule in pipeline.get("decision_rule", []):
            st.markdown(f"- {rule}")
    for key in sorted((k for k in pipeline if k.startswith("changes_from_v")), key=lambda k: int(k.rsplit("v", 1)[1]), reverse=True):
        with st.expander(f"Changes from pipeline {key.removeprefix('changes_from_')}"):
            for change in pipeline[key]:
                st.markdown(f"- {ui.literal(change)}")
    search = _read_json("configs/attack_example_search_v2.json") or {}
    if search:
        st.markdown("**Search for typed incidents (New Incident page)**")
        st.caption(f"Words and meaning count {1 - search['semantic_weight']:.0%} and {search['semantic_weight']:.0%}; real examples count {search['example_weight']:.0%} and "
                   f"ATT&CK's descriptions {1 - search['example_weight']:.0%}. Examples: ATT&CK's own, Atomic Red Team commands ({search['commands_licence']}) and Sigma "
                   f"rules ({search['rules_licence']}). Chosen on one half of Splunk's detection rules and scored once on the other half (results/example_search_splunk_v1).")

    # ------------------------------------------------------------------ status
    st.subheader("Validation status of the settings")
    if risk:
        st.markdown(f"**Severity:** {risk.get('status', '')}.")
        st.caption(level.get("validation_status", ""))
        st.markdown("**Formula R(x) alone**")
        st.caption(risk.get("formula_validation_status") or risk.get("validation_status", ""))
    if mapping:
        loo = (mapping.get("leave_one_out") or {})
        point = loo.get("operating_point") or {}
        st.markdown(f"**Mapping confidence C(x):** {mapping.get('status', '')}.")
        if loo:
            st.caption(
                f"Leave-one-out ROC-AUC {loo.get('auc', float('nan')):.3f}, Brier {loo.get('brier', float('nan')):.3f}; "
                f"at tau_map it accepts {point.get('accepted', '?')} of {point.get('flows', '?')} flows "
                f"(coverage {point.get('coverage', float('nan')):.2f}) with top-1 precision "
                f"{point.get('accepted_top1_precision', float('nan')):.2f}. More rated flows are needed to make it firm."
            )
    tested = ((_read_json("results/app_classifier_v5/summary.json") or {}).get("models") or {}).get("app")
    if tested:
        st.markdown("**Classifier abstention:** threshold chosen on held-out training flows only.")
        st.caption(f"Official test file: {tested['coverage_at_threshold']:.1%} of flows accepted, {1 - tested['error_at_threshold']:.1%} of those right; the rest go to "
                   "an analyst.")

    # ------------------------------------------------------------------ artifacts
    st.subheader("Models and data in use")
    revision = retrieval.get("embedding_model_revision", "")
    rows = [
        _artifact_row("Calibrated classifier", artifacts.get("calibrated_classifier", ""), classifier.get("artifact_sha256")),
        _artifact_row("Classifier metadata", artifacts.get("classifier_metadata", "")),
        _artifact_row("Severity model", artifacts.get("severity_model", ""), severity.get("artifact_sha256")),
        _artifact_row("Mapping-confidence model", f"{pipeline.get('mapping_confidence_dir', '')}/calibrator.joblib",
                      mapping.get("artifact_sha256")),
        _artifact_row("Check for other networks", network_file, network.get("artifact_sha256")),
        _artifact_row("Severity and R(x) settings", artifacts.get("risk_config", "")),
        _artifact_row("Component normalisation bounds", artifacts.get("component_bounds", "")),
        _artifact_row("Retrieval configuration", artifacts.get("retrieval_config", "")),
        _artifact_row("ATT&CK Enterprise corpus", retrieval.get("corpus_path", ""), retrieval.get("corpus_expected_sha256")),
    ]
    extras = [_artifact_row(label, search.get(f"{key}_file", ""), search.get(f"{key}_sha256"))
              for key, label in (("commands", "Attack commands for typed incidents (optional)"), ("rules", "Detection rules for typed incidents (optional)"))]
    snapshot = EMBEDDING_CACHE / revision
    entailment = pipeline.get("entailment_check") or {}
    if entailment:
        there = (HUB / f"models--{entailment['model'].replace('/', '--')}" / "snapshots" / entailment["revision"]).is_dir()
        extras.append({"artifact": "Entailment model for Gemini's claims (optional)", "path": f"{entailment['model']} @ {entailment['revision'][:12]}",
                       "present": "yes" if there else "no", "size": "", "integrity": "pinned revision"})
    if pipeline.get("all_names"):
        extras.append(_artifact_row("All names that fit an attack (optional)", f"{pipeline['all_names']}/all_names.joblib", (_read_json(f"{pipeline['all_names']}/metadata.json") or {}).get("artifact_sha256")))
    rows.append({"artifact": "Sentence-BERT encoder (local cache)", "path": f"{retrieval.get('embedding_model', '')} @ {revision[:12]}",
                 "present": "yes" if revision and snapshot.is_dir() else "MISSING", "size": "",
                 "integrity": "pinned revision" if revision else ""})
    st.dataframe(pd.DataFrame(rows + extras), hide_index=True, width="stretch", height="content")
    if any(r["present"] == "MISSING" or "DIFFERS" in r["integrity"] for r in rows):
        st.error("A required artifact is missing or differs from its recorded hash. The Network Flow page "
                 "will not match the reported results until it is restored.")

    # ------------------------------------------------------------------ storage
    st.subheader("Local storage")
    st.write("Incident reports from the New Incident page are stored in a local SQLite file. "
             "Network-flow reports are not stored; download them as JSON from the Network Flow page.")
    st.code(str(DEFAULT_DB_PATH), language="text")
    st.caption("The file exists." if DEFAULT_DB_PATH.exists() else "The file is created on the first saved incident.")
    st.write("The text of every saved incident is encrypted (Fernet: AES with an integrity check). The key is kept outside the "
             "project folder, so a copied database file or a zipped project shows no incident. Someone who can use this "
             "computer's account can still read the key. The Gemini key stays in the git-ignored .env file and is never saved "
             "in the database, the audit log or a report.")
    st.code(str(key_file()) if not os.environ.get("TRIAGEMIND_DB_KEY") else "key from TRIAGEMIND_DB_KEY", language="text")

    # ------------------------------------------------------------------ access and audit
    st.subheader("Sign-in, roles and audit log")
    st.write("Sign-in is on by default. The first administrator is created on this computer with scripts/manage_users.py, "
             "never through this page. A viewer may read; an analyst may also triage, approve Gemini runs and save incidents; "
             "an admin may also delete incidents and read this log. Passwords are kept only as salted PBKDF2 hashes. After "
             f"{MAX_FAILURES} wrong passwords a name is locked for {LOCKOUT_MINUTES} minutes, and a session ends after "
             f"{IDLE_MINUTES} minutes without use. Users are local: there is no company directory or single sign-on and no "
             "second factor. Before Gemini AI Analysis, IP, MAC and e-mail addresses and user and host names in the logs are masked.")
    if not sign_in_required():
        st.warning("Sign-in was switched off when the app started (TRIAGEMIND_SIGN_IN=off).")
    if allowed(current_user(), "read_audit_log"):
        rows = DatabaseManager().get_audit_log(200)
        if rows:
            ui.text_table(pd.DataFrame(rows)[["created_at", "username", "role", "action", "target", "detail"]])
        else:
            st.caption("No action has been logged yet.")
    else:
        st.caption("Only an admin can read the audit log.")

    # ------------------------------------------------------------------ stack
    st.subheader("Technology stack (synopsis section 35)")
    stack_rows = []
    for component, technology, distributions in STACK:
        versions = ", ".join(f"{d} {_version(d)}" for d in distributions) if distributions else "built in"
        stack_rows.append({"component": component, "technology": technology, "installed": versions})
    ui.text_table(pd.DataFrame(stack_rows))

    # ------------------------------------------------------------------ pages
    st.subheader("Pages")
    st.markdown(
        "- **Dashboard**: the headline results and the incidents saved on this computer.\n"
        "- **Network Flow Classifier**: the synopsis pipeline above, on flow records in UNSW-NB15 format.\n"
        "- **Research Results**: the evaluation figures and headline numbers, read from the result files.\n"
        "- **Severity Framework**: the model that gives the level, the formula R(x) and the reviewers' rubric.\n"
        "- **New Incident / Incident Analysis / Incident History**: a supplementary free-text log demonstrator "
        "(keyword rules plus a search over ATT&CK and real attack examples, or Gemini with the same search). Its risk inputs are keyword proxies and "
        "its 0.70 mapping threshold is not validated; it is not part of the evaluated flow pipeline."
    )
    st.warning("TriageMind supports an analyst; it does not replace one. Every recommendation needs human review "
               "before action, and no action is executed by the application.")
    ui.footer()
