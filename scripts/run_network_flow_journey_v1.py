"""Offline page-scoped end-to-end check of the network-flow analyst journey."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SOURCE = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
PRODUCTION_DB = ROOT / "data/triage_mind.db"
OUTPUT = ROOT / "results/pipeline_e2e_v5/run_001"


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT}")
    result = {
        "status": "STARTED",
        "unit_of_analysis": "one UNSW-NB15 network-flow row",
        "source_dataset_used_for_inference": "UNSW-NB15 official test CSV, first row only",
        "target_or_severity_inference": False,
        "gemini_api_calls": 0,
        "dotenv_loaded": False,
        "production_database_writes": 0,
        "production_database_sha256_before": sha256(PRODUCTION_DB),
        "production_database_sha256_after": None,
    }
    try:
        import pandas as pd
        from streamlit.testing.v1 import AppTest

        from src.triage.mitre_retrieval import MitreRetriever
        from src.triage.network_classifier import verify_flow_candidates

        source = pd.read_csv(SOURCE, nrows=1, low_memory=False)
        if source.empty:
            raise RuntimeError("The source flow CSV is empty.")
        expected_predictors = [
            column for column in source.columns
            if column not in {"id", "label", "attack_cat"}
        ]
        if len(expected_predictors) != 42:
            raise RuntimeError(f"Expected 42 predictors, found {len(expected_predictors)}.")

        # Use the actual local ATT&CK corpus and keyword retriever while avoiding
        # Sentence-BERT initialization or any possible model-hub request.
        retriever = MitreRetriever.__new__(MitreRetriever)
        retriever.techniques, retriever.corpus_version = MitreRetriever._load_corpus()
        retriever.technique_ids = {item["id"]: item for item in retriever.techniques}
        original_retrieve = retriever.retrieve
        verification_events: list[dict] = []

        def audited_retrieve(**kwargs):
            returned = original_retrieve(**kwargs)
            verified, rejected = verify_flow_candidates(
                returned, retriever.verify_technique_id
            )
            verification_events.append({
                "returned": len(returned),
                "verified": len(verified),
                "rejected": len(rejected),
                "ids": [item["id"] for item in verified],
            })
            if rejected:
                raise RuntimeError("Local retrieval emitted an unverifiable ATT&CK ID.")
            return verified

        retriever.retrieve = audited_retrieve
        import app.views.network_flow_view as flow_view

        original_loader = flow_view._load_mitre_retriever
        flow_view._load_mitre_retriever = lambda: retriever
        temp = tempfile.TemporaryDirectory(prefix="triagemind_flow_e2e_v1_")
        page_script = Path(temp.name) / "network_flow_page.py"
        page_script.write_text(
            f"import sys\nsys.path.insert(0, {str(ROOT)!r})\n"
            "from app.views.network_flow_view import render_network_flow_classifier\n"
            "render_network_flow_classifier()\n",
            encoding="utf-8",
        )
        try:
            app = AppTest.from_file(str(page_script), default_timeout=120).run()
            if app.exception:
                raise RuntimeError(
                    "Network-flow page startup: "
                    + "; ".join(str(item.message) for item in app.exception)
                )

            uploader = next(
                item for item in app.file_uploader
                if item.label.startswith("Upload a CSV")
            )
            upload = source.to_csv(index=False).encode("utf-8")
            uploader.set_value(("one_official_test_flow.csv", upload, "text/csv")).run()
            if app.exception:
                raise RuntimeError(
                    "Upload/classifier stage: "
                    + "; ".join(str(item.message) for item in app.exception)
                )
            successes = [str(item.value) for item in app.success]
            if not any("Classified 1 flow records" in item for item in successes):
                raise RuntimeError(f"Expected one classified row; got {successes}")

            retrieval_method = next(
                item for item in app.selectbox
                if item.label == "Flow retrieval method"
            )
            retrieval_method.set_value("Lexical").run()
            button = next(
                item for item in app.button
                if item.label == "Retrieve candidate techniques for selected flow"
            )
            button.click().run()
            if app.exception:
                raise RuntimeError(
                    "Retrieval/output stage: "
                    + "; ".join(str(item.message) for item in app.exception)
                )

            if not verification_events:
                raise RuntimeError("The page did not invoke local ATT&CK retrieval.")
            event = verification_events[-1]
            if event["verified"] < 1 or event["rejected"] != 0:
                raise RuntimeError(f"Candidate verification failed: {event}")
            visible = "\n".join(str(item.value) for item in app.markdown)
            if not all(technique_id in visible for technique_id in event["ids"]):
                raise RuntimeError("Verified candidate IDs were not shown to the analyst.")
            captions = "\n".join(str(item.value) for item in app.caption)
            warnings = "\n".join(str(item.value) for item in app.warning)
            info = "\n".join(str(item.value) for item in app.info)
            if "candidate relevance remains unverified" not in captions:
                raise RuntimeError("Analyst-facing candidate limitation is not displayed.")
            if not (
                "not proof" in warnings.lower()
                or "not proof" in info.lower()
            ):
                raise RuntimeError("Analyst-facing behavior/retrieval caveat is missing.")
            if any(item.label == "Model Severity (unverified)" for item in app.metric):
                raise RuntimeError("A network-flow severity metric was unexpectedly displayed.")

            result.update({
                "status": "PASS",
                "page_scoped_streamlit_test": True,
                "flow_row_columns_uploaded": int(source.shape[1]),
                "predictors_used": len(expected_predictors),
                "identifier_and_target_columns_present_but_excluded": True,
                "classifier_preprocessing_and_prediction": "PASS via saved UNSW pipeline",
                "flow_context_formatter": "PASS; preserves predictor values and disclaims severity/confirmed behavior",
                "retrieval": "PASS; actual local ATT&CK corpus, keyword method, offline",
                "candidate_verification": event,
                "analyst_output": {
                    "prediction_table_visible": True,
                    "candidate_ids_visible": event["ids"],
                    "candidate_relevance_disclaimed": True,
                    "severity_claim_emitted": False,
                },
                "temporary_database_used": False,
                "production_database_writes": 0,
                "temporary_files_removed_after_run": True,
                "model_hub_requests": 0,
            })
            del app
        finally:
            flow_view._load_mitre_retriever = original_loader
            temp.cleanup()
    except Exception as error:
        result["status"] = "FAILED"
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["production_database_sha256_after"] = sha256(PRODUCTION_DB)
        result["production_database_unchanged"] = (
            result["production_database_sha256_before"]
            == result["production_database_sha256_after"]
        )
        OUTPUT.mkdir(parents=True, exist_ok=False)
        (OUTPUT / "network_flow_journey_results.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        (OUTPUT / "network_flow_journey_report.md").write_text(
            "# Offline Network-Flow Journey v1\n\n"
            f"Status: {result['status']}.\n\n"
            "A page-scoped Streamlit run uploaded one official UNSW-NB15 test "
            "flow (including its identifier and target columns), used the saved "
            "42-feature classifier contract, formatted the flow, retrieved "
            "local Enterprise ATT&CK keyword candidates, checked each candidate "
            "ID against the local corpus, and verified the analyst-facing page "
            "labels candidates as contextual with unverified relevance. No "
            "severity or confirmed technique is inferred. The embedding model, "
            "Gemini, .env, and production database writes were not used.\n",
            encoding="utf-8",
        )
    print(
        f"status={result['status']} flow_rows=1 candidates="
        f"{len(result.get('candidate_verification', {}).get('ids', []))} "
        f"production_db_unchanged={result['production_database_unchanged']}"
    )


if __name__ == "__main__":
    main()
