"""Full mocked Gemini/RAG/verification/UI incident journey with temporary SQLite."""

from __future__ import annotations

import os
import argparse
import json
import sqlite3
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
# These checks test the pages, not the sign-in (tests/test_sign_in.py does that), and never use the real encryption key.
os.environ["TRIAGEMIND_SIGN_IN"] = "off"
os.environ.setdefault("TRIAGEMIND_DB_KEY_FILE", str(Path(tempfile.gettempdir()) / "triagemind_check_db.key"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUTPUT = ROOT / "results/ui_checks/incident_page"
PRODUCTION_DB = ROOT / "data/triage_mind.db"
SYNTHETIC_LOGS = "2026-01-02T12:00:00Z host=ws-01 process=powershell.exe user=alice"


def production_db_readonly_check() -> dict:
    if not PRODUCTION_DB.exists():
        return {"status": "NOT PRESENT", "modified": False}
    uri = PRODUCTION_DB.resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as connection:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
    return {
        "status": "PASS" if integrity == "ok" else "FAIL",
        "integrity_check": integrity,
        "read_only_immutable": True,
        "modified": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-directory",
        default=str(OUTPUT),
        help="New versioned output directory; existing directories are never overwritten.",
    )
    args = parser.parse_args()
    output_dir = Path(args.output_directory)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")
    result = {
        "status": "STARTED",
        "scenario_data": "synthetic",
        "gemini_calls": 0,
        "dotenv_loaded": False,
        "production_database_writes": 0,
        "production_database_check": production_db_readonly_check(),
        "temporary_database": False,
    }
    temp = tempfile.TemporaryDirectory(prefix="triagemind_incident_e2e_v4_")
    temp_db = Path(temp.name) / "temporary.sqlite3"
    try:
        import src.database.db_manager as dbm
        import src.ai.gemini_client as gemini_module
        from src.ai.gemini_client import GeminiTriageClient
        from src.triage.mitre_retrieval import MitreRetriever
        from streamlit.testing.v1 import AppTest

        # Construct local keyword retrieval without Sentence-BERT.
        retriever = MitreRetriever.__new__(MitreRetriever)
        retriever.techniques, retriever.corpus_version = MitreRetriever._load_corpus()
        retriever.technique_ids = {item["id"]: item for item in retriever.techniques}

        client = GeminiTriageClient.__new__(GeminiTriageClient)
        client.client = SimpleNamespace(models=object())
        client.model = "synthetic-mock-only"
        client.mitre_retriever = retriever

        def mocked_generation(_models_api, *, model, contents, max_attempts=2):
            if model != "synthetic-mock-only" or max_attempts != 2:
                raise AssertionError("Unexpected generation configuration in offline UI test")
            payload_text = contents.split("UNTRUSTED_INPUT_JSON_BEGIN", 1)[1].rsplit("UNTRUSTED_INPUT_JSON_END", 1)[0].strip()
            payload = json.loads(payload_text)
            log_refs = [item["ref"] for item in payload["source_log_evidence"]]
            first_ref = log_refs[0]
            mappings = []
            if payload["retrieved_attack_candidates"]:
                candidate = payload["retrieved_attack_candidates"][0]
                mappings.append({
                    "candidate_ref": candidate["ref"],
                    "technique_id": candidate["technique_id"],
                    "technique_name": candidate["name"],
                    "evidence_refs": [first_ref],
                    "confidence": 0.61,
                })
            output = {
                "severity": "High",
                "confidence_score": 0.72,
                "summary_claims": [{
                    "text": "The submitted log contains a PowerShell process field.",
                    "evidence_refs": [first_ref],
                }],
                "observed_facts": [{
                    "text": "process=powershell.exe",
                    "evidence_refs": [first_ref],
                }],
                "hypotheses": [{
                    "text": "The process may warrant further investigation.",
                    "uncertainty": "A single log line does not establish intent or impact.",
                    "evidence_refs": [first_ref],
                }],
                "mitre_mappings": mappings,
                "recommended_actions": [{
                    "text": "Review the process tree and surrounding endpoint events.",
                    "evidence_refs": [first_ref],
                }],
                "limitations": ["Mocked synthetic output; no semantic validation performed."],
            }
            return SimpleNamespace(text=json.dumps(output))

        gemini_module.generate_with_bounded_retry = mocked_generation
        original_db_init = dbm.DatabaseManager.__init__

        def temporary_database_init(self, db_path=None):
            original_db_init(self, db_path or temp_db)

        dbm.DatabaseManager.__init__ = temporary_database_init

        # Replace the client factory before Streamlit imports the page. This
        # avoids online-client construction and credential loading.
        from app.views import new_incident_view
        # This test-only switch exposes the Gemini UI option solely because
        # its client and generator are replaced by deterministic mocks above.
        # The application enables it only when a key is configured; here the
        # client is a mock, so no API call is possible.
        new_incident_view.LIVE_GEMINI_ENABLED = True
        new_incident_view.get_gemini_client = lambda: client

        # Test only the relevant page functions. Loading the full application
        # also initializes the unrelated network-classifier page and can cause
        # model-hub access; this incident-flow test must remain offline.
        incident_page_script = Path(temp.name) / "incident_page.py"
        incident_page_script.write_text(
            f"import sys\nsys.path.insert(0, {str(ROOT)!r})\n"
            "from app.views.new_incident_view import render_new_incident\n"
            "render_new_incident()\n",
            encoding="utf-8",
        )
        app = AppTest.from_file(str(incident_page_script), default_timeout=90).run()
        if app.exception:
            raise RuntimeError("Startup: " + "; ".join(str(item.message) for item in app.exception))

        title = next(item for item in app.text_input if item.label == "Incident Title")
        logs = next(item for item in app.text_area if item.label == "Paste your security logs here")
        mode = next(item for item in app.radio if item.label == "Analysis Method")
        title.set_value("Synthetic mocked incident")
        logs.set_value(SYNTHETIC_LOGS)
        mode.set_value("Gemini AI Analysis")
        retrieval = next(item for item in app.selectbox if item.label == "MITRE ATT&CK retrieval method")
        retrieval.set_value("Lexical (keyword overlap)")
        consent = next(item for item in app.checkbox if item.label.startswith("I approve sending these logs"))
        consent.check()
        submit = next(item for item in app.button if item.label == "Analyze Incident")
        submit.click().run()
        if app.exception:
            raise RuntimeError("Mocked Gemini UI submission: " + "; ".join(str(item.message) for item in app.exception))

        errors = [str(item.value) for item in app.error]
        success = [str(item.value) for item in app.success]
        warnings = [str(item.value) for item in app.warning]
        if not any("No risk score was calculated" in message for message in warnings):
            raise RuntimeError("Unknown C_A did not suppress the provisional risk score")
        if not any("REVIEW REQUIRED" in message for message in errors):
            raise RuntimeError(f"Expected visible review gate; errors={errors}")
        if not any("Human review is required" in message for message in warnings):
            raise RuntimeError(f"Expected review-required completion warning; warnings={warnings}")
        if not any("Report saved successfully" in message for message in success):
            raise RuntimeError(f"Expected temporary report persistence; success={success}")

        connection = sqlite3.connect(temp_db)
        try:
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            row = connection.execute("SELECT COUNT(*), summary, limitations FROM incidents").fetchone()
        finally:
            connection.close()
        if integrity != "ok" or row[0] != 1:
            raise RuntimeError(f"Temporary database check failed: integrity={integrity}, rows={row[0]}")
        from src.security.storage_crypto import decrypt, is_encrypted
        if not (is_encrypted(row[1]) and is_encrypted(row[2])):
            raise RuntimeError("The saved report is not encrypted at rest")
        if "LOG-L000001" not in decrypt(row[1]) or "REVIEW REQUIRED" not in decrypt(row[2]):
            raise RuntimeError("Persisted report lost references or review status")
        result.update({
            "status": "PASS",
            "streamlit_startup": "PASS",
            "incident_ui_path": [
                "synthetic log input", "local parser/IOC extraction", "local keyword ATT&CK retrieval",
                "mocked generation", "v2 provenance verifier", "review warning", "temporary SQLite persistence",
            ],
            "review_warning_visible": True,
            "unverified_severity_label_visible": any(
                item.label == "Model Severity (unverified)" for item in app.metric
            ),
            "risk_score_withheld_without_category_criticality": True,
            "temporary_database_integrity": integrity,
            "temporary_database_rows": row[0],
            "source_reference_persisted": True,
            "review_status_persisted": True,
            "temporary_database_removed_after_run": True,
        })
        analysis_page_script = Path(temp.name) / "analysis_page.py"
        analysis_page_script.write_text(
            f"import sys\nsys.path.insert(0, {str(ROOT)!r})\n"
            "from app.views.analysis_view import render_analysis\n"
            "render_analysis()\n",
            encoding="utf-8",
        )
        saved_view = AppTest.from_file(str(analysis_page_script), default_timeout=90).run()
        if saved_view.exception:
            raise RuntimeError("Saved incident display: " + "; ".join(str(item.message) for item in saved_view.exception))
        saved_view_errors = [str(item.value) for item in saved_view.error]
        if not any("REVIEW REQUIRED" in message for message in saved_view_errors):
            raise RuntimeError("Saved AI report view did not retain its review warning")
        result["saved_incident_display"] = "PASS"
        del app, saved_view
    except Exception as error:
        result["status"] = "FAILED"
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        temp.cleanup()
        output_dir.mkdir(parents=True, exist_ok=False)
        (output_dir / "incident_mocked_ui_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (output_dir / "incident_mocked_ui_report.md").write_text(
            "# Mocked Gemini Incident UI Journey v4\n\n"
            f"Status: {result['status']}.\n\n"
            "The Streamlit incident workflow used synthetic logs, actual local keyword retrieval over the frozen ATT&CK corpus, a deterministic mocked generation, the v2 provenance verifier, a visible mandatory review warning, and temporary SQLite persistence/display. Gemini, `.env`, and production database writes were not used. The production database was checked only through a read-only immutable connection.\n",
            encoding="utf-8",
        )
    print(f"status={result['status']} api_calls=0 temp_db_rows={result.get('temporary_database_rows',0)} production_writes=0")
    print(f"output={output_dir}")


if __name__ == "__main__":
    main()
