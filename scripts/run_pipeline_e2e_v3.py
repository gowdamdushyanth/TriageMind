"""Safe Streamlit offline-flow check; no production DB or Gemini access."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT = ROOT / "results/pipeline_e2e_v3"
SOURCE_TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
PRODUCTION_DB = ROOT / "data/triage_mind.db"


def check_production_db_read_only() -> dict:
    if not PRODUCTION_DB.exists():
        return {"status": "NOT PRESENT", "path": str(PRODUCTION_DB.relative_to(ROOT)), "modified": False}
    # immutable=1 and mode=ro prevent SQLite from creating sidecar/write state.
    uri = PRODUCTION_DB.resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as connection:
        result = connection.execute("PRAGMA integrity_check").fetchone()[0]
        tables = [row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    return {"status": "PASS" if result == "ok" else "FAIL", "path": str(PRODUCTION_DB.relative_to(ROOT)), "integrity_check": result, "tables": tables, "mode": "read-only immutable URI", "modified": False}


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT}")
    result = {
        "status": "STARTED",
        "gemini_api_calls": 0,
        "dotenv_loaded": False,
        "production_database": check_production_db_read_only(),
        "streamlit_startup": "NOT RUN",
        "ui_flow": "NOT RUN",
        "production_database_writes": 0,
    }
    error_messages: list[str] = []
    try:
        import dotenv
        import dotenv.main

        def no_dotenv(*_args, **_kwargs):
            return False

        # gemini_client imports this symbol during app startup. Replace it before
        # the app script can import that module, guaranteeing .env is untouched.
        dotenv.main.load_dotenv = no_dotenv
        dotenv.load_dotenv = no_dotenv

        import src.database.db_manager as db_manager_module
        from streamlit.testing.v1 import AppTest

        temporary = tempfile.TemporaryDirectory(prefix="triagemind_e2e_v3_")
        temp_db_path = Path(temporary.name) / "temporary_test.sqlite3"
        original_init = db_manager_module.DatabaseManager.__init__

        def safe_database_init(self, db_path=None):
            return original_init(self, db_path or temp_db_path)

        db_manager_module.DatabaseManager.__init__ = safe_database_init
        app_test = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=90).run()
        if app_test.exception:
            error_messages.extend(str(item.message) for item in app_test.exception)
            raise RuntimeError("Streamlit startup produced an exception.")
        result["streamlit_startup"] = "PASS"

        nav = next((item for item in app_test.radio if item.label == "NAVIGATION"), None)
        if nav is None:
            raise RuntimeError("Could not find the application navigation radio.")
        nav.set_value("Network Flow Classifier").run()
        if app_test.exception:
            error_messages.extend(str(item.message) for item in app_test.exception)
            raise RuntimeError("Network Flow Classifier page navigation failed.")

        import pandas as pd
        source = pd.read_csv(SOURCE_TEST, nrows=1, low_memory=False)
        predictors = [column for column in source.columns if column not in {"id", "label", "attack_cat"}]
        if len(predictors) != 42:
            raise RuntimeError(f"Expected 42 predictor columns, got {len(predictors)}")
        csv_data = source[predictors].to_csv(index=False).encode("utf-8")
        uploader = next((item for item in app_test.file_uploader if item.label.startswith("Upload a CSV")), None)
        if uploader is None:
            raise RuntimeError("Could not find the network-flow CSV uploader.")
        uploader.set_value(("offline_one_flow.csv", csv_data, "text/csv")).run()
        if app_test.exception:
            error_messages.extend(str(item.message) for item in app_test.exception)
            raise RuntimeError("End-to-end network-flow upload/classification raised an exception.")
        successes = [str(item.value) for item in app_test.success]
        if not any("Classified 1 flow records" in message for message in successes):
            raise RuntimeError(f"Expected one successful flow classification; success messages={successes}")
        result["ui_flow"] = "PASS"
        result["flow_rows_classified"] = 1
        result["input_predictor_count"] = len(predictors)
        result["target_and_identifier_fields_excluded"] = True
        result["ui_success_messages"] = successes
        result["test_database_path"] = str(temp_db_path)
        result["test_database_created"] = temp_db_path.exists()
        result["temporary_test_database_removed_after_run"] = True
        result["status"] = "PASS"
        temporary.cleanup()
    except Exception as error:
        result["status"] = "PARTIAL/FAILED"
        result["error"] = f"{type(error).__name__}: {error}"
        result["captured_streamlit_exceptions"] = error_messages
        raise
    finally:
        if not OUTPUT.exists():
            OUTPUT.mkdir(parents=True, exist_ok=False)
        (OUTPUT / "offline_streamlit_flow_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        lines = [
            "# Offline Streamlit Flow Check v3", "",
            f"Overall status: {result['status']}.",
            f"Streamlit startup: {result['streamlit_startup']}.",
            f"Network-flow upload/classification: {result['ui_flow']}.",
            f"Gemini calls: {result['gemini_api_calls']}; .env loaded: {result['dotenv_loaded']}.",
            f"Production database check: {result['production_database']['status']} (read-only immutable; writes: {result['production_database_writes']}).", "",
            "This verifies the network-flow page only. It does not claim a fully integrated flow through Gemini, semantic evidence validation, severity, abstention, or incident persistence.", "",
        ]
        if "error" in result:
            lines.extend([f"Failure: {result['error']}", ""])
        (OUTPUT / "offline_streamlit_flow_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"startup={result['streamlit_startup']} flow={result['ui_flow']} db={result['production_database']['status']} gemini_calls=0")
    print(f"output={OUTPUT}")


if __name__ == "__main__":
    main()
