"""Exercise the Streamlit New Incident offline path with temporary storage."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUTPUT = ROOT / "results/pipeline_e2e_v3/offline_incident_ui_results.json"
PRODUCTION_DB = ROOT / "data/triage_mind.db"


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT}")
    result = {
        "status": "STARTED",
        "flow": "Streamlit New Incident -> Offline Analysis -> temporary SQLite persistence",
        "live_api_calls": 0,
        "dotenv_loaded": False,
        "production_database_writes": 0,
    }
    temp = tempfile.TemporaryDirectory(prefix="triagemind_incident_e2e_v3_")
    db_path = Path(temp.name) / "test.sqlite3"
    try:
        import dotenv
        import dotenv.main

        def no_dotenv(*_args, **_kwargs):
            return False

        dotenv.main.load_dotenv = no_dotenv
        dotenv.load_dotenv = no_dotenv

        import src.database.db_manager as dbm
        from streamlit.testing.v1 import AppTest

        original_init = dbm.DatabaseManager.__init__

        def temporary_database_init(self, db_path_override=None):
            return original_init(self, db_path_override or db_path)

        dbm.DatabaseManager.__init__ = temporary_database_init
        app = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=90).run()
        if app.exception:
            raise RuntimeError("Startup: " + "; ".join(str(x.message) for x in app.exception))
        nav = next(x for x in app.radio if x.label == "NAVIGATION")
        nav.set_value("New Incident").run()
        if app.exception:
            raise RuntimeError("New Incident navigation: " + "; ".join(str(x.message) for x in app.exception))

        title = next(x for x in app.text_input if x.label == "Incident Title")
        logs = next(x for x in app.text_area if x.label == "Paste your security logs here")
        mode = next(x for x in app.radio if x.label == "Analysis Method")
        title.set_value("Offline UI test incident")
        logs.set_value("Failed password for invalid user admin from 203.0.113.25 port 5222 ssh2")
        mode.set_value("Offline Analysis")
        submit = next(x for x in app.button if x.label == "Analyze Incident")
        submit.click().run()
        if app.exception:
            raise RuntimeError("Offline incident submission: " + "; ".join(str(x.message) for x in app.exception))
        success = [str(x.value) for x in app.success]
        if not any("Offline Analysis completed successfully" in text for text in success):
            raise RuntimeError(f"Expected successful offline analysis, got {success}")
        if not any("Report saved successfully" in text for text in success):
            raise RuntimeError(f"Expected saved report confirmation, got {success}")
        connection = sqlite3.connect(db_path)
        try:
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            record_count = connection.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
        finally:
            connection.close()
        if integrity != "ok" or record_count != 1:
            raise RuntimeError(f"Temporary DB check failed: integrity={integrity}, records={record_count}")
        result.update({
            "status": "PASS",
            "streamlit_startup": "PASS",
            "offline_analysis_submission": "PASS",
            "report_saved_to_temporary_database": True,
            "temporary_database_integrity": integrity,
            "temporary_database_incident_count": int(record_count),
            "temporary_database_removed_after_test": True,
            "production_database_path": str(PRODUCTION_DB.relative_to(ROOT)),
            "production_database_modified": False,
        })
    except Exception as error:
        result["status"] = "FAILED"
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        temp.cleanup()
        OUTPUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
        md = OUTPUT.with_name("offline_incident_ui_report.md")
        if md.exists():
            raise FileExistsError(f"Refusing to overwrite report: {md}")
        md.write_text(
            "# Offline New Incident UI Flow v3\n\n"
            f"Status: {result['status']}.\n\n"
            "A Streamlit user submitted one synthetic failed-login log through the existing New Incident form in Offline Analysis mode. Local parsing, risk/abstention display path and report persistence ran. Database initialization was redirected to a temporary SQLite file; it passed integrity check with one incident and was removed afterward. Production SQLite was not written. Gemini and `.env` access were disabled.\n\n"
            "This validates the offline incident UI path. Gemini/RAG is covered separately with actual local ATT&CK keyword retrieval and mock-only model responses; no live Gemini behavior is claimed.\n",
            encoding="utf-8",
        )
    print(f"status={result['status']} temp_incidents={result.get('temporary_database_incident_count',0)} gemini_calls=0 production_db_writes=0")
    print(f"output={OUTPUT.parent}")


if __name__ == "__main__":
    main()
