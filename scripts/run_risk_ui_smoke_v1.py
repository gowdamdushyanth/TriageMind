"""Exercise missing and supplied category criticality in the offline incident UI."""

from __future__ import annotations

import os
import argparse
import json
import sqlite3
import sys
import tempfile
import gc
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
# These checks test the pages, not the sign-in (tests/test_sign_in.py does that), and never use the real encryption key.
os.environ["TRIAGEMIND_SIGN_IN"] = "off"
os.environ.setdefault("TRIAGEMIND_DB_KEY_FILE", str(Path(tempfile.gettempdir()) / "triagemind_check_db.key"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT = ROOT / "results/ui_checks/risk_inputs"
SYNTHETIC_LOG = (
    "2026-01-02T12:00:00Z host=ws-demo user=test "
    "Failed password for root from 203.0.113.25"
)


def run_case(app_test, page_path: Path, criticality: str | None) -> dict:
    app = app_test.from_file(str(page_path), default_timeout=300).run()
    if app.exception:
        raise RuntimeError("Offline page startup failed: " + "; ".join(
            str(item.message) for item in app.exception
        ))

    analysis_mode = next(item for item in app.radio if item.label == "Analysis Method")
    if analysis_mode.options != ["Offline Analysis"]:
        raise RuntimeError("Offline-forced page exposed the Gemini option.")

    next(item for item in app.text_input if item.label == "Incident Title").set_value(
        "Synthetic offline risk input"
    )
    next(item for item in app.text_area if item.label == "Paste your security logs here").set_value(
        SYNTHETIC_LOG
    )
    selector = next(
        item for item in app.selectbox
        if item.label == "Attack-category criticality (C_A), if known"
    )
    if selector.value != "Not specified":
        raise RuntimeError("Criticality must default to unspecified.")
    if criticality is not None:
        selector.set_value(criticality)
    submit = next(item for item in app.button if item.label == "Analyze Incident")
    submit.click().run()
    if app.exception:
        raise RuntimeError("Offline submission failed: " + "; ".join(
            str(item.message) for item in app.exception
        ))

    warnings = [str(item.value) for item in app.warning]
    metrics = {item.label: str(item.value) for item in app.metric}
    if criticality is None:
        if not any("No risk score was calculated" in value for value in warnings):
            raise RuntimeError("Missing C_A did not suppress scoring with an explanation.")
        if "Calculated Risk Score" in metrics or "Calculated Risk Band" in metrics:
            raise RuntimeError("A risk score appeared while C_A was unspecified.")
        status = "PASS_NO_SCORE_FOR_UNKNOWN_CRITICALITY"
    else:
        if "Calculated Risk Score" not in metrics or "Calculated Risk Band" not in metrics:
            raise RuntimeError("Explicit C_A did not produce a provisional score.")
        status = "PASS_EXPLICIT_CRITICALITY_SCORE"

    result = {
        "status": status,
        "analysis_method": "Offline Analysis",
        "live_gemini_option_available": False,
        "category_criticality_selection": criticality or "Not specified",
        "risk_score_displayed": "Calculated Risk Score" in metrics,
        "risk_band_displayed": "Calculated Risk Band" in metrics,
        "gemini_client_requested": False,
        "synthetic_input_only": True,
    }
    del app
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-directory",
        default=str(OUTPUT.relative_to(ROOT)),
        help="New versioned output directory; existing directories are never overwritten.",
    )
    args = parser.parse_args()
    output_dir = Path(args.output_directory)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite smoke output: {output_dir}")

    import src.database.db_manager as dbm
    import src.ai.gemini_client as gemini_module
    from streamlit.testing.v1 import AppTest

    temp = tempfile.TemporaryDirectory(prefix="triagemind_risk_ui_smoke_")
    temp_path = Path(temp.name)
    temp_db = temp_path / "temporary.sqlite3"
    original_init = dbm.DatabaseManager.__init__
    original_load = gemini_module.GeminiTriageClient.__init__

    def temporary_database_init(self, db_path=None):
        original_init(self, db_path or temp_db)

    def fail_if_gemini_constructed(self, *args, **kwargs):
        raise AssertionError("Offline workflow attempted to initialize Gemini.")

    dbm.DatabaseManager.__init__ = temporary_database_init
    gemini_module.GeminiTriageClient.__init__ = fail_if_gemini_constructed
    try:
        page_path = temp_path / "incident_page.py"
        page_path.write_text(
            f"import sys\nsys.path.insert(0, {str(ROOT)!r})\n"
            "from app.views import new_incident_view\n"
            "new_incident_view.LIVE_GEMINI_ENABLED = False  # offline-path smoke test\n"
            "new_incident_view.render_new_incident()\n",
            encoding="utf-8",
        )
        cases = [
            run_case(AppTest, page_path, None),
            run_case(AppTest, page_path, "0.8"),
        ]
        connection = sqlite3.connect(temp_db)
        try:
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            saved_rows = connection.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
        finally:
            connection.close()
        if integrity != "ok" or saved_rows != 2:
            raise RuntimeError(
                f"Temporary DB check failed: {integrity=} {saved_rows=}"
            )
        result = {
            "status": "PASS",
            "cases": cases,
            "gemini_api_calls": 0,
            "gemini_client_initializations": 0,
            "database": "temporary SQLite only",
            "temporary_database_integrity": integrity,
            "temporary_database_rows": saved_rows,
            "production_database_accessed": False,
            "severity_labels_created": False,
        }
    finally:
        dbm.DatabaseManager.__init__ = original_init
        gemini_module.GeminiTriageClient.__init__ = original_load
        gc.collect()
        temp.cleanup()

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "risk_ui_smoke_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (output_dir / "risk_ui_smoke_report.md").write_text(
        "# Offline Risk UI Smoke Test V1\n\n"
        "Two synthetic submissions exercised the incident page: one with "
        "category criticality unspecified and one with an explicit 0.8 input. "
        "Unknown criticality withheld the score; explicit input displayed a "
        "provisional score. The offline path did not construct the Gemini client "
        "or access the production database. Both records were stored in a "
        "temporary SQLite database, which passed its integrity check and was "
        "removed after the run. This verifies interface behavior only; it does "
        "not validate the risk weights or severity labels.\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
