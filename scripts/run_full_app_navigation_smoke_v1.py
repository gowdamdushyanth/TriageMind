"""Smoke-test Streamlit startup and navigation with a temporary database."""

from __future__ import annotations

import os
import gc
import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# These checks test the pages, not the sign-in (tests/test_sign_in.py does that), and never use the real encryption key.
os.environ["TRIAGEMIND_SIGN_IN"] = "off"
os.environ.setdefault("TRIAGEMIND_DB_KEY_FILE", str(Path(tempfile.gettempdir()) / "triagemind_check_db.key"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT = ROOT / "results/ui_checks/navigation"
PAGES = [
    "Dashboard",
    "Network Flow Classifier",
    "Research Results",
    "Severity Framework",
    "New Incident",
    "Incident Analysis",
    "Incident History",
    "Settings & Capabilities",
]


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
        raise FileExistsError(f"Refusing to overwrite app smoke output: {output_dir}")

    import src.database.db_manager as dbm
    import src.ai.gemini_client as gemini_module
    from streamlit.testing.v1 import AppTest

    temporary = tempfile.TemporaryDirectory(prefix="triagemind_full_app_smoke_")
    temp_db = Path(temporary.name) / "temporary.sqlite3"
    original_db_init = dbm.DatabaseManager.__init__
    original_gemini_init = gemini_module.GeminiTriageClient.__init__

    def temporary_database_init(self, db_path=None):
        original_db_init(self, db_path or temp_db)

    def fail_if_gemini_constructed(self, *args, **kwargs):
        raise AssertionError("The app smoke test attempted to initialize Gemini.")

    dbm.DatabaseManager.__init__ = temporary_database_init
    gemini_module.GeminiTriageClient.__init__ = fail_if_gemini_constructed
    try:
        app = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=120).run()
        if app.exception:
            raise RuntimeError("Application startup failed: " + "; ".join(
                str(item.message) for item in app.exception
            ))

        navigation = next(item for item in app.radio if item.label == "NAVIGATION")
        if [option.split(": ", 1)[-1] for option in navigation.options] != PAGES:  # options start with an icon
            raise RuntimeError(f"Unexpected navigation items: {navigation.options}")
        visited = []
        for page in PAGES:
            # Look the menu up again: the previous page's widgets no longer exist.
            next(item for item in app.radio if item.label == "NAVIGATION").set_value(page).run()
            if app.exception:
                raise RuntimeError(
                    f"Page {page!r} failed: "
                    + "; ".join(str(item.message) for item in app.exception)
                )
            visited.append(page)
            if page == "New Incident":
                mode = next(item for item in app.radio if item.label == "Analysis Method")
                if mode.value != "Offline Analysis":
                    raise RuntimeError("Offline analysis is not the default on the New Incident page.")
                gemini_offered = mode.options != ["Offline Analysis"]  # offered once a key is set; never used here

        result = {
            "status": "PASS",
            "streamlit_application_startup": "PASS",
            "navigation_pages_visited": visited,
            "default_analysis_method": "Offline Analysis",
            "live_gemini_option_offered": gemini_offered,
            "gemini_client_initializations": 0,
            "production_database_written": False,
            "database_used_for_dashboard_and_history": "temporary SQLite",
            "page_scope": "all navigation pages rendered without submission or upload",
        }
        del app
    finally:
        dbm.DatabaseManager.__init__ = original_db_init
        gemini_module.GeminiTriageClient.__init__ = original_gemini_init
        gc.collect()
        temporary.cleanup()

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "full_app_navigation_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (output_dir / "full_app_navigation_report.md").write_text(
        "# Full Application Navigation Smoke Test V1\n\n"
        "The complete Streamlit entry point started and all navigation "
        "pages rendered. Database access was redirected to a temporary SQLite "
        "file, and Gemini construction was patched to fail if invoked. The "
        "New Incident page defaulted to offline analysis. This test did not "
        "submit incident data, upload network flows, or validate research "
        "quality. It did not inspect or modify the production database.\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
