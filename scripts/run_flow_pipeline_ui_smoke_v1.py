"""Headless Streamlit smoke test of the integrated network-flow triage page (no network, no API).

Renders both tabs on the first 30 official UNSW-NB15 test rows, runs single-flow
triage and a 10-row batch offline, then exercises the Gemini analysis mode with
the SYNTHETIC mock generator substituted for the live client (consent gate,
verifier banner, narrative rendering). Writes
results/ui_checks/flow_page/apptest_summary_v2_offline_and_gemini_mode.json
(the v1 summary from the offline-only page is preserved).
The page writes audit rows; they go to a temporary database, never to data/triage_mind.db.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# These checks test the pages, not the sign-in (tests/test_sign_in.py does that), and never use the real encryption key.
os.environ["TRIAGEMIND_SIGN_IN"] = "off"
os.environ.setdefault("TRIAGEMIND_DB_KEY_FILE", str(Path(tempfile.gettempdir()) / "triagemind_check_db.key"))
OUTPUT = ROOT / "results/ui_checks/flow_page"


def page() -> None:  # executed inside AppTest
    import os
    import sys
    from pathlib import Path

    import pandas as pd

    root = Path(os.environ["TRIAGEMIND_ROOT"])
    sys.path.insert(0, str(root))
    from app.views import network_flow_view
    from app.views.network_flow_view import _render_classifier_diagnostics, _render_integrated_triage
    from scripts.run_generation_evaluation_v1 import mock_generator

    # Test-only substitution: expose the Gemini mode, but with the SYNTHETIC mock.
    network_flow_view.gemini_configured = lambda: True
    network_flow_view.make_gemini_generator = lambda **kwargs: mock_generator

    frame = pd.read_csv(root / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv", nrows=30)
    _render_integrated_triage(frame, False)
    _render_classifier_diagnostics(frame)


def main(OUTPUT: Path = OUTPUT) -> None:
    os.environ["TRIAGEMIND_ROOT"] = str(ROOT)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys.path.insert(0, str(ROOT))
    import src.database.db_manager as dbm

    temporary = tempfile.TemporaryDirectory(prefix="triagemind_flow_page_smoke_")
    original_init = dbm.DatabaseManager.__init__

    def temporary_database_init(self, db_path=None):  # the page's audit rows must not reach the real database
        original_init(self, db_path or Path(temporary.name) / "temporary.sqlite3")

    dbm.DatabaseManager.__init__ = temporary_database_init
    try:
        checks = run_page()
        checks["audit_rows_in_temporary_database"] = len(dbm.DatabaseManager().get_audit_log(200))
    finally:
        dbm.DatabaseManager.__init__ = original_init
        temporary.cleanup()
    checks["passed"] = checks["passed"] and checks["audit_rows_in_temporary_database"] > 0
    OUTPUT.mkdir(parents=True, exist_ok=True)
    checks["note"] = "Gemini mode exercised with the SYNTHETIC mock generator; no live API call. Audit rows went to a temporary database."
    (OUTPUT / "apptest_summary_v2_offline_and_gemini_mode.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))
    sys.exit(0 if checks["passed"] else 1)


def run_page() -> dict:
    from streamlit.testing.v1 import AppTest

    start = time.time()
    at = AppTest.from_function(page, default_timeout=300).run()
    checks = {"initial_exceptions": [str(e.value)[:300] for e in at.exception],
              "initial_errors": [e.value for e in at.error]}
    at.selectbox(key="integrated_flow_row").set_value(3)
    at.button(key="integrated_triage_button").click().run()
    checks["single_exceptions"] = [str(e.value)[:300] for e in at.exception]
    checks["single_errors"] = [e.value for e in at.error if "Decision:" not in e.value]
    checks["decision_banners"] = [x.value for x in list(at.success) + list(at.error) + list(at.info) if "Decision:" in x.value]
    checks["metrics"] = [(m.label, m.value) for m in at.metric]
    at.number_input[0].set_value(10)
    at.button(key="batch_triage_button").click().run()
    checks["batch_exceptions"] = [str(e.value)[:300] for e in at.exception]
    checks["dataframes_rendered"] = len(at.dataframe)

    # Gemini mode: refused without consent, then runs with the mock generator.
    at.radio(key="flow_analysis_mode").set_value("Gemini analysis (grounded narrative, live API)").run()
    at.button(key="integrated_triage_button").click().run()
    checks["gemini_without_consent_warned"] = any("Tick the approval box" in w.value for w in at.warning)
    at.checkbox(key="flow_gemini_consent").check().run()
    at.button(key="integrated_triage_button").click().run()
    checks["gemini_exceptions"] = [str(e.value)[:300] for e in at.exception]
    checks["gemini_narrative_heading"] = any("Gemini grounded narrative" in m.value for m in at.markdown)
    checks["gemini_verifier_banner"] = [x.value for x in list(at.success) + list(at.error) if "Verifier" in x.value]
    checks["gemini_decision_banners"] = [x.value for x in list(at.success) + list(at.error) + list(at.info) if "Decision:" in x.value]
    checks["seconds"] = round(time.time() - start, 1)
    checks["passed"] = (not checks["initial_exceptions"] and not checks["single_exceptions"]
                        and not checks["batch_exceptions"] and not checks["single_errors"]
                        and len(checks["decision_banners"]) == 1 and len(checks["metrics"]) == 3
                        and checks["gemini_without_consent_warned"] and not checks["gemini_exceptions"]
                        and checks["gemini_narrative_heading"] and len(checks["gemini_verifier_banner"]) == 1
                        and checks["gemini_decision_banners"] == checks["decision_banners"])
    return checks


if __name__ == "__main__":
    main(Path(sys.argv[sys.argv.index("--output-directory") + 1]) if "--output-directory" in sys.argv else OUTPUT)
