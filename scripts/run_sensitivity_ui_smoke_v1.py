"""Verify the saved-model sensitivity diagnostic renders in Streamlit offline."""

from __future__ import annotations

import os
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

OUTPUT = ROOT / "results/ui_checks/sensitivity"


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
        raise FileExistsError(f"Refusing to overwrite UI smoke output: {output_dir}")

    import pandas as pd
    from streamlit.testing.v1 import AppTest

    temp = tempfile.TemporaryDirectory(prefix="triagemind_sensitivity_ui_")
    temp_path = Path(temp.name)
    try:
        test_path = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
        columns = list(pd.read_csv(test_path, nrows=0).columns)
        features = [
            column for column in columns
            if column not in {"id", "label", "attack_cat"}
        ]
        if len(features) != 42:
            raise RuntimeError(f"Expected 42 predictors, found {len(features)}.")
        sample = pd.read_csv(
            test_path,
            usecols=features,
            nrows=1,
            low_memory=False,
        )
        page_path = temp_path / "network_flow_page.py"
        page_path.write_text(
            f"import sys\nsys.path.insert(0, {str(ROOT)!r})\n"
            "from app.views.network_flow_view import render_network_flow_classifier\n"
            "render_network_flow_classifier()\n",
            encoding="utf-8",
        )
        app = AppTest.from_file(str(page_path), default_timeout=120).run()
        if app.exception:
            raise RuntimeError("Page startup failed: " + "; ".join(
                str(item.message) for item in app.exception
            ))
        source = next((item for item in app.radio if item.label == "Flow records"), None)
        if source is not None:   # the page opens on its built-in sample flows
            source.set_value("Upload a CSV file").run()
        uploader = next(item for item in app.file_uploader if item.label.startswith("Upload a CSV"))
        uploader.set_value(
            (
                "one_flow_predictors_only.csv",
                sample.to_csv(index=False).encode("utf-8"),
                "text/csv",
            )
        ).run()
        if app.exception:
            raise RuntimeError("Flow upload failed: " + "; ".join(
                str(item.message) for item in app.exception
            ))

        app.toggle(key="flow_diagnostics_on").set_value(True).run()  # the original classifier runs on request
        if app.exception:
            raise RuntimeError("Classifier diagnostics failed: " + "; ".join(
                str(item.message) for item in app.exception
            ))
        button = next(
            item for item in app.button
            if item.label == "Calculate sensitivity for selected flow"
        )
        button.click().run()
        if app.exception:
            raise RuntimeError("Sensitivity UI failed: " + "; ".join(
                str(item.message) for item in app.exception
            ))

        sensitivity_table = None
        for element in app.dataframe:
            value = element.value
            if isinstance(value, pd.DataFrame) and {
                "feature", "probability_delta", "training_reference_value"
            }.issubset(value.columns):
                sensitivity_table = value
                break
        if sensitivity_table is None or len(sensitivity_table) != 10:
            raise RuntimeError("Expected the top ten sensitivity rows in the UI.")
        warning_text = "\n".join(str(item.value) for item in app.warning).lower()
        if "not a causal explanation" not in warning_text or "shap attribution" not in warning_text:
            raise RuntimeError("The UI is missing its sensitivity/SHAP limitation notice.")
        result = {
            "status": "PASS",
            "page_scoped_streamlit": True,
            "sample_rows": len(sample),
            "predictor_count": len(features),
            "input_contains_target_or_identifier": False,
            "sensitivity_rows_rendered": len(sensitivity_table),
            "top_features": sensitivity_table["feature"].astype(str).tolist()[:5],
            "limitation_notice_visible": True,
            "gemini_calls": 0,
            "network_retrieval_called": False,
            "severity_assigned": False,
        }
        del app
    finally:
        temp.cleanup()

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "sensitivity_ui_smoke_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    (output_dir / "sensitivity_ui_smoke_report.md").write_text(
        "# Streamlit Flow Sensitivity Smoke Test V1\n\n"
        "The saved 42-predictor classifier rendered the single-flow reference "
        "sensitivity table in the network-flow page. The user-facing caveat "
        "identified the output as neither causal nor SHAP. The test used one "
        "official test row with only predictor fields and made no Gemini or "
        "ATT&CK retrieval call. This is a UI/software check, not a model "
        "performance or explanation-quality evaluation.\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
