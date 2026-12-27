"""Read saved result files for the interface. Nothing here computes or changes a result."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]


@st.cache_data(show_spinner=False)
def _json(relative: str, modified: float) -> dict | None:
    try:
        return json.loads((ROOT / relative).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@st.cache_data(show_spinner=False)
def _csv(relative: str, modified: float, index: int | None) -> pd.DataFrame | None:
    try:
        return pd.read_csv(ROOT / relative, index_col=index)
    except (OSError, ValueError):
        return None


def load(relative: str | Path | None) -> dict | None:
    """A JSON result, or None when it is not on this machine. Re-read when the file changes."""
    if not relative:
        return None
    path = ROOT / relative
    return _json(Path(relative).as_posix(), path.stat().st_mtime) if path.is_file() else None


def load_csv(relative: str | Path | None, index: int | None = None) -> pd.DataFrame | None:
    if not relative:
        return None
    path = ROOT / relative
    return _csv(Path(relative).as_posix(), path.stat().st_mtime, index) if path.is_file() else None


def latest(pattern: str) -> str | None:
    """Newest matching file (run folders carry their date), as a path from the project folder."""
    found = sorted(ROOT.glob(pattern))
    return found[-1].relative_to(ROOT).as_posix() if found else None


def grounding_study() -> dict | None:
    """Latest finished human grounding study, or None."""
    for path in sorted(ROOT.glob("results/human_study_v1/grounding/run_*/summary.json"), reverse=True):
        data = load(path.relative_to(ROOT))
        if data and data.get("status") == "COMPUTED":
            return data
    return None


@st.cache_resource(show_spinner="Loading the ATT&CK search...")
def retriever():
    """One ATT&CK search for the whole app, so that the language model is loaded once."""
    from src.triage.mitre_retrieval import MitreRetriever  # slow to import; needed only here

    return MitreRetriever()


REVIEWERS = ("Who rated: human reviewers found through a contact of the team, who described them as interns and a security analyst. "
             "Two rated separately and a third decided where they differed. They were asked not to use AI tools, which the team could not "
             "check. The team did not change any rating.")
SEVERITY_TEST = "results/human_study_v1/severity_fresh150/summary.json"  # the formula on 150 new alerts
SEVERITY_TEST_MODELS = {"v3": "R(x), learned weights", "v2": "R(x), earlier weights", "initial": "R(x), starting weights"}
SEVERITY_SETTINGS = "results/severity_baselines_v1/summary.json"  # every way of rating on all 450 rated alerts, with the classifier of the app
SEVERITY_NOW = "TriageMind now"


SEVERITY_WAYS = {"learned": SEVERITY_NOW, "r_x_refit": "R(x), searched again", "r_x_app": "R(x), learned weights", "r_x_synopsis_start": "R(x), starting weights",
                 "category_table": "Fixed level per type", "always_low": "Always answering Low"}  # the same rows as the severity table of the report


def severity_rows(result: dict) -> pd.DataFrame:
    """One row per way of rating the 450 alerts. Anything learned is cross-validated over ten repeats, so its counts are averages."""
    rows = []
    for key, name in SEVERITY_WAYS.items():
        scores = result["cross_validated"][key]
        low, high = scores["macro_f1_ci95"]
        truth = scores["confusion_rows_truth"]  # rows: people, columns: this way of rating; Low, Medium, High or Critical
        right, caught, false_high = (int(count + 0.5 + 1e-9) for count in (truth[0][0] + truth[1][1] + truth[2][2], truth[2][2], truth[0][2] + truth[1][2]))
        rows.append({"settings": name, "macro-F1": scores["macro_f1"]["mean"], "95% interval": f"{low:.2f} to {high:.2f}", "accuracy": scores["accuracy"]["mean"],
                     "right": right, "serious alerts caught": caught, "false High alerts": false_high})
    return pd.DataFrame(rows)


def severity_test_rows(test: dict) -> pd.DataFrame:
    """One row per severity setting from the independent 150-flow test."""
    rows = []
    for key, name in {**SEVERITY_TEST_MODELS, "always_low": "Always answering Low"}.items():
        model = test["three_class"][key]
        truth = model["confusion_mean_rows_truth"]  # rows: human label, columns: TriageMind; Low, Medium, High+
        low, high = model["macro_f1_95"]
        rows.append({"settings": name, "macro-F1": model["macro_f1"]["mean"], "95% interval": f"{low:.2f} to {high:.2f}",
                     "right": int(truth[0][0] + truth[1][1] + truth[2][2]), "serious alerts caught": int(truth[2][2]),
                     "false High alerts": int(truth[0][2] + truth[1][2])})
    return pd.DataFrame(rows)
