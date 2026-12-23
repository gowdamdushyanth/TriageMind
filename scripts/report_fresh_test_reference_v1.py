"""Reference values on the OFFICIAL test file for the table of the independent final test (23 Dec 2026).

The independent test (scripts/evaluate_unsw_full_independent_v1.py) compared only two of its measures with the test file,
because only those two had published test-file values. This script computes the same six measures, with the same code,
on the Normal and Generic flows of the official test file, so the table can show every row for both. It never reads the
unseen records and changes nothing in the independent test. Nothing is fitted, tuned or chosen.

Usage: python -I scripts/report_fresh_test_reference_v1.py   -> results/unsw_fresh_test_reference_v1/summary.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import evaluate_unsw_full_independent_v1 as ev  # noqa: E402

OUT = ROOT / "results/unsw_fresh_test_reference_v1"


def main() -> None:
    target = OUT / "summary.json"
    if target.exists():
        sys.exit(f"{target} exists; it is written once")
    test = pd.read_csv(ev.TEST, low_memory=False)
    test["attack_cat"] = test["attack_cat"].astype(str).str.strip().replace({"": "Normal", "nan": "Normal"})
    frame = test[test["attack_cat"].isin(ev.CATEGORIES)].reset_index(drop=True)
    cats = frame["attack_cat"].to_numpy()
    _, info = ev.load("app")
    classes = info["classes"]
    k, normal, generic = len(classes), classes.index("Normal"), classes.index("Generic")
    models = {}
    for name in ("app", "earlier_app"):
        model, information = ev.load(name)
        pred, conf = ev.predict(model, information, frame, classes)
        states = ev.state(pred, conf >= float(information["abstention_threshold"]), k)
        tables = {c: np.bincount(states[cats == c], minlength=2 * k) for c in ev.CATEGORIES}
        models[name] = {key: round(value, 5) for key, value in ev.measures(tables, k, normal, generic).items()}
    summary = {"created": datetime.now().isoformat(timespec="seconds"), "data": "official test file, Normal and Generic flows only",
               "test_file_sha256": ev.sha256(ev.TEST), "flows": {c: int((cats == c).sum()) for c in ev.CATEGORIES},
               "models": models}
    OUT.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
