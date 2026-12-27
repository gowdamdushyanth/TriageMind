"""How often would the second look be asked? (27 Dec 2026)

The app asks for a written reason when an analyst closes an alert that TriageMind calls an attack (src/risk/second_look.py). This
script counts, in the answers of the second timed study given with TriageMind's output (three people, 120 answers), how many
wrong closings the question would have reached and how many right closings it would have slowed down. It cannot say how many
people would have changed their mind: that needs a new study. The question was designed after these answers were known.

Usage: python scripts/evaluate_second_look_v1.py -> results/second_look_v1/summary.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.risk.second_look import needs_reason  # noqa: E402

SOURCE, OUT = ROOT / "results/human_study_v1/workload_v2_third/per_answer.csv", ROOT / "results/second_look_v1"


def count(answers: pd.DataFrame) -> dict:
    shown = answers[answers["condition"] == "with"]
    asked = pd.Series([needs_reason(a, p) for a, p in zip(shown["action"], shown["tm_category"])], index=shown.index)
    closed, attack = shown["action"] == "close", shown["dataset_label"] == 1
    return {"answers": len(shown), "closed": int(closed.sum()), "asked": int(asked.sum()),
            "attacks_closed": int((closed & attack).sum()), "attacks_closed_asked": int((asked & attack).sum()),
            "normal_closed": int((closed & ~attack).sum()), "normal_closed_asked": int((asked & ~attack).sum())}


if __name__ == "__main__":
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    frame = pd.read_csv(SOURCE)
    result = {"experiment": "second_look_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__, **count(frame),
              "by_reviewer": {f"reviewer {s}": count(p) for s, p in frame.groupby("slot")}}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "plan"}, indent=1))
