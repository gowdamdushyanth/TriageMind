"""Does a recommended step cite a line that gives a reason to act? A review mark tested on both grounding studies (27 Dec 2026).

The rule (src/ai/support_check.py, step_without_reason) was found by reading the 15 steps that people rejected in the second study.
The first study was not used to find it, so it is the test; the second one is shown only for comparison. The mark never rejects an
answer. Reported: how many rejected steps are marked, how many accepted ones are marked too, and Fisher's exact test.

Usage: python scripts/evaluate_step_reason_v1.py   -> results/step_reason_v1/summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import grounding_strict_checks_v1 as second  # noqa: E402
from evaluate_support_check_v1 import labelled  # noqa: E402
from src.ai.support_check import step_without_reason  # noqa: E402

OUT = ROOT / "results/step_reason_v1/summary.json"


def score(steps: pd.DataFrame) -> dict:
    marked = steps.cited_evidence_text.fillna("").map(lambda t: step_without_reason(t, "Predicted attack category"))
    bad = ~steps.supported.astype(bool)
    hit, false = int((marked & bad).sum()), int((marked & ~bad).sum())
    return {"steps": len(steps), "rejected_by_people": int(bad.sum()), "marked": int(marked.sum()), "rejected_and_marked": hit, "accepted_but_marked": false,
            "fisher_p": float(fisher_exact([[hit, false], [int(bad.sum()) - hit, int((~bad).sum()) - false]])[1])}


def main() -> None:
    first = labelled()
    frame, texts = second.load()
    later = frame[frame.condition.isin(second.study.CONDITIONS) & (frame.claim_type == "recommendation")].merge(texts, on="item_id", validate="one_to_one")
    result = {"experiment": "step_reason_v1", "plan": __doc__, "first_study_test": score(first[first.action]),
              "second_study_where_the_rule_was_found": score(later.assign(supported=later.final == "yes"))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "plan"}, indent=1))


if __name__ == "__main__":
    main()
