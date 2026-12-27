"""When should the adopted entailment model mark a claim? The cut-off comes from the first study and is tested on the second (27 Dec 2026).

The model's own answer would mark about half of the supported claims (results/nli_support_v3). A mark on every second claim does not
help an analyst. The cut-off is therefore the P(entailment) below which 15% of the supported claims of the FIRST study lie. It is then
applied once to the claims of the second study. A mark never changes the status of an answer.

Usage: python scripts/choose_entailment_cutoff_v1.py   -> results/nli_support_v3/cutoff.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results/nli_support_v3"
SHARE = 0.15


def score(claims: pd.DataFrame, column: str, cut: float) -> dict:
    marked, bad = claims[column] < cut, ~claims.supported
    return {"unsupported_marked": [int((marked & bad).sum()), int(bad.sum())], "supported_marked": [int((marked & ~bad).sum()), int((~bad).sum())]}


def main() -> None:
    summary = json.loads((FOLDER / "summary.json").read_text(encoding="utf-8"))
    name = summary["adopted"]
    column = f"p_entailment_{name}"
    first, second = pd.read_csv(ROOT / "results/nli_support_v2/per_claim.csv"), pd.read_csv(FOLDER / "per_claim.csv")
    cut = float(np.quantile(first.loc[first.supported, column], SHARE))
    result = {"plan": __doc__, "model": summary["models"][name]["model"], "cutoff": cut, "first_study_where_it_was_chosen": score(first, column, cut),
              "second_study_test": score(second, column, cut)}
    (FOLDER / "cutoff.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "plan"}, indent=1))


if __name__ == "__main__":
    main()
