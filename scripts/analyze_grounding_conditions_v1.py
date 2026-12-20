"""Is the difference in human-judged grounding between LLM-only and RAG larger than chance? (after the ratings; exploratory)

Uses the final judgements of the grounding study (both reviewers' shared answer, or the third reviewer's where they
differed). Resamples the 60 flows, because statements about the same flow are not independent. Reads stored files only.

  python scripts/analyze_grounding_conditions_v1.py      -> results/grounding_conditions_v1/summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUN = "gemini_20261213_102830"
FOLDER = ROOT / "data/human_study_v1/grounding" / RUN
OUT = ROOT / "results/grounding_conditions_v1"
SEED, BOOTSTRAPS = 20261220, 10000


def final_judgements(one: pd.DataFrame, two: pd.DataFrame, third: pd.DataFrame) -> pd.Series:
    """item_id -> yes/no. A disagreement without a third answer is an error, never a guess."""
    def answer(frame):
        frame = frame.set_index("item_id")
        return (frame["supported_by_cited_evidence"] + frame["recommendation_supported"]).str.strip().str.lower()

    a, b = answer(one), answer(two)
    b = b.reindex(a.index)
    final = a.where(a == b, third.set_index("item_id")["final_judgement"].str.strip().str.lower().reindex(a.index))
    if not final.isin(["yes", "no"]).all():
        raise ValueError("every statement needs a final yes or no")
    return final


def compare(rows: pd.DataFrame) -> dict:
    """Share of supported statements per condition, and RAG minus LLM-only with a flow-level bootstrap interval."""
    counts = rows.groupby(["case_id", "condition"])["supported"].agg(["sum", "size"]).unstack(fill_value=0)
    flows = len(counts)
    index = np.random.default_rng(SEED).integers(0, flows, (BOOTSTRAPS, flows))
    share, sampled, result = {}, {}, {"flows": flows}
    for name in ("llm_only", "rag"):
        good, total = counts[("sum", name)].to_numpy(float), counts[("size", name)].to_numpy(float)
        share[name], sampled[name] = 100 * good.sum() / total.sum(), 100 * good[index].sum(1) / total[index].sum(1)
        result[name] = {"statements": int(total.sum()), "unsupported": int(total.sum() - good.sum()), "supported_percent": share[name]}
    difference = sampled["rag"] - sampled["llm_only"]
    result["rag_minus_llm_only_points"] = {"estimate": share["rag"] - share["llm_only"],
                                           "interval_95": np.percentile(difference, [2.5, 97.5]).tolist()}
    return result


def main() -> None:
    read = lambda name: pd.read_csv(FOLDER / name, keep_default_na=False)  # noqa: E731
    one = read("reviewer_1_claims.csv")
    final = final_judgements(one, read("reviewer_2_claims.csv"), read("adjudication.csv"))
    rows = one[["item_id", "case_id", "claim_type"]].merge(read("PRIVATE_conditions.csv")[["item_id", "condition"]], on="item_id")
    rows["supported"] = rows["item_id"].map(final) == "yes"
    action = rows["claim_type"] == "recommendation"
    summary = {"experiment": "grounding_conditions_v1", "generation_run": RUN, "planned_before_ratings": False,
               "claims": compare(rows[~action]), "recommendations": compare(rows[action])}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
