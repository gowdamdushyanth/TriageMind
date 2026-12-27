"""Does the result of the second Gemini review rest on one form or one reviewer? (plan of 27 Dec 2026)

Why     The forms came back on 27 Dec 2026. Reviewer 1 used repeated sentence patterns for most comments in part A. A result that
        depends on one form is weak, so it is computed again without that form, for each part and for each reviewer alone.
        This plan was written before any result was computed.
Checks  The Grounded Claim Rate, the Unsupported Action Rate, RAG minus LLM-only (95% interval, 10,000 bootstrap samples of
        flows) and the effect of citation completion are computed again from
          final              people's final answers, as in scripts/grounding_strict_v1.py evaluate
          part_a, part_b     the final answers of one part
          without_r1_part_a  part A from reviewer 2 alone, part B from the final answers
          reviewer_1, reviewer_2   one reviewer alone, both parts
        The conclusion about RAG counts as stable if its difference has the same sign, and an interval on the same side of 0 or
        across it, in "final" and "without_r1_part_a".
Word    The automatic check for unsupported mentions (src/ai/support_check.py) was written from the errors of the first study.
check   These statements are new to it. Reported: how many statements that people call unsupported it flags (recall), and how
        many of its flags people confirm (precision), over the statements as Gemini wrote them.

Usage: python scripts/grounding_strict_checks_v1.py   once, after grounding_strict_v1.py evaluate
       -> results/human_study_v1/grounding_strict_v1/checks.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import grounding_strict_v1 as study  # noqa: E402
from src.ai.support_check import unsupported_mentions  # noqa: E402

SOURCES = ("final", "part_a", "part_b", "without_r1_part_a", "reviewer_1", "reviewer_2")


def answers(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    """The rows and the answers that one check uses; ``part`` is part_a or part_b."""
    if source in study.PARTS:
        return frame[frame.part == source]
    if source == "without_r1_part_a":
        return frame.assign(final=np.where(frame.part == "part_a", frame.two, frame.final))
    return frame.assign(final={"final": frame.final, "reviewer_1": frame.one, "reviewer_2": frame.two}[source])


def rates(frame: pd.DataFrame, draws_wanted: int = 10_000) -> dict:
    flows = sorted(frame.case_id.unique())
    draws = np.random.default_rng(study.SEED).integers(0, len(flows), (draws_wanted, len(flows)))
    data, out, spread = {c: study.with_completion(frame, c) for c in study.CONDITIONS}, {}, {}
    for c in study.CONDITIONS:
        out[c] = {}
        for name, column, action in (("grounded_claim_rate", "right", False), ("grounded_claim_rate_completed", "right_completed", False),
                                     ("unsupported_action_rate", "right", True)):
            totals = study.flow_totals(data[c], column, action, flows)
            value, picked = totals[:, 0].sum() / totals[:, 1].sum(), totals[draws].sum(axis=1)
            share = picked[:, 0] / picked[:, 1]
            value, share = (1 - value, 1 - share) if action else (value, share)
            out[c][name], spread[c, name] = float(value), share
        d = data[c]
        out[c]["completion"] = {"changed": int(d.changed.sum()), "repaired": int((d.changed & ~d.right & d.right_completed).sum()),
                                "broken": int((d.changed & d.right & ~d.right_completed).sum())}
    out["rag_minus_llm_only"] = {name: {"value": out["rag"][name] - out["llm_only"][name],
                                        "ci95": np.percentile(spread["rag", name] - spread["llm_only", name], [2.5, 97.5]).tolist()}
                                 for name in ("grounded_claim_rate", "unsupported_action_rate")}
    return out | {"flows": len(flows), "items": len(frame), "answers_no": int((frame.final == "no").sum())}


def side(block: dict) -> tuple[int, int]:
    """Sign of the difference, and on which side of 0 its interval lies (0: across)."""
    low, high = block["ci95"]
    return int(np.sign(round(block["value"], 12))), 1 if low > 0 else -1 if high < 0 else 0


def word_check(frame: pd.DataFrame, texts: pd.DataFrame) -> dict:
    out = {}
    for condition in (*study.CONDITIONS, "both"):
        part = frame[frame.condition.isin(study.CONDITIONS if condition == "both" else (condition,))].merge(texts, on="item_id", validate="one_to_one")
        flagged = np.asarray([bool(unsupported_mentions(t, e.replace(" || ", "\n"))) for t, e in zip(part.claim_text, part.cited_evidence_text)], bool)
        wrong = (part.final == "no").to_numpy()
        out[condition] = {"statements": len(part), "unsupported_for_people": int(wrong.sum()), "flagged": int(flagged.sum()), "both": int((flagged & wrong).sum())}
    return out


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.concat([f.assign(part=p) for p, f in study.check().items()], ignore_index=True)
    texts = pd.concat([pd.read_csv(study.STUDY / p / "reviewer_1_claims.csv")[["item_id", "claim_text", "cited_evidence_text"]] for p in frame.part.unique()])
    return frame, texts


def summarise(frame: pd.DataFrame, texts: pd.DataFrame) -> dict:
    blocks = {s: rates(part) for s in SOURCES if len(part := answers(frame, s))}
    return {"experiment": "grounding_strict_checks_v1", "plan": __doc__, "results": blocks,
            "stable": {m: side(blocks["final"]["rag_minus_llm_only"][m]) == side(blocks["without_r1_part_a"]["rag_minus_llm_only"][m])
                       for m in ("grounded_claim_rate", "unsupported_action_rate")},
            "word_check": word_check(frame, texts)}


if __name__ == "__main__":
    if not (study.OUT / "summary.json").exists():
        raise SystemExit("Run grounding_strict_v1.py evaluate first.")
    if (study.OUT / "checks.json").exists():
        raise SystemExit("Already done.")
    result = summarise(*load())
    (study.OUT / "checks.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "plan"}, indent=1))
