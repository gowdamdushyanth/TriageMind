"""Fewer false marks on Gemini's guesses (plan of 27 Dec 2026, before the score on the first study; guide's point 39).

Weak spot  With pipeline v11 the marks find all 14 unsupported statements of the second study, but also mark 17 of the 186 good ones. I read these 17: 16 are
           guesses ("may represent ..."), and 14 of the 16 name the very attack category that a cited line predicts. The word check complains about a second word
           ("probing" beside "fuzzing"), the entailment model about a general one ("a targeted service"). The second reader had accepted all of them.
Rule       src/ai/support_check.py, names_cited_category: a guess that names the category predicted by one of its cited lines loses the marks of the word check and the
           entailment model, if the second reader accepts it. Nothing else changes. Without a second reading all marks stay.
Development the second study: it is where the rule comes from, so its numbers there are no test.
Test       the FIRST study: its 151 guesses (8 of them judged unsupported by people) were not looked at for this rule. There was no second reading there, so the
           rule is tested without its safety net: it may only see the words. That is harder than its use in the app.
           Counted: marks on good and on unsupported guesses before and after the rule; unsupported guesses that the rule would clear.
Adoption   on the first study the rule clears at most 1 of the 8 unsupported guesses and at least a third of the marks on good guesses, and on the second study all 14
           unsupported statements stay marked
Limits     8 and 11 unsupported guesses are few. The same reviewers judged both studies.

Usage: python scripts/guess_rule_v1.py   -> results/guess_rule_v1/summary.json (one time)
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.ai.plain_evidence import plain_evidence  # noqa: E402
from src.ai.support_check import names_cited_category, unsupported_mentions  # noqa: E402

OUT, SECOND, CONFIG = ROOT / "results/guess_rule_v1", ROOT / "results/second_reader_v1/per_statement.csv", ROOT / "configs/flow_pipeline_v11.json"


def lines_of(cited: object) -> list[str]:
    return [part.split(": ", 1)[1] if ": " in part else part for part in str(cited).split(" || ")]


def table(good: np.ndarray, before: np.ndarray, after: np.ndarray) -> dict:
    dropped = int((good & before & ~after).sum())
    return {"unsupported": int((~good).sum()), "good": int(good.sum()), "unsupported_marked": [int((~good & before).sum()), int((~good & after).sum())],
            "good_marked": [int((good & before).sum()), int((good & after).sum())], "p_good_marks": float(binomtest(0, dropped, 0.5).pvalue) if dropped else 1.0}


def main() -> None:
    if (OUT / "summary.json").exists():
        raise SystemExit("Already tested.")
    import torch
    from evaluate_support_check_v1 import labelled
    from src.ai.entailment_check import EntailmentCheck

    torch.set_num_threads(4)
    first = labelled()
    first = first[first["claim_type"] == "hypotheses"].reset_index(drop=True)
    cited = [" ".join(lines_of(c)) for c in first["cited_evidence_text"].fillna("")]
    check = EntailmentCheck.load(json.loads(CONFIG.read_text(encoding="utf-8"))["entailment_check"])
    scores: list[float] = []
    for i in range(0, len(first), 16):
        part = first.iloc[i:i + 16]
        scores += check.score([(plain_evidence(lines_of(r.cited_evidence_text)), str(r.claim_text)) for r in part.itertuples()])
    words = np.array([bool(unsupported_mentions(t, c)) for t, c in zip(first["claim_text"], cited)])
    before, clear = words | (np.array(scores) < check.cutoff), np.array([names_cited_category(t, c) for t, c in zip(first["claim_text"], cited)])
    good = first["supported"].to_numpy(bool)
    test = {**table(good, before, before & ~clear), "guesses_that_name_the_cited_category": {"good": int((good & clear).sum()), "unsupported": int((~good & clear).sum())},
            "unsupported_guesses_cleared": first.loc[~good & before & clear, "claim_text"].tolist()}

    second = pd.read_csv(SECOND)
    second = second[second["set"] == "judged"]
    ok = second["good"].to_numpy(bool)
    old, reader = second["present"].to_numpy(bool), second["reader"].to_numpy(bool)
    clear2 = (second["kind"] == "hypotheses").to_numpy() & np.array([names_cited_category(t, " ".join(lines_of(c))) for t, c in zip(second["text"], second["cited"])])
    development = table(ok, old | reader, (old & ~clear2) | reader)
    adopted = bool(test["unsupported_marked"][0] - test["unsupported_marked"][1] <= 1 and test["good_marked"][1] <= test["good_marked"][0] * 2 / 3
                   and development["unsupported_marked"][1] == development["unsupported"])
    result = {"first_study_guesses_without_second_reading": test, "second_study_with_second_reading": development, "adopted": adopted}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps({"experiment": "guess_rule_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), **result}, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
