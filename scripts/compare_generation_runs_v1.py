"""The two Gemini runs side by side, by measures that need no people (26 Dec 2026).

The second run (strict evidence rules, the app's current pipeline) uses 60 other alerts, so a difference between the runs is
described and not credited to one change. The word searches are simple and were written after the first run had been read:
  needs a line      the citation completion (src/ai/citation_completion.py) finds an evidence line that the statement names but
                    does not cite
  missing mention   the statement names a field, value, category or technique that its cited lines lack (src/ai/support_check.py)
  INT misread       a statement about the state INT also says interrupted, initialising, internal or attempted
  no doubt word     a hypothesis without a word such as may, might, could, possible or likely
None of them says whether a statement is supported: only people decide that.
Output: results/human_study_v1/grounding_strict_v1/compared_with_first_run.json
"""

from __future__ import annotations

import json
import re

import numpy as np

import grounding_strict_v1 as study

RUNS = {"first run": "gemini_20261213_102830", "second run": "app_strict_gemini_20261226_221957"}
MISREAD, DOUBT = (re.compile(p, re.IGNORECASE) for p in (r"interrupt|initiali|internal|attempted",
                                                        r"\b(may|might|could|possib|potential|suggest|likely|appears?|consistent|indicat)"))


def main() -> None:
    out = {"plan": __doc__}
    for name, run in RUNS.items():
        rows, evidence = study.statements(study.RUNS / run)
        measures = study.machine_measures(study.RUNS / run, rows, evidence)
        for condition in study.CONDITIONS:
            texts, m = [r["claim_text"] for r in rows[condition]], measures[condition]
            about_int = [t for t in texts if re.search(r"\bINT\b", t)]
            guesses = [r["claim_text"] for r in rows[condition] if r["claim_type"] == "hypotheses"]
            out[f"{name}, {condition}"] = {
                "statements": m["statements"], "need_a_line": m["completed_statements"], "need_a_line_share": m["completed_statements"] / m["statements"],
                "missing_mention": m["with_missing_mention_before"], "missing_mention_share": m["with_missing_mention_before"] / m["statements"],
                "missing_mention_after_completion": m["with_missing_mention_after"],
                "about_int": len(about_int), "int_misread": sum(bool(MISREAD.search(t)) for t in about_int),
                "hypotheses": len(guesses), "hypotheses_without_doubt_word": sum(not DOUBT.search(t) for t in guesses),
                "lines_cited_mean": float(np.mean([len(r["cited_refs"].split("|")) for r in rows[condition]])),
                "invented_technique_ids": m["fabricated_id"]["unsupported_ids"], "technique_ids": m["fabricated_id"]["generated_ids"],
                "verifier": m["verifier_status_counts"]}
    (study.OUT / "compared_with_first_run.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "plan"}))


if __name__ == "__main__":
    main()
