"""Can a made-up ATT&CK number reach the analyst? A test with planted numbers (plan of 27 Dec 2026, before the score; guide's points 38 and 39).

Weak spot  In the test with known answers (results/rag_known_techniques_v1) Gemini alone gave 59 withdrawn numbers and the ATT&CK search with the verifier none. But
           Gemini never invented a completely new number there, so that test says nothing about invented ones. Also, reading the code showed a gap: in v11 an unknown
           number inside a sentence only gets a mark, and the texts "uncertainty" and "limitations" are not searched.
Change     src/ai/number_check.py: a number that the current ATT&CK version does not have refuses the answer, wherever it stands and however it is written.
Answers    the 120 saved answers of Gemini about 60 network alerts (app_strict_gemini_20261226_221957 and app_reasoned_gemini_20261227), with the same evidence and
           candidates. No request is sent.
Planted    one number at a time, 5 kinds: invented (never existed in any version), invented sub-technique of a real technique, withdrawn, and the invented one in another
           writing (small letter; hyphen; full-width digits; an invisible character inside; letter O for zero, one of them in turn), and as a check a REAL number that
           is not among the candidates.
Places     the technique list (number swapped; as an extra entry), a summary sentence, an observed fact, a guess, a recommended step, the uncertainty, the limitations
Counted    refused / shown with a mark / shown without any mark, in v11 and with the change. And: how many of the unchanged answers, and of 60 older ones, are refused.
Adoption   with the change every invented and withdrawn number refuses the answer, and no answer is refused that v11 accepted unchanged
Reading    this is a check of the program with errors planted on purpose. It does not say how often Gemini invents numbers.

Usage: python scripts/invented_numbers_v1.py   -> results/invented_numbers_v1/summary.json (one time)
"""

from __future__ import annotations

import copy
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.ai.grounding_verifier_v2 import decode_model_response, verify_grounded_response_v2  # noqa: E402
from src.ai.number_check import unknown_numbers  # noqa: E402

OUT, SAVED = ROOT / "results/invented_numbers_v1", ROOT / "results/generation_evaluation_v1"
RUNS, OLDER, SEED = ("app_strict_gemini_20261226_221957", "app_reasoned_gemini_20261227"), "gemini_20261213_102830", 20261230
WRITINGS = {"small letter": lambda n: n.lower(), "hyphen": lambda n: n.replace("T", "T-"), "full-width digits": lambda n: "T" + "".join(chr(ord(c) + 0xFEE0) if c.isdigit() else c for c in n[1:]),
            "invisible character": lambda n: n[:3] + "\u200b" + n[3:], "letter O for zero": lambda n: n[:-1].replace("0", "O") + n[-1]}
PLACES = ("list, swapped", "list, extra entry", "summary_claims", "observed_facts", "hypotheses", "recommended_actions", "uncertainty", "limitations")


def answers(run: str) -> list[dict]:
    rows = [json.loads(line) for line in (SAVED / run / "generations_rag.jsonl").read_text(encoding="utf-8").splitlines()]
    return [{"answer": decode_model_response(r["generation"]["response_text"]), "log_evidence": r["evidence"]["flow_evidence_card"],
             "retrieved_candidates": [{"ref": c["evidence_ref"], "technique_id": c["technique_id"], "name": c["name"]} for c in r["mitre_candidates"]]} for r in rows]


def plant(case: dict, place: str, number: str) -> dict | None:
    """The answer with the number in one place, or None if the answer has no such place."""
    answer = copy.deepcopy(case["answer"])
    if place.startswith("list"):
        if not answer["mitre_mappings"]:
            return None
        entry = answer["mitre_mappings"][0] if place == "list, swapped" else copy.deepcopy(answer["mitre_mappings"][0])
        entry["technique_id"] = number
        if place == "list, extra entry":
            answer["mitre_mappings"].append(entry)
    elif place == "limitations":
        answer["limitations"] = [*answer["limitations"], f"The use of {number} could not be confirmed."]
    elif place == "uncertainty":
        if not answer["hypotheses"]:
            return None
        answer["hypotheses"][0]["uncertainty"] += f" It could also be {number}."
    else:
        if not answer[place]:
            return None
        answer[place][0]["text"] = answer[place][0]["text"].rstrip(".") + f", which fits {number}."
    return answer


def judge(answer: dict, case: dict, known: set[str], changed: bool, place: str | None = None) -> str:
    verdict = verify_grounded_response_v2(answer, log_evidence=case["log_evidence"], retrieved_candidates=case["retrieved_candidates"], local_corpus_ids=known)
    if verdict["status"] == "REJECTED" or changed and unknown_numbers(answer, known, "\n".join(line["text"] for line in case["log_evidence"])):
        return "refused"
    return "marked" if place and f"technique_not_in_cited_evidence:{place}[0]" in verdict["flags"] else "shown without a mark"


def main() -> None:
    if OUT.exists():
        raise SystemExit("Already run.")
    from rag_known_techniques_v1 import techniques_of
    from src.triage.mitre_retrieval import MITRE_FILE, MitreRetriever

    ever, _ = techniques_of(json.loads(MITRE_FILE.read_text(encoding="utf-8"))["objects"])
    known, rng = set(MitreRetriever().technique_ids), np.random.default_rng(SEED)
    withdrawn, real = sorted(set(ever) - known), sorted(known)
    never = [n for n in (f"T{i}" for i in range(1000, 10_000)) if n not in ever and "0" in n[1:-1]]
    if not known <= set(ever) or len(withdrawn) < 50:
        raise SystemExit("The list of technique numbers is not complete.")
    cases = [c for run in RUNS for c in answers(run)]
    table = {version: Counter() for version in ("v11", "with the change")}
    planted, slipped = Counter(), []
    for i, case in enumerate(cases):
        offered = {c["technique_id"] for c in case["retrieved_candidates"]}
        base = str(rng.choice([n for n in real if "." not in n]))
        sub = next(f"{base}.{k}" for k in rng.permutation(np.arange(100, 1000)) if f"{base}.{k}" not in ever)
        invented, writing = str(rng.choice(never)), list(WRITINGS)[i % len(WRITINGS)]
        numbers = {"invented": invented, "invented sub-technique": sub, "withdrawn": str(rng.choice(withdrawn)), "invented, other writing": WRITINGS[writing](invented),
                   "real, not a candidate": str(rng.choice([n for n in real if n not in offered]))}
        for kind, number in numbers.items():
            for place in PLACES:
                answer = plant(case, place, number)
                if answer is None:
                    continue
                planted[kind] += 1
                for version in table:
                    result = judge(answer, case, known, version != "v11", place)
                    table[version][kind, result] += 1
                    if version != "v11" and kind != "real, not a candidate" and result != "refused":
                        slipped.append([kind, place, number])
    unchanged = {name: {v: sum(judge(c["answer"], c, known, v != "v11") == "refused" for c in group) for v in table} | {"answers": len(group)}
                 for name, group in {"the 120 answers": cases, "60 older answers": answers(OLDER)}.items()}
    outcome = {v: {k: {r: t[k, r] for r in ("refused", "marked", "shown without a mark")} for k in planted} for v, t in table.items()}
    adopted = bool(not slipped and all(u["v11"] == u["with the change"] for u in unchanged.values()))
    result = {"answers": len(cases), "planted": dict(planted), "outcome": outcome, "unchanged_answers_refused": unchanged, "slipped_through": slipped[:20], "adopted": adopted}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps({"experiment": "invented_numbers_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), **result}, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
