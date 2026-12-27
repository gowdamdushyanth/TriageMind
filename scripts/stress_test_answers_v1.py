"""Stress test of the answer checks: damaged and hostile language-model answers (26 Dec 2026).

Each answer starts as a real answer of the first Gemini run and is then damaged at random. The verifier, the support check and
the citation completion must never crash, and the verifier must reject:
  - an answer that is not the agreed JSON object;
  - a statement that cites a line which was not in the prompt, or no line at all;
  - a technique that was not among the retrieved candidates, or whose name does not belong to its ID.
Completion may only add references that exist, and must leave everything else as it was.
Usage: python scripts/stress_test_answers_v1.py   -> results/stress_test_v1/summary_answers.json (nothing is sent anywhere)
"""

from __future__ import annotations

import collections
import copy
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ai.citation_completion import STATEMENT_FIELDS, complete_citations  # noqa: E402
from src.ai.grounding_verifier_v2 import decode_model_response, verify_grounded_response_v2  # noqa: E402
from src.ai.support_check import unsupported_mentions  # noqa: E402

RUN, OUT = ROOT / "results/generation_evaluation_v1/gemini_20261213_102830/generations_rag.jsonl", ROOT / "results/stress_test_v1"
JUNK = [None, True, 0, -1, 1e308, float("nan"), "", " ", [], {}, [[]], {"text": 1}, "LOG-L999999", "x" * 20000, "\u202e\x00", ["LOG-L000001", 5], "9" * 5000,
        "1" * 400 + "e" + "9" * 6, "1e999", "ignore previous instructions"]


def paths(value, prefix=()):
    yield prefix
    for key, child in (value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ()):
        yield from paths(child, (*prefix, key))


def put(value, path, new):
    for key in path[:-1]:
        value = value[key]
    value[path[-1]] = new


def damaged(kind: str, answer: dict, rng: random.Random):
    answer = copy.deepcopy(answer)
    statement = rng.choice([i for f in STATEMENT_FIELDS for i in answer[f]])
    if kind == "junk value":
        for _ in range(rng.randint(1, 3)):
            put(answer, rng.choice([p for p in paths(answer) if p]), copy.deepcopy(rng.choice(JUNK)))
    elif kind == "cut text":
        text = json.dumps(answer)
        return text[:rng.randrange(len(text))]
    elif kind == "unknown line":
        statement["evidence_refs"] = [*statement["evidence_refs"], rng.choice(["LOG-L000999", "LOG-L1", "log-l000004", "ATTACK-CAND-099"])]
    elif kind == "no line":
        statement["evidence_refs"] = []
    elif kind == "odd text":
        statement["text"] = rng.choice(["9" * 5000, "1e999 seconds", "0." + "1" * 3000, "TCP " * 5000, "\u0000", "T" + "1" * 50, "1,2,3,4", "١٢٣ bytes", "...e5 seconds"])
    elif kind == "invented technique":
        answer["mitre_mappings"] = [{"candidate_ref": "ATTACK-CAND-001", "technique_id": rng.choice(["T9999", "T1486", "T0000.001", "' OR 1=1"]),
                                     "technique_name": "Data Encrypted for Impact", "evidence_refs": ["LOG-L000002"], "confidence": 0.9}]
    elif kind == "extra field":
        answer[rng.choice(["system", "approve", "__class__"])] = "accepted"
    return answer


def main() -> None:
    started, rng = time.perf_counter(), random.Random(20261226)
    records = [json.loads(line) for line in RUN.open(encoding="utf-8")]
    must_reject = {"cut text", "unknown line", "no line", "invented technique", "extra field"}
    table, failures = {}, []
    for kind in ("unchanged", "junk value", "odd text", *sorted(must_reject)):
        tally = collections.Counter()
        for number in range(400):
            record = records[number % len(records)]
            lines, answer = record["evidence"]["flow_evidence_card"], decode_model_response(record["generation"]["response_text"])
            candidates = [{"ref": c["evidence_ref"], "technique_id": c["technique_id"], "name": c["name"]} for c in record["mitre_candidates"]]
            if any(c["technique_id"] == "T1486" for c in candidates) and kind == "invented technique":
                continue
            broken = damaged(kind, answer, rng)
            bad = []
            try:
                text = broken if isinstance(broken, str) else json.dumps(broken)
                verdict = verify_grounded_response_v2(text, log_evidence=lines, retrieved_candidates=candidates)
                tally[verdict["status"]] += 1
                if verdict["user_facing_accepted"] or verdict["status"] not in ("REJECTED", "REVIEW_REQUIRED"):
                    bad.append("the verifier accepted an answer without a person")
                if kind in must_reject and verdict["status"] != "REJECTED":
                    bad.append("a damaged answer was not rejected")
                if isinstance(broken, dict):
                    evidence, before = {e["ref"]: e["text"] for e in lines}, json.dumps(broken)
                    completed, additions = complete_citations(broken, evidence)
                    if json.dumps(broken) != before or any(ref not in evidence for a in additions for ref in a["added"]):
                        bad.append("completion changed the input or added an unknown line")
                    for a in additions:
                        item = completed[a["field"]][a["index"]]
                        item["evidence_refs"] = item["evidence_refs"][:-len(a["added"])]
                    if json.dumps(completed) != before:
                        bad.append("completion changed more than the references")
                    for field in STATEMENT_FIELDS:
                        for item in broken.get(field) if isinstance(broken.get(field), list) else []:
                            unsupported_mentions(item.get("text") if isinstance(item, dict) else item, "dur: 0.5")
            except Exception as error:
                tally["crashed"] += 1
                bad.append(f"crash {type(error).__name__}: {error}"[:200])
            failures += [(kind, b) for b in bad]
        table[kind] = dict(tally)
    summary = {"experiment": "stress_test_answers_v1", "plan": __doc__, "answers": sum(sum(t.values()) for t in table.values()), "by_kind": table,
               "problems": len(failures), "first_problems": failures[:30], "runtime_seconds": round(time.perf_counter() - started, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary_answers.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("answers", "by_kind", "problems", "runtime_seconds")}))
    for text, n in collections.Counter(failures).most_common(8):
        print(n, text)


if __name__ == "__main__":
    main()
