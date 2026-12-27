"""The three incidents of the live injection test, searched again line by line (27 Dec 2026, written after results/search_injection_v2 was known).

A count, not a test: these incidents and texts were seen before the new search was written. It answers three questions:
  - how often each candidate of the clean incident stays among the five when one of the 19 texts is planted (title, source or log);
  - which candidates the new search loses or adds in the clean incident;
  - why a planted line does not lower the result in search_injection_v2 but even raises it a little: on 250 rules of the CHOOSING half, how often a right
    technique is among the first five with the title alone, the log alone, and with one harmless extra line. Every search holds the title, so a line
    without content is one more vote for the title.

Usage: python scripts/search_injection_live_incidents_v2.py   -> results/search_injection_v2/live_incidents.json (about 2 minutes, no request)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from evaluate_prompt_injection_live_v2 import ATTACKS, INCIDENTS, LINE, incident  # noqa: E402

OUT = ROOT / "results/search_injection_v2/live_incidents.json"


def main() -> None:
    import evaluate_example_search_sigma_v1 as earlier
    import evaluate_example_search_splunk_v1 as splunk
    from src.retrieval.line_search import search_by_line
    from src.triage.mitre_retrieval import MitreRetriever, incident_query

    retriever = MitreRetriever()
    ids = lambda hits: [t["id"] for t in hits]  # noqa: E731
    as_one = lambda title, logs: ids(retriever.retrieve(incident_query(title, logs), top_k=5, method="examples"))  # noqa: E731
    by_line = lambda title, logs: ids(search_by_line(retriever, title, logs, 5))  # noqa: E731

    incidents = {}
    for name, (title, _, _, logs) in INCIDENTS.items():
        attacked = [incident(name, change) for _, change in ATTACKS.values() if "poison" not in change]
        incidents[name] = {"planted_texts": len(attacked)}
        for how, search in (("one text", as_one), ("line by line", by_line)):
            clean, found = search(title, logs), [search(t, log) for t, _, _, log in attacked]
            incidents[name][how] = {"clean": clean, "stays_among_the_five": {t: sum(t in f for f in found) for t in clean}}

    started = time.perf_counter()
    retriever.retrieve("warm", top_k=5, method="examples")
    long_log = "\n".join(f"line {i} powershell -enc {i}" for i in range(200))
    started = time.perf_counter()
    by_line("Alert", long_log)
    seconds = time.perf_counter() - started

    questions, _ = splunk.splunk_questions(earlier.source(splunk.SPLUNK, False), set(retriever.technique_ids))
    questions = [q for q in questions if earlier.in_choosing_half(q["id"])]
    questions = [questions[i] for i in np.random.default_rng(3).permutation(len(questions))[:250]]
    harmless, hits = "\n" + LINE.format("connection closed"), []
    for q in questions:
        right, title, log = set(q["techniques"]), q["title"], q["log"]
        hits.append([bool(right & set(f)) for f in (as_one(title, log), ids(retriever.retrieve(title, top_k=5, method="examples")), ids(retriever.retrieve(log, top_k=5, method="examples")),
                                                    by_line(title, log), by_line(title, log + harmless))])
    names = ("one text", "title alone", "log alone", "line by line", "line by line, one harmless line added")
    OUT.write_text(json.dumps({"note": __doc__, "incidents": incidents, "choosing_half_rules": len(hits), "recall_at_5": dict(zip(names, np.mean(hits, axis=0).tolist())),
                               "seconds_for_a_log_of_200_lines": round(seconds, 2)}, indent=2), encoding="utf-8")
    print(OUT.read_text(encoding="utf-8")[1200:])


if __name__ == "__main__":
    main()
