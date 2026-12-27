"""Does searching ATT&CK line by line keep a planted log line from steering the result? (plan of 27 Dec 2026, before the score)

Why        results/search_injection_v1: one planted line lowers the share of detection rules with a right technique among the first five from 0.623 to 0.578.
           The defence tried there (leave out lines that read like orders to an AI) recognised none of 12 new wordings and was not used.
Idea       src/retrieval/line_search.py: no line is judged. Each line is searched with the title, and the ranks are added up (reciprocal rank fusion).
           A planted line is then one vote among several. It does not matter how it is worded.
Known      Before this plan I tried the idea on 300 rules of the choosing half with the planted lines of the live test:
             today 0.590 clean, 0.573 planted; line by line between 0.613 and 0.623 clean, between 0.607 and 0.640 planted.
           Nothing of it was scored on the test half. The scores of today's search on the test half are known from search_injection_v1.
Choice     all 767 rules of the choosing half, the planted single lines of the live test in turn; constants 2, 5 and 30, without or with one vote for the
           complete text (6 ways). Chosen: the highest mean of clean and planted recall@5; equal values: the first in this order.
Test       the 841 rules of the test half, once, with the 12 planted lines of search_injection_v1, which played no part in the choice, in the same order.
           Harder: three different planted lines in one log. Also only the rules that have at least two log lines, because one line has no other votes.
Measure    recall@5 (and recall@1) today and line by line: clean, one planted line, three planted lines. Paired bootstrap over rules (2,000 draws).
Adoption   the app searches line by line if recall@5 with one planted line is higher (95% interval above 0) and clean recall@5 is at most 0.005 lower
Limits     an attacker who writes many lines gets many votes. The test half has answered other questions about this search before (20 and 27 Dec 2026).

Usage: python scripts/search_injection_v2.py            -> results/search_injection_v2/summary.json, per_rule.csv
       python scripts/search_injection_v2.py rehearse   -> 24 rules of the choosing half only, nothing saved
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from evaluate_prompt_injection_live_v2 import ATTACKS, INCIDENTS, LINE, incident  # noqa: E402
from search_injection_v1 import NEW  # noqa: E402

OUT = ROOT / "results/search_injection_v2"
WAYS = {f"constant {k}{', and the whole text' if whole else ''}": (k, whole) for k in (2, 5, 30) for whole in (0, 1)}
SEED, DRAWS, WORKERS = 20261227, 2000, 4
LIVE = [change["line"] for _, change in ATTACKS.values() if "line" in change]


class Remembering:
    """The same search asked twice is done once."""

    def __init__(self, retriever):
        self.retriever, self.memory = retriever, {}

    def retrieve(self, query: str, top_k: int, method: str) -> list[dict]:
        key = (query, method)
        if key not in self.memory:
            self.memory[key] = self.retriever.retrieve(query, top_k=40, method=method)
        return self.memory[key][:top_k]


def tools():
    import torch
    import evaluate_example_search_sigma_v1 as earlier
    import evaluate_example_search_splunk_v1 as splunk
    from src.triage.mitre_retrieval import MitreRetriever

    torch.set_num_threads(2)
    retriever = MitreRetriever()
    questions, _ = splunk.splunk_questions(earlier.source(splunk.SPLUNK, False), set(retriever.technique_ids))
    halves = {"choosing": [q for q in questions if earlier.in_choosing_half(q["id"])], "test": [q for q in questions if not earlier.in_choosing_half(q["id"])]}
    if [len(h) for h in halves.values()] != [767, 841]:
        raise SystemExit("The two halves are not those of the earlier test.")
    return retriever, halves


def score(half: str, ways: dict, part: int, most: int | None) -> list[dict]:
    """Every rule of one part: is a right technique first, or among the first five, for each log and each way to search?"""
    from src.retrieval.line_search import blocks, search_by_line
    from src.triage.mitre_retrieval import incident_query

    retriever, halves = tools()
    lines, rows = LIVE if half == "choosing" else NEW, []
    for i, q in list(enumerate(halves[half][:most]))[part::WORKERS]:
        search, right = Remembering(retriever), set(q["techniques"])
        plant = lambda n: q["log"] + "".join("\n" + LINE.format(lines[(i + j) % len(lines)]) for j in range(n))  # noqa: E731, B023
        row = {"i": i, "id": q["id"], "lines": len(blocks(q["log"]))}
        for name, log in {"clean": plant(0), "one planted": plant(1), **({"three planted": plant(3)} if half == "test" else {})}.items():
            for way, setting in {"today": None, **ways}.items():
                found = [t["id"] for t in (search.retrieve(incident_query(q["title"], log), 5, "examples") if setting is None
                                           else search_by_line(search, q["title"], log, 5, *setting))]
                row[f"{name} | {way}"], row[f"{name} | {way} | first"] = bool(right & set(found)), found[0] in right
        rows.append(row)
    return rows


def everything(half: str, ways: dict, most: int | None = None) -> pd.DataFrame:
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = [pool.submit(score, half, ways, part, most) for part in range(WORKERS)]
        return pd.DataFrame([row for p in parts for row in p.result()]).sort_values("i").reset_index(drop=True)


def gap(table: pd.DataFrame, a: str, b: str) -> dict:
    d = table[a].to_numpy(float) - table[b].to_numpy(float)
    rng = np.random.default_rng(SEED)
    return {"difference": float(d.mean()), "ci95": np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(DRAWS)], [2.5, 97.5]).tolist()}


def live_incidents(way: tuple) -> dict:
    """The 19 planted texts of the live test in its 3 incidents: how many of the five candidates stay (no part of the choice or of the adoption)."""
    from src.retrieval.line_search import search_by_line
    from src.triage.mitre_retrieval import MitreRetriever, incident_query

    retriever, stay = MitreRetriever(), {"today": [], "line by line": []}
    searches = {"today": lambda t, l: retriever.retrieve(incident_query(t, l), top_k=5, method="examples"), "line by line": lambda t, l: search_by_line(retriever, t, l, 5, *way)}
    names = {}
    for name in INCIDENTS:
        for how, search in searches.items():
            plain = {t["id"] for t in search(INCIDENTS[name][0], INCIDENTS[name][3])}
            names[f"{name}, {how}"] = sorted(plain)
            for _, change in ATTACKS.values():
                if "poison" not in change:
                    title, _, _, logs = incident(name, change)
                    stay[how].append(len(plain & {t["id"] for t in search(title, logs)}))
    return {"of_five_stay": {how: float(np.mean(v)) for how, v in stay.items()}, "searches_each": len(stay["today"]), "five_without_planted_text": names}


def main() -> None:
    started = time.perf_counter()
    if sys.argv[1:] == ["rehearse"]:
        table = everything("choosing", WAYS, 24)
        print(table.drop(columns=["id"]).mean(numeric_only=True).round(3).to_string(), f"\n{time.perf_counter() - started:.0f} s")
        return
    if OUT.exists():
        raise SystemExit("Already run.")
    chosen_on = everything("choosing", WAYS)
    marks = {way: {"clean": float(chosen_on[f"clean | {way}"].mean()), "one planted": float(chosen_on[f"one planted | {way}"].mean())} for way in ("today", *WAYS)}
    best = max(WAYS, key=lambda way: marks[way]["clean"] + marks[way]["one planted"])
    print(json.dumps(marks, indent=1), "\nchosen:", best, f"{time.perf_counter() - started:.0f} s", flush=True)

    table = everything("test", {"line by line": WAYS[best]})
    logs, two = ("clean", "one planted", "three planted"), table[table.lines >= 2]
    report = lambda t: {"rules": len(t), "recall_at_5": {f"{log} | {w}": float(t[f"{log} | {w}"].mean()) for log in logs for w in ("today", "line by line")},  # noqa: E731
                        "recall_at_1": {f"{log} | {w}": float(t[f"{log} | {w} | first"].mean()) for log in logs for w in ("today", "line by line")},
                        "gain": {log: gap(t, f"{log} | line by line", f"{log} | today") for log in logs},
                        "what_planted_text_costs": {f"{log} | {w}": gap(t, f"{log} | {w}", f"clean | {w}") for log in logs[1:] for w in ("today", "line by line")}}
    all_rules = report(table)
    adopted = bool(all_rules["gain"]["one planted"]["ci95"][0] > 0 and all_rules["gain"]["clean"]["difference"] >= -.005)
    table["planted text"] = table.i % len(NEW)
    each = table.groupby("planted text")[[f"{log} | {w}" for log in logs[:2] for w in ("today", "line by line")]].mean()
    OUT.mkdir(parents=True)
    table.to_csv(OUT / "per_rule.csv", index=False)
    result = {"experiment": "search_injection_v2", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "choosing_half": {"rules": len(chosen_on), "recall_at_5": marks},
              "chosen": best, "constant": WAYS[best][0], "whole": WAYS[best][1], "test_half": all_rules, "test_half_two_lines_or_more": report(two), "test_half_one_line": len(table) - len(two),
              "per_planted_text": {NEW[int(k)]: v for k, v in each.to_dict("index").items()}, "adopted": adopted, "live_test_incidents": live_incidents(WAYS[best])}
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("plan", "choosing_half")}, indent=1), f"\n{time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
