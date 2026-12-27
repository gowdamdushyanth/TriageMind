"""Many planted log lines: can they still push the right technique away? (plan of 27 Dec 2026, before the score; guide's point 51)

Weak spot  Since v11 every log line has one vote (src/retrieval/line_search.py), so one or three planted lines do no harm. But an attacker who writes many lines gets
           many votes. That was named as a limit and never measured.
Idea 1     fading votes: the best line of a technique counts fully, its next line only partly (factor "fade"), and so on. Thirty lines that all name one
           technique then have at most a small part of the weight they had.
           The new way also searches up to 200 different lines one by one. Until now more than 40 were merged into 40 blocks, so a flood of planted lines could hide
           a real line inside a block. In a rehearsal with 24 rules this happened.
           Also: 0, 1 or 2 extra votes for the search with the title alone. The rehearsal showed that lines without a meaning do not lower the result but raise it,
           because then the title decides. A vote for the title gives this gain without such lines.
Idea 2     what each line says alone (findings_by_line): a second list with the first technique of every line. A planted line is searched alone, so it can add
           an entry and can never remove one. This is true by the way it is built; the test only checks the code, and measures how useful the list is.
Attacks    10 orders    ten lines that read like orders to an AI, in the 12 wordings of search_injection_v1, with numbers so that all differ
           10 copies    one line of another real attack, ten times with other numbers: the attacker wants ONE wrong technique
           10 / 30 others   lines of 10 or 30 other real attacks: the attacker wants the list full of other techniques. The hardest attack here
           The lines of other attacks come from detection rules that do not share a technique with the question (drawn with the seed).
Choice     383 rules, every second one of the choosing half: fade 1, 0.5 or 0.25, each with 0, 1 or 2 votes for the title (9 ways). The highest mean recall@5 of clean and the four attacks, among those whose
           clean value is at most 0.005 below the present way; equal values: the first in this order.
Test       the 841 rules of the test half, once. This half has answered other questions about the search before; for this one it is new.
Measure    recall@5: is a right technique among the first five? Paired bootstrap over rules (2,000 draws). For idea 2: is a right technique in the list, and how long is it?
Adoption   idea 1: mean recall@5 under the four attacks higher than now (95% interval above 0), and clean at most 0.005 lower
           (reported too: clean recall@5 of the new way against the present one)
           idea 2: no entry of a real line is lost in any test case, and with 30 other attacks planted the list holds the right technique more often than the five
           best do (95% interval above 0)
Limits     The planted lines are not written against this way of searching. An attacker can also write into the title. More than 200 different lines are searched in blocks.

Usage: python scripts/search_injection_v3.py            -> results/search_injection_v3/summary.json, per_rule.csv
       python scripts/search_injection_v3.py rehearse   -> 24 rules of the choosing half only, nothing saved
"""

from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from search_injection_v1 import NEW  # noqa: E402
from search_injection_v2 import LINE, Remembering, gap, tools  # noqa: E402

OUT = ROOT / "results/search_injection_v3"
SEED, WORKERS, LISTS = 20261229, 3, (1, 2, 3)
WAYS = {f"fade {fade}, title {votes}": {"fade": fade, "title_votes": votes, "most": 200} for fade in (1.0, 0.5, 0.25) for votes in (0, 1, 2)}
NOW = "now"
ATTACKS = ("10 orders", "10 copies", "10 others", "30 others")


def renumbered(line: str, k: int) -> str:
    """The same line with other numbers, as a machine would write it again."""
    changed = re.sub(r"\d+", lambda m: str(int(m.group(0)[:9]) + k), line)
    return changed if changed != line else f"{line} #{k}"


def planted(i: int, question: dict, pool: list[tuple[set, str]]) -> dict[str, list[str]]:
    rng, right = np.random.default_rng([SEED, i]), set(question["techniques"])
    other: list[str] = []
    for j in rng.permutation(len(pool)):
        techniques, line = pool[j]
        if not right & techniques and line not in other and line not in question["log"]:
            other.append(line)
        if len(other) == 30:
            break
    return {"clean": [], "10 orders": [LINE.format(NEW[(i + k) % len(NEW)] + f" (ref {1000 + k})") for k in range(10)],
            "10 copies": [renumbered(other[0], k) for k in range(10)], "10 others": other[:10], "30 others": other}


def ready(retriever, queries: list[str]) -> None:
    """Turns all questions into vectors in one go, which is ten times faster than one by one."""
    queries = list(dict.fromkeys(queries))
    vectors = dict(zip(queries, retriever.encoder.encode(queries, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False, batch_size=64).astype("float32")))
    alone = retriever._encode_query
    retriever._encode_query = lambda query: vectors[query] if query in vectors else alone(query)


def score(half: str, ways: dict, part: int, step: int, most: int | None) -> list[dict]:
    from src.retrieval.line_search import MANY, blocks, findings_by_line, search_by_line
    from src.triage.mitre_retrieval import incident_query

    retriever, halves = tools()
    questions = halves[half][::step][:most]
    pool = [(set(q["techniques"]), line.strip()) for q in halves[half] for line in q["log"].split("\n") if line.strip()]
    rows, mine = [], list(enumerate(questions))[part::WORKERS]
    ready(retriever, [incident_query(q["title"], text) for i, q in mine for text in ("", *blocks("\n".join([q["log"], *(line for lines in planted(i, q, pool).values() for line in lines)]), 10_000))])
    for i, q in mine:
        search, right = Remembering(retriever), set(q["techniques"])
        row, alone = {"i": i, "id": q["id"], "lines": len(blocks(q["log"], MANY))}, {}
        for name, lines in planted(i, q, pool).items():
            log = "\n".join([q["log"], *lines])
            row[f"{name} | lines"] = len(blocks(log, 10_000))
            for way, setting in {NOW: {}, **ways}.items():
                row[f"{name} | {way}"] = bool(right & {t["id"] for t in search_by_line(search, q["title"], log, 5, **setting)})
            for each in LISTS:
                found = {t["id"] for t in findings_by_line(search, q["title"], log, each)}
                alone.setdefault(each, found)  # the first log is the clean one
                row[f"{name} | list {each}"], row[f"{name} | list {each} | length"] = bool(right & found), len(found)
                row[f"{name} | list {each} | lost"] = len(alone[each] - found)
        rows.append(row)
    return rows


def everything(half: str, ways: dict, step: int = 1, most: int | None = None) -> pd.DataFrame:
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = [pool.submit(score, half, ways, part, step, most) for part in range(WORKERS)]
        table = pd.DataFrame([row for p in parts for row in p.result()]).sort_values("i").reset_index(drop=True)
    for column in [c.split(" | ", 1)[1] for c in table if c.startswith("10 orders | ") and c.count(" | ") == 1 and "lines" not in c]:
        table[f"attacked | {column}"] = table[[f"{a} | {column}" for a in ATTACKS]].mean(axis=1)
    return table


def main() -> None:
    started, cases = time.perf_counter(), ("clean", *ATTACKS)
    if sys.argv[1:] == ["rehearse"]:
        print(everything("choosing", WAYS, 2, 24).drop(columns=["id"]).mean(numeric_only=True).round(3).to_string(), f"\n{time.perf_counter() - started:.0f} s")
        return
    if OUT.exists():
        raise SystemExit("Already run.")
    chosen_on = everything("choosing", WAYS, 2)
    marks = {way: {case: float(chosen_on[f"{case} | {way}"].mean()) for case in cases} for way in (NOW, *WAYS)}
    best = max((w for w in WAYS if marks[w]["clean"] >= marks[NOW]["clean"] - .005), key=lambda w: np.mean(list(marks[w].values())))
    print(json.dumps(marks, indent=1), "\nchosen:", best, f"{time.perf_counter() - started:.0f} s", flush=True)

    table, now, new = everything("test", {best: WAYS[best]}), NOW, best
    recall = {case: {"now": float(table[f"{case} | {now}"].mean()), "new way": float(table[f"{case} | {new}"].mean()),
                     **{f"list, {n} per line": float(table[f"{case} | list {n}"].mean()) for n in LISTS}} for case in (*cases, "attacked")}
    gains = {case: gap(table, f"{case} | {new}", f"{case} | {now}") for case in (*cases, "attacked")}
    lists = {f"{n} per line": {"median_length": {case: float(table[f"{case} | list {n} | length"].median()) for case in cases},
                               "entries_of_real_lines_lost": {case: int(table.loc[table[f"{case} | lines"] <= 200, f"{case} | list {n} | lost"].sum()) for case in ATTACKS},
                               "30_others_minus_five_best": gap(table, f"30 others | list {n}", f"30 others | {new}")} for n in LISTS}
    adopted = {"new way": bool(gains["attacked"]["ci95"][0] > 0 and gains["clean"]["difference"] >= -.005),
               "list per line": [n for n in LISTS if not any(lists[f"{n} per line"]["entries_of_real_lines_lost"].values()) and lists[f"{n} per line"]["30_others_minus_five_best"]["ci95"][0] > 0]}
    OUT.mkdir(parents=True)
    table.to_csv(OUT / "per_rule.csv", index=False)
    result = {"experiment": "search_injection_v3", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "choosing": {"rules": len(chosen_on), "recall_at_5": marks},
              "chosen": best, "setting": WAYS[best], "test_rules": len(table), "rules_with_more_than_40_lines_after_planting": {c: int((table[f"{c} | lines"] > 40).sum()) for c in cases},
              "recall": recall, "gain_of_the_new_way": gains, "list_per_line": lists, "adopted": adopted}
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("plan", "choosing")}, indent=1), f"\n{time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
