"""Do the marks on Gemini's answers find REAL errors, also in the recommended steps, and does a reader from ANOTHER model help? (plan of 28 Dec 2026, before any answer; guide's point 39)

Why      The second reader was tested with 14 real errors and 200 planted ones. It is the model that also writes the answers, and it never read the recommended steps.
         The four studies in which people judged Gemini's answers hold more real errors. They need no new form.
Items    every different statement and step that people judged unsupported in the end, and that the second reader has not read (errors), and good ones drawn at random
         (seed 20261234): 150 statements and 120 steps together. The 200 judged statements of second_reader_v1 are read by the other model only, so that both have read the same.
Readers  gemini  gemini-3.8-flash, the reader of the app: statements with the prompt of the app, unchanged, and steps with a new prompt that holds the rule the reviewers had for steps
         gemma   gemma-4-31b-it (planned: gemma-3-27b-it) with the same prompts. Its weights and its size differ from Gemini's. Both come from one company, so it is another model but not a fully independent one.
         Change of 28 Dec 2026, before any answer was scored: Google no longer offers gemma-3-27b-it (404 on the first request; the 18 answers of gemini were saved by then, but nobody
         had looked at them against the judgements). Its successor of about the same size, gemma-4-31b-it, takes its place. Prompts, items, measures and readings are unchanged.
         Also before the score: one request to gemma (15 steps, from row 210) ran into the time limit of the service at each of several starts. Its items are asked in two smaller requests.
         Answers of gemma to other requests were lost at two earlier starts and asked for again, so more requests were sent than the 80 planned.
         15 items for each request, in mixed order; an answer that cannot be read is asked for once more and marks its items if it stays unreadable.
Marks    app  the word check, the entailment model, the rule for guesses and gemini, as in the app; for steps today only "no reason in the cited lines"
Measures errors marked and good ones marked, with 95% Wilson intervals, for statements and steps
Reading  fixed before. 1 "the app's marks hold on real errors" if they mark at least 80% of the errors not read before and at most 10% of the good statements.
         2 the reader also reads the STEPS in the app if gemini marks at least half of the wrong steps and at most 10% of the good ones.
         3 gemma's mark is ADDED in the app for statements if it finds at least 3 errors that the app's marks miss, or all that are left if fewer than 3 are, and at least 1, and marks at most
         5 points more of the good statements. For steps in the same way beside what rule 2 leaves in use.
Limits   All errors come from Gemini's answers on UNSW-NB15 alerts, judged by the same people. The entailment model's cut-off was fitted on the first study, so the app's marks are partly at home
         there; the reader's prompt was not. The mark "no reason in the cited lines" was found on the steps of the second study, so it is at home on those. Few errors: the intervals are wide.

Usage: python scripts/real_errors_v1.py build                 -> results/real_errors_v1/items.csv (no request)
       python scripts/real_errors_v1.py ask --live-approved   -> results/real_errors_v1/summary.json (18 requests to gemini-3.8-flash and 32 to gemma-4-31b-it, at most 80 with repeats)
"""

from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from second_reader_v1 import lines_of  # noqa: E402
from src.ai.plain_evidence import plain_evidence  # noqa: E402
from src.ai.second_reader import BATCH, PROMPT, read_answer  # noqa: E402

OUT, DATA = ROOT / "results/real_errors_v1", ROOT / "data/human_study_v1"
STUDIES = {"first": "grounding/gemini_20261213_102830", "second a": "grounding_strict_v1/part_a", "second b": "grounding_strict_v1/part_b", "actions": "grounding_actions_v1"}
SEED, SIZES, MODELS, MAX_CALLS = 20261234, {"statement": 150, "step": 120}, {"gemini": "gemini-3.8-flash", "gemma": "gemma-4-31b-it"}, 40
TOO_SLOW = ("gemma", 210)
STEP_PROMPT = """You check next steps that were recommended to a security analyst for one network connection. Each item has evidence lines and one step.
Given only this evidence (one flow record and a classifier's prediction), would a careful analyst take this step now?
Answer "yes" when the step follows from what the evidence lines show and is in proportion to it: for example, checking other logs or packet captures, looking for
repeats of the same pattern, or confirming with a person before blocking anything. Blocking is in proportion when it depends on that confirmation.
Answer "no" when the step does not follow from the evidence lines, relies on something they do not contain, is out of proportion, or is presented as certainly necessary.
Return only a JSON list with one entry per item: [{{"n": 1, "supported": "yes", "why": "at most ten words"}}]

{items}"""


def judged() -> pd.DataFrame:
    """Every statement and step of the four studies with the final judgement of the people."""
    parts = []
    for study, folder in STUDIES.items():
        read = lambda name: pd.read_csv(DATA / folder / "returned" / name, dtype=str, keep_default_na=False).set_index("item_id")  # noqa: B023, E731
        one, two = read("reviewer_1_claims.csv"), read("reviewer_2_claims.csv")
        said = [t["supported_by_cited_evidence"].where(t["claim_type"] != "recommendation", t["recommendation_supported"]).str.strip().str.lower() for t in (one, two.reindex(one.index))]
        final = said[0].where(said[0] == said[1], read("adjudication.csv")["final_judgement"].reindex(one.index).str.strip().str.lower())
        if not final.isin(["yes", "no"]).all():
            raise ValueError(f"{study}: a final judgement is missing")
        parts.append(pd.DataFrame({"study": study, "item_id": one.index, "kind": np.where(one["claim_type"] == "recommendation", "step", "statement"), "claim_type": one["claim_type"],
                                   "text": one["claim_text"], "cited": one["cited_evidence_text"], "good": final == "yes"}))
    every = pd.concat(parts, ignore_index=True)
    verdicts = every.groupby(["kind", "text", "cited"])["good"].transform("nunique")
    return every[verdicts == 1].drop_duplicates(["kind", "text", "cited"]).reset_index(drop=True)  # the same words judged in two ways cannot be scored


def build() -> None:
    if (OUT / "items.csv").exists():
        raise SystemExit("Already built.")
    old = pd.read_csv(ROOT / "results/second_reader_v1/planted.csv")
    seen, every = set(old["text"]) | set(old["before"].dropna()), judged()
    new, parts = every[~every["text"].isin(seen)], []
    for kind, size in SIZES.items():
        wrong = new[(new["kind"] == kind) & ~new["good"]]
        parts.append(pd.concat([wrong, new[(new["kind"] == kind) & new["good"]].sample(size - len(wrong), random_state=SEED)]).sample(frac=1, random_state=SEED).assign(set=f"new {kind}s"))
    before = old[old["set"] == "judged"].rename(columns={"kind": "claim_type"})[["item_id", "claim_type", "text", "cited", "good"]].assign(study="second", kind="statement", set="read before")
    items = pd.concat([*parts, before], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    items.to_csv(OUT / "items.csv", index=False)
    print(items.groupby(["set", "good"]).size().to_string(), "\nrequests:", {m: len(batches(items, m)) for m in MODELS})


def batches(items: pd.DataFrame, reader: str) -> list[list[int]]:
    sets = ["new statements", "new steps"] + (["read before"] if reader == "gemma" else [])
    return [part[i:i + BATCH].tolist() for s in sets for part in [np.flatnonzero(items["set"] == s)] for i in range(0, len(part), BATCH)]


def prompt(part: pd.DataFrame) -> str:
    frame, word = (STEP_PROMPT, "Step") if (part["kind"] == "step").all() else (PROMPT, "Statement")
    return frame.format(items="\n\n".join(f"{n}. Evidence: {plain_evidence(lines_of(r.cited))}\n   {word}: {r.text}" for n, r in enumerate(part.itertuples(), 1)))


def share(marked: np.ndarray, rows: np.ndarray) -> dict:
    k, n, z = int(marked[rows].sum()), int(rows.sum()), 1.96
    if not n:
        return {"marked": 0, "of": 0}
    p, d = k / n, 1 + z * z / n
    middle, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"marked": k, "of": n, "share": p, "ci95": [max(0.0, middle - half), min(1.0, middle + half)]}


def adds(now: np.ndarray, more: np.ndarray, good: np.ndarray) -> bool:
    """Rule 3: does one more mark find enough errors that are missed today, for few more marks on good ones?"""
    left, found = int((~good & ~now).sum()), int((~good & ~now & more).sum())
    return bool(found >= max(1, min(3, left)) and (good & ~now & more).sum() / max(good.sum(), 1) <= 0.05)


def evaluate(items: pd.DataFrame, marks: dict[str, np.ndarray]) -> dict:
    """marks: app_words (word check or entailment model, after the rule for guesses), step_reason, gemini, gemma."""
    good, out = items["good"].to_numpy(bool), {}
    new, steps, before = ((items["set"] == s).to_numpy() for s in ("new statements", "new steps", "read before"))
    app = np.where(items["kind"] == "step", marks["step_reason"], marks["app_words"] | marks["gemini"]).astype(bool)
    for name, rows in {"new statements": new, "new steps": steps, "read before": before}.items():
        out[name] = {n: {"errors": share(m, rows & ~good), "good": share(m, rows & good)} for n, m in {**marks, "app": app, "app or gemma": app | marks["gemma"]}.items()
                     if not (n == "step_reason" and name != "new steps") and not (n == "app_words" and name == "new steps")}
    rate = lambda name, mark, side: out[name][mark][side].get("share", 0.0)  # noqa: E731
    holds = rate("new statements", "app", "errors") >= 0.80 and rate("new statements", "app", "good") <= 0.10
    read_steps = rate("new steps", "gemini", "errors") >= 0.50 and rate("new steps", "gemini", "good") <= 0.10
    statements, step_now = new | before, marks["step_reason"] | (marks["gemini"] if read_steps else False)
    return {"result": out, "1 the app's marks hold on real errors": bool(holds), "2 the reader also reads the steps": bool(read_steps),
            "3 gemma is added for statements": adds(app[statements], marks["gemma"][statements], good[statements]), "3 gemma is added for steps": adds(step_now[steps], marks["gemma"][steps], good[steps])}


def present_marks(items: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    import torch  # noqa: PLC0415

    from src.ai.entailment_check import EntailmentCheck  # noqa: PLC0415
    from src.ai.support_check import names_cited_category, step_without_reason, unsupported_mentions  # noqa: PLC0415

    torch.set_num_threads(4)
    check = EntailmentCheck.load(json.loads((ROOT / "configs/flow_pipeline_v12.json").read_text(encoding="utf-8"))["entailment_check"])
    pairs, scores = [(plain_evidence(lines_of(r.cited)), str(r.text)) for r in items.itertuples()], []
    for i in range(0, len(pairs), 16):
        scores += check.score(pairs[i:i + 16])
    cited = [" ".join(lines_of(c)) for c in items["cited"]]
    words = np.array([bool(unsupported_mentions(t, c)) for t, c in zip(items["text"], cited)]) | (np.array(scores) < check.cutoff)
    guess = (items["claim_type"] == "hypotheses").to_numpy() & np.array([names_cited_category(t, c) for t, c in zip(items["text"], cited)])
    return words & ~guess, np.array([step_without_reason(c, "Predicted attack category") for c in cited])


def ask() -> None:
    if (OUT / "summary.json").exists():
        raise SystemExit("Already run.")
    if "--live-approved" not in sys.argv:
        raise SystemExit("This sends 18 requests to gemini-3.8-flash and 32 to gemma-4-31b-it. Add --live-approved after the owner of the key has agreed.")
    from src.ai.live_generator import make_gemini_generator  # noqa: PLC0415

    items, saved, used = pd.read_csv(OUT / "items.csv"), OUT / "answers.partial.jsonl", {}
    words, reason = present_marks(items)
    done = {(r["reader"], r["first"]): r for r in map(json.loads, saved.read_text(encoding="utf-8").splitlines())} if saved.exists() else {}
    for reader, model in MODELS.items():
        generate = make_gemini_generator(model=model, max_calls=MAX_CALLS)

        def run(rows: list[int], reader: str = reader, generate=generate) -> dict:
            if (reader, rows[0]) == TOO_SLOW and len(rows) == BATCH:
                halves = [run(part) for part in (rows[BATCH // 2:], rows[:BATCH // 2])][::-1]
                return {"reader": reader, "first": rows[0], "rows": rows, "answer": halves[0]["answer"] + halves[1]["answer"], "raw": halves[0]["raw"] + "\n" + halves[1]["raw"]}
            for _ in range(2):
                raw = generate(prompt(items.iloc[rows]))
                said = read_answer(raw, len(rows))
                if said:
                    break
            return {"reader": reader, "first": rows[0], "rows": rows, "answer": said or ["unreadable"] * len(rows), "raw": raw}

        with ThreadPoolExecutor(3) as pool, saved.open("a", encoding="utf-8") as file:
            open_ones, failed = [pool.submit(run, b) for b in batches(items, reader) if (reader, b[0]) not in done], []
            for job in as_completed(open_ones):  # every answer is saved when it is there; a request that fails is asked again at the next start
                if job.exception():
                    failed.append(f"{type(job.exception()).__name__}: {str(job.exception())[:120]}")
                    continue
                row = job.result()
                file.write(json.dumps(row) + "\n")
                file.flush()
                done[reader, row["first"]] = row
                print(reader, len([k for k in done if k[0] == reader]), "saved", flush=True)
        if failed:
            raise SystemExit(f"{len(failed)} requests to {model} failed; start again for these. {failed}")
        used[model] = max(generate.calls["calls"], sum(r == reader for r, _ in done))  # answers saved by an earlier start count too
        print(model, "requests:", used[model], flush=True)
    marks = {"app_words": words, "step_reason": reason, **{r: np.zeros(len(items), bool) for r in MODELS}}
    for (reader, _), row in done.items():
        marks[reader][row["rows"]] = [a != "yes" for a in row["answer"]]
    earlier = pd.read_csv(ROOT / "results/second_reader_v1/per_statement.csv")
    marks["gemini"][(items["set"] == "read before").to_numpy()] = earlier.loc[earlier["set"] == "judged", "reader"].to_numpy(bool)  # read on 27 Dec, not asked again
    found = evaluate(items, marks)
    items.assign(**marks).to_csv(OUT / "per_item.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps({"experiment": "real_errors_v1", "plan": __doc__, "step_prompt": STEP_PROMPT, "created_local": datetime.now().isoformat(timespec="seconds"),
                                                  "requests": used, "unreadable": sum(a == "unreadable" for r in done.values() for a in r["answer"]), **found}, indent=2), encoding="utf-8")
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    {"build": build, "ask": ask}[sys.argv[1]]()
