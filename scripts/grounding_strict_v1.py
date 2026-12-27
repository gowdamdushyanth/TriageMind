"""Second grounding study: strict evidence rules, the app's current pipeline and citation completion.

PLAN, written on 26 Dec 2026 and committed before the first answer of this run existed.
Why     In the first study (13 Dec 2026, 1,133 statements) people judged 20 statements unsupported. Most of them named the
        predicted category, the duration, the protocol or the service without citing the line that gives it; three misread the
        connection state INT; a few stated a guess as a fact.
Changes 1. STRICT_EVIDENCE_RULES in both prompts (src/ai/prompt_builder_v2.py, written 20 Dec 2026).
        2. The app's current pipeline (flow_pipeline_v6) writes the evidence cards and chooses the RAG candidates.
        3. Citation completion (src/ai/citation_completion.py, written 26 Dec 2026): after the answer, a rule adds existing
           evidence lines that a statement names but does not cite. It never changes the text of a statement.
Data    60 other flows, a fixed random choice from the severity test of 150 alerts. None was in the first grounding study.
        One Gemini answer per flow and condition (RAG, LLM-only): 120 answers from gemini-3.8-flash.
Forms   Every statement is one item, with the lines the model cited. If completion adds lines to a statement, a second item
        shows the same statement with the completed lines. All items are shuffled together; a page never says which condition
        wrote a statement, or that some citations were completed. The 60 flows are split at random into part A and part B
        (30 flows each), so the work can be handed in as two halves. Two reviewers judge every item alone; a third person
        judges the items on which they differ.
Measures (people's final answers; 95% intervals from 10,000 bootstrap samples of flows)
        1. Grounded Claim Rate and Unsupported Action Rate of each condition, with the citations the model wrote.
        2. RAG minus LLM-only, paired by flow.
        3. RAG here against RAG in the first study. The flows, the prompts and the pipeline all differ, so this difference is
           described and is not credited to one of the changes.
        4. Citation completion, over the statements it changed: how many turn from unsupported to supported, and how many turn
           from supported to unsupported. The app adopts completion only if more statements are repaired than broken and the
           Grounded Claim Rate of RAG is not lower with it.
        Without people: Fabricated-ID rate, verifier results, and the share of statements with a mention that the cited lines
        lack (src/ai/support_check.py), before and after completion.
If only part A comes back, part A alone is analysed, and the report says so. The result is reported whatever it shows.

Usage   python scripts/grounding_strict_v1.py forms RUN                  after the Gemini run: machine measures and the pages
        python scripts/grounding_strict_v1.py receive PART FILE SLOT     check a returned file and put it in place (3 = third person)
        python scripts/grounding_strict_v1.py third PART                 page with the disagreements for the third person
        python scripts/grounding_strict_v1.py check                      which parts are complete
        python scripts/grounding_strict_v1.py evaluate RUN               once, after the reviewers and the third person
        PART is part_a or part_b.
"""

from __future__ import annotations

import csv
import json
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import build_grounding_forms_v1 as pages  # noqa: E402
from src.ai.citation_completion import complete_citations  # noqa: E402
from src.ai.support_check import unsupported_mentions  # noqa: E402
from src.evaluation.flow_studies import read_csv  # noqa: E402
from src.evaluation.grounding_metrics import _decode, blinded_claim_forms, claim_rows  # noqa: E402

RUNS, STUDY = ROOT / "results/generation_evaluation_v1", ROOT / "data/human_study_v1/grounding_strict_v1"
OUT = ROOT / "results/human_study_v1/grounding_strict_v1"
CONDITIONS, PARTS, SEED = ("rag", "llm_only"), ("part_a", "part_b"), 20261226
GUIDE = ROOT / "data/human_study_v1/grounding/gemini_20261213_102830"


def statements(run: Path) -> tuple[dict[str, list[dict]], dict]:
    """Rows of the four kinds of item (each condition as written, and its statements with completed citations) and the evidence."""
    rows, evidence = {}, {}
    for condition in CONDITIONS:
        records = [json.loads(line) for line in (run / f"generations_{condition}.jsonl").open(encoding="utf-8")]
        completed = []
        for record in records:
            lines = {e["ref"]: e["text"] for e in record["evidence"]["flow_evidence_card"]}
            lines |= {c["evidence_ref"]: f"{c['technique_id']} {c['name']}" for c in record.get("mitre_candidates", [])}
            evidence[(record["flow_id"], condition)] = evidence[(record["flow_id"], f"{condition}_completed")] = lines
            answer = _decode((record.get("generation") or {}).get("response_text"))
            text = json.dumps(complete_citations(answer, lines)[0]) if answer else None
            completed.append({**record, "generation": {**(record.get("generation") or {}), "response_text": text}})
        rows[condition], after = claim_rows(records, condition), claim_rows(completed, condition)
        same = ("generation_id", "claim_type", "claim_index", "claim_text")
        if [[r[k] for k in same] for r in rows[condition]] != [[r[k] for k in same] for r in after]:
            raise SystemExit("Completion changed more than the citations.")
        rows[f"{condition}_completed"] = [new for old, new in zip(rows[condition], after) if old["cited_refs"] != new["cited_refs"]]
    return rows, evidence


def machine_measures(run: Path, rows: dict[str, list[dict]], evidence: dict) -> dict:
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    cited = lambda r, c: "\n".join(evidence[(r["case_id"], c)].get(ref, "") for ref in r["cited_refs"].split("|"))  # noqa: E731
    out = {}
    for condition in CONDITIONS:
        key = lambda r: (r["generation_id"], r["claim_type"], r["claim_index"])  # noqa: E731
        new = {key(r): r for r in rows[f"{condition}_completed"]}
        before = [bool(unsupported_mentions(r["claim_text"], cited(r, condition))) for r in rows[condition]]
        after = [bool(unsupported_mentions(r["claim_text"], cited(new.get(key(r), r), condition))) for r in rows[condition]]
        out[condition] = {"statements": len(before), "completed_statements": len(new), "with_missing_mention_before": sum(before),
                          "with_missing_mention_after": sum(after), **{k: summary["conditions"][condition][k] for k in
                                                                       ("fabricated_id", "verifier_status_counts", "answers")}}
    return out


def forms(run_name: str) -> None:
    run = RUNS / run_name
    if STUDY.exists():
        raise SystemExit(f"{STUDY} already exists; nothing was changed.")
    if not (run / "summary.json").exists():
        raise SystemExit("The Gemini run is not finished yet.")
    rows, evidence = statements(run)
    items, key = blinded_claim_forms(rows, evidence, seed=SEED)
    flows = sorted({row["case_id"] for row in items})
    first_half = set(random.Random(SEED).sample(flows, len(flows) // 2))
    for part in PARTS:
        folder = STUDY / part
        folder.mkdir(parents=True)
        mine = [row for row in items if (row["case_id"] in first_half) == (part == "part_a")]
        for name in ("REVIEWER_GUIDE_GROUNDING.md", "TECHNIQUE_DEFINITIONS.md"):
            shutil.copyfile(GUIDE / name, folder / name)
        for slot in (1, 2):
            with (folder / f"reviewer_{slot}_claims.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=pages.REVIEWER_FIELDS)
                writer.writeheader()
                writer.writerows(mine)
            pages.write_page(folder, f"grounding2_{part}_reviewer_{slot}.html", title=f"Second grounding review, {part[-1].upper()}: reviewer {slot}",
                             items=mine, header=pages.REVIEWER_FIELDS, filename=f"grounding2_{part}_reviewer_{slot}.csv",
                             storage_key=f"triagemind-{STUDY.name}-{part}-{slot}")
        with (folder / "adjudication.csv").open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(pages.ADJUDICATION_FIELDS)
    pd.DataFrame(key).to_csv(STUDY / "PRIVATE_conditions.csv", index=False)
    measures = {"run": run_name, "created_local": datetime.now().isoformat(timespec="seconds"), "items": len(items),
                "items_by_kind": {k: len(v) for k, v in rows.items()}, "without_people": machine_measures(run, rows, evidence)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "machine_measures.json").write_text(json.dumps(measures, indent=2), encoding="utf-8")
    print(json.dumps(measures, indent=1))


def receive(part: str, source: str, slot: str) -> None:
    pages.receive(STUDY / part, Path(source), int(slot))


def third(part: str) -> None:
    folder = STUDY / part
    items = pages.disagreements(folder)
    if not items:
        raise SystemExit("The two reviewers agree on every statement of this part.")
    pages.write_page(folder, f"grounding2_{part}_third_person.html", title=f"Second grounding review, {part[-1].upper()}: third reviewer", items=items,
                     header=pages.ADJUDICATION_FIELDS, filename=f"grounding2_{part}_third_person.csv", storage_key=f"triagemind-{STUDY.name}-{part}-3")


def labelled(part: str) -> pd.DataFrame | None:
    """People's final answers of one part, or None if the part is not complete."""
    folder, frames = STUDY / part, []
    for slot in (1, 2):
        rows = read_csv(folder / f"reviewer_{slot}_claims.csv")
        answers = {r["item_id"]: r[pages.judgement_column(r)].strip().lower() for r in rows}
        if any(a not in pages.YES_NO for a in answers.values()):
            print(f"{part}: reviewer {slot} is not complete")
            return None
        frames.append(answers)
    final = {r["item_id"]: r["final_judgement"].strip().lower() for r in read_csv(folder / "adjudication.csv")}
    frame = pd.DataFrame([{"item_id": r["item_id"], "case_id": r["case_id"], "claim_type": r["claim_type"], "one": frames[0][r["item_id"]],
                           "two": frames[1][r["item_id"]]} for r in rows])
    frame["final"] = [a if a == b else final.get(i) for i, a, b in zip(frame.item_id, frame.one, frame.two)]
    if not frame["final"].isin(pages.YES_NO).all():
        print(f"{part}: {(~frame['final'].isin(pages.YES_NO)).sum()} statements wait for the third person")
        return None
    return frame.merge(pd.read_csv(STUDY / "PRIVATE_conditions.csv"), on="item_id", validate="one_to_one")


def check() -> dict[str, pd.DataFrame]:
    found = {part: frame for part in PARTS if (frame := labelled(part)) is not None}
    print("complete parts:", ", ".join(found) or "none")
    return found


def with_completion(frame: pd.DataFrame, condition: str) -> pd.DataFrame:
    """The condition's statements with ``right`` (as written) and ``right_completed`` (the completed item where there is one)."""
    key = ["generation_id", "claim_type", "claim_index"]
    base, new = frame[frame.condition == condition], frame[frame.condition == f"{condition}_completed"]
    base = base.assign(right=base.final == "yes").merge(new.assign(new=new.final == "yes")[[*key, "new"]], on=key, how="left", validate="one_to_one")
    return base.assign(changed=base.new.notna(), right_completed=np.where(base.new.isna(), base.right, base.new).astype(bool),
                       action=base.claim_type == "recommendation")


def flow_totals(frame: pd.DataFrame, column: str, action: bool, flows: list[str]) -> np.ndarray:
    part = frame[frame.action == action].groupby("case_id")[column].agg(["sum", "count"]).reindex(flows, fill_value=0)
    return part.to_numpy(float)


def evaluate(run_name: str) -> None:
    from sklearn.metrics import cohen_kappa_score

    if (OUT / "summary.json").exists():
        raise SystemExit("Already evaluated: the plan allows one evaluation.")
    parts = check()
    if not parts:
        raise SystemExit("No part is complete.")
    if json.loads((OUT / "machine_measures.json").read_text(encoding="utf-8"))["run"] != run_name:
        raise SystemExit("The forms were made from another run.")
    frame = pd.concat(parts.values(), ignore_index=True)
    flows, rng = sorted(frame.case_id.unique()), np.random.default_rng(SEED)
    draws = rng.integers(0, len(flows), (10_000, len(flows)))
    data = {c: with_completion(frame, c) for c in CONDITIONS}

    def share(totals: np.ndarray) -> tuple[float, np.ndarray]:
        picked = totals[draws].sum(axis=1)
        return float(totals[:, 0].sum() / totals[:, 1].sum()), picked[:, 0] / picked[:, 1]

    def shown(value: float, spread: np.ndarray) -> dict:
        return {"value": value, "ci95": np.percentile(spread, [2.5, 97.5]).tolist()}

    results, spreads = {}, {}
    for c in CONDITIONS:
        for name, column in ((c, "right"), (f"{c}_completed", "right_completed")):
            claim, action = (share(flow_totals(data[c], column, a, flows)) for a in (False, True))
            spreads[name] = claim, action
            results[name] = {"claims": int((~data[c].action).sum()), "recommendations": int(data[c].action.sum()),
                             "grounded_claim_rate": shown(*claim), "unsupported_action_rate": shown(1 - action[0], 1 - action[1])}
    difference = lambda a, b, i, sign=1: shown(sign * (spreads[a][i][0] - spreads[b][i][0]), sign * (spreads[a][i][1] - spreads[b][i][1]))  # noqa: E731
    from evaluate_support_check_v1 import labelled as first_study

    first = first_study()
    first = first[first.condition == "rag"]
    first_flows = sorted(first.case_id.unique())
    before = flow_totals(first, "supported", False, first_flows)
    old = before[rng.integers(0, len(first_flows), (10_000, len(first_flows)))].sum(axis=1)
    old_value, now = float(before[:, 0].sum() / before[:, 1].sum()), spreads["rag"][0]
    effect = {c: {"changed": int(d.changed.sum()), "repaired": int((d.changed & ~d.right & d.right_completed).sum()),
                  "broken": int((d.changed & d.right & ~d.right_completed).sum()), "still_unsupported": int((d.changed & ~d.right & ~d.right_completed).sum())}
              for c, d in data.items()}
    adopt = effect["rag"]["repaired"] > effect["rag"]["broken"] and results["rag_completed"]["grounded_claim_rate"]["value"] >= results["rag"]["grounded_claim_rate"]["value"]
    summary = {"experiment": "grounding_strict_v1", "plan": __doc__, "run": run_name, "created_local": datetime.now().isoformat(timespec="seconds"),
               "parts": list(parts), "flows": len(flows), "items": len(frame), "agreement": float((frame.one == frame.two).mean()),
               "cohen_kappa": float(cohen_kappa_score(frame.one, frame.two)), "decided_by_third_person": int((frame.one != frame.two).sum()),
               "results": results, "rag_minus_llm_only": {"grounded_claim_rate": difference("rag", "llm_only", 0),
                                                          "unsupported_action_rate": difference("rag", "llm_only", 1, -1)},
               "rag_now_minus_first_study": {"first_study": old_value, "difference": shown(now[0] - old_value, now[1] - old[:, 0] / old[:, 1]),
                                             "note": "other flows, prompts and pipeline: described, not credited to one change"},
               "citation_completion": effect, "completion_adopted_by_the_rule": bool(adopt)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1))


if __name__ == "__main__":
    commands = {"forms": forms, "receive": receive, "third": third, "evaluate": evaluate, "check": check}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    commands[sys.argv[1]](*sys.argv[2:])
