"""Third grounding study: does a rule for recommended steps lower the share of unsupported steps?

PLAN, written on 27 Dec 2026 and committed before the first answer of this run existed.
Why     In the second study (grounding_strict_v1) people rejected 9 of the 115 steps that Gemini recommended with RAG (7.8%). In both
        studies together, all 20 rejected steps cited no line that gives a reason to act, and none of the 270 steps with such a
        line was rejected.
Change  REASONED_ACTION_RULES (src/ai/prompt_builder_v2.py) are added after the strict evidence rules: say the reason of a step, cite
        the line that gives it, and leave out a step without a reason. Nothing else changes: the same 60 alerts, the same pipeline
        (flow_pipeline_v6), the same evidence and candidates, the same model (gemini-3.8-flash). RAG only, one answer per alert: 60.
Forms   One page with all recommended steps of the new answers and all RAG steps of the second study, shuffled together. The page does
        not say that there are two groups. The old steps are judged again, because the strictness of the reviewers changed between the
        first two studies; both groups must be judged in the same sitting to be comparable. Two reviewers judge every step alone; a third
        person judges the steps on which they differ. The earlier answers are not used and stay as they are.
Measure 1. Unsupported Action Rate (UAR) of the new and the old steps, and new minus old: 95% interval from 10,000 bootstrap samples of
           alerts, the same alerts for both.
        2. Steps per answer and answers without a step: a prompt must not look better only because it recommends nothing.
        3. How often a reviewer gives an old step the same answer as in the second study.
        Without people, over both runs: verifier results, technique IDs outside the candidates, steps without a reason line, and the
        share of the other statements marked by the word check (support_check) and by the entailment check (entailment_check).
Reading "lower": the whole interval of new minus old is below 0. "lower in this sample, not shown in general": the difference is below 0
        and the interval includes 0. Otherwise "not lower".
Adopt   The app uses the new prompt if the difference is below 0, at least 54 of the 60 new answers recommend a step, no new answer names a
        technique outside the candidates, no more new answers than old ones are rejected by the verifier, and neither mark is more than 5
        percentage points more frequent on the other statements than before. Otherwise the app keeps its prompt.
Limits  The rule was written after the rejected steps of these same alerts had been read. The result shows whether the correction works
        there; it is not a test on new alerts. The other statements of the new answers are checked only by the machine measures.
The result is reported whatever it shows.

Usage   python scripts/grounding_actions_v1.py run --live-approved      60 calls; repeat the command to continue an interrupted run
        python scripts/grounding_actions_v1.py forms                    machine measures and the two pages
        python scripts/grounding_actions_v1.py receive FILE SLOT        check a returned file and put it in place (3 = third person)
        python scripts/grounding_actions_v1.py third                    page with the disagreements for the third person
        python scripts/grounding_actions_v1.py evaluate                 once, after all forms
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import build_grounding_forms_v1 as pages  # noqa: E402
import grounding_strict_v1 as strict  # noqa: E402
from src.ai.support_check import step_without_reason, unsupported_mentions  # noqa: E402
from src.evaluation.flow_studies import read_csv  # noqa: E402
from src.evaluation.grounding_metrics import blinded_claim_forms, claim_rows  # noqa: E402

RUNS = ROOT / "results/generation_evaluation_v1"
OLD, NEW = RUNS / "app_strict_gemini_20261226_221957", RUNS / "app_reasoned_gemini_20261227"
STUDY, OUT = ROOT / "data/human_study_v1/grounding_actions_v1", ROOT / "results/human_study_v1/grounding_actions_v1"
CONFIG, MODEL, SEED, WORKERS = ROOT / "configs/flow_pipeline_v6.json", "gemini-3.8-flash", 20261227, 3
GROUPS = {"old": OLD, "new": NEW}


def read_run(folder: Path) -> list[dict]:
    return [json.loads(line) for line in (folder / "generations_rag.jsonl").open(encoding="utf-8")]


def flows() -> dict[str, dict]:
    """The input of every alert of the second study, in its order."""
    key = pd.read_csv(ROOT / "data/human_study_v1/severity_fresh150/PRIVATE_key.csv").set_index("case_id")["official_test_id"]
    test = pd.read_csv(ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv", low_memory=False).set_index("id")
    return {r["flow_id"]: test.loc[key[r["flow_id"]]].drop(["label", "attack_cat"]).to_dict() for r in read_run(OLD)}


def run(*options: str) -> None:
    if "--live-approved" not in options or os.environ.get("TRIAGEMIND_ALLOW_LIVE_LLM") != "1":
        raise SystemExit("This sends alert data to Google. It needs --live-approved and TRIAGEMIND_ALLOW_LIVE_LLM=1.")
    if (NEW / "generations_rag.jsonl").exists():
        raise SystemExit("The run is already finished.")
    from src.ai.live_generator import make_gemini_generator
    from src.pipeline.flow_triage import FlowTriagePipeline

    pipeline, rows, prompts = FlowTriagePipeline.from_defaults(config_path=CONFIG), flows(), {}
    for case, row in rows.items():  # the prompts are built first, without sending anything
        pipeline.triage(row, flow_id=case, generator=lambda text, c=case: prompts.__setitem__(c, text) or "{}", strict_evidence=True, reasoned_actions=True)
    NEW.mkdir(exist_ok=True)
    saved = NEW / "answers.partial.jsonl"
    answers = {r["case_id"]: r for r in map(json.loads, saved.open(encoding="utf-8"))} if saved.exists() else {}
    waiting = [c for c in rows if c not in answers]
    print(f"{len(answers)} answers saved, {len(waiting)} to ask", flush=True)

    def ask(case: str) -> dict:
        generate = make_gemini_generator(model=MODEL, max_calls=1)  # a client of its own, so that the threads share nothing
        started = datetime.now()
        return {"case_id": case, "text": generate(prompts[case]), "call": generate.last_call, "seconds": (datetime.now() - started).total_seconds()}

    failed = []
    with ThreadPoolExecutor(WORKERS) as pool, saved.open("a", encoding="utf-8") as stream:
        jobs = {pool.submit(ask, case): case for case in waiting}
        for job in as_completed(jobs):
            try:
                answer = job.result()
            except Exception as error:  # the message could hold request details, so only its kind is shown
                failed.append(jobs[job])
                print(f"  no answer for {jobs[job]}: {type(error).__name__}", flush=True)
                continue
            answers[answer["case_id"]] = answer
            stream.write(json.dumps(answer) + "\n")
            stream.flush()
            print(f"  {len(answers)}/{len(rows)} after {answer['seconds']:.0f} s", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} alerts have no answer yet. Run the same command again; saved answers are kept.")
    with (NEW / "generations_rag.jsonl").open("w", encoding="utf-8") as stream:
        for case, row in rows.items():
            def replay(text: str, c: str = case) -> str:
                if text != prompts[c]:
                    raise RuntimeError("the prompt changed after it was sent")
                return answers[c]["text"]

            record = pipeline.triage(row, flow_id=case, generator=replay, strict_evidence=True, reasoned_actions=True)
            record["generation"] |= {"call": answers[case]["call"], "latency_seconds": answers[case]["seconds"]}
            stream.write(json.dumps(record, default=str) + "\n")
    (NEW / "run_protocol.json").write_text(json.dumps({"prompt_version": record["generation"]["prompt_version"], "pipeline_version": record["pipeline_version"],
                                                       "flows": len(rows), "model": MODEL, "condition": "rag", "plan": "scripts/grounding_actions_v1.py"}, indent=2), encoding="utf-8")
    print("finished:", NEW.relative_to(ROOT).as_posix())


def evidence_of(record: dict) -> dict[str, str]:
    lines = {e["ref"]: e["text"] for e in record["evidence"]["flow_evidence_card"]}
    return lines | {c["evidence_ref"]: f"{c['technique_id']} {c['name']}" for c in record.get("mitre_candidates", [])}


def share(marks: list[bool]) -> dict:
    return {"marked": int(sum(marks)), "of": len(marks), "share": sum(marks) / max(len(marks), 1)}


def machine_measures(records: list[dict], entailment) -> dict:
    rows = claim_rows(records, "rag")
    lines = {r["flow_id"]: evidence_of(r) for r in records}
    cited = lambda r: "\n".join(lines[r["case_id"]].get(ref, "") for ref in r["cited_refs"].split("|"))  # noqa: E731
    steps, others = [r for r in rows if r["claim_type"] == "recommendation"], [r for r in rows if r["claim_type"] != "recommendation"]
    per_alert = pd.Series([r["case_id"] for r in steps]).value_counts().reindex(lines, fill_value=0)
    outside = 0
    for r in records:
        answer = strict._decode(r["generation"]["response_text"]) or {}
        outside += any(m.get("technique_id") not in {c["technique_id"] for c in r["mitre_candidates"]} for m in answer.get("mitre_mappings") or [])
    result = {"answers": len(records), "verifier": pd.Series([r["generation"]["status"] for r in records]).value_counts().to_dict(),
              "answers_with_a_technique_outside_the_candidates": outside, "steps": len(steps), "answers_with_a_step": int((per_alert > 0).sum()),
              "steps_without_a_reason_line": share([step_without_reason(cited(r), "Predicted attack category") for r in steps]),
              "other_statements_word_check": share([bool(unsupported_mentions(r["claim_text"], cited(r))) for r in others])}
    if entailment is not None:
        pairs, scores = [(cited(r).replace("\n", " "), r["claim_text"]) for r in others], []
        for start in range(0, len(pairs), 16):
            scores += entailment.score(pairs[start:start + 16])
        result["other_statements_entailment_check"] = share([s < entailment.cutoff for s in scores])
    return result


def forms() -> None:
    if STUDY.exists():
        raise SystemExit(f"{STUDY} already exists; nothing was changed.")
    from src.ai.entailment_check import EntailmentCheck

    records = {name: read_run(folder) for name, folder in GROUPS.items()}
    if [r["flow_id"] for r in records["old"]] != [r["flow_id"] for r in records["new"]]:
        raise SystemExit("The two runs do not hold the same alerts.")
    settings = json.loads((ROOT / "configs/flow_pipeline_v8.json").read_text(encoding="utf-8"))["entailment_check"]
    entailment = EntailmentCheck.load(settings)
    measures = {name: machine_measures(r, entailment) for name, r in records.items()}
    rows = {name: [r for r in claim_rows(rs, "rag") if r["claim_type"] == "recommendation"] for name, rs in records.items()}
    evidence = {(r["flow_id"], name): evidence_of(r) for name, rs in records.items() for r in rs}
    items, key = blinded_claim_forms(rows, evidence, seed=SEED)
    STUDY.mkdir(parents=True)
    for name in ("REVIEWER_GUIDE_GROUNDING.md", "TECHNIQUE_DEFINITIONS.md"):
        shutil.copyfile(strict.GUIDE / name, STUDY / name)
    for slot in (1, 2):
        with (STUDY / f"reviewer_{slot}_claims.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=pages.REVIEWER_FIELDS)
            writer.writeheader()
            writer.writerows(items)
        pages.write_page(STUDY, f"actions_reviewer_{slot}.html", title=f"Recommended steps: reviewer {slot}", items=items, header=pages.REVIEWER_FIELDS,
                         filename=f"actions_reviewer_{slot}.csv", storage_key=f"triagemind-{STUDY.name}-{slot}")
    with (STUDY / "adjudication.csv").open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(pages.ADJUDICATION_FIELDS)
    pd.DataFrame(key).to_csv(STUDY / "PRIVATE_groups.csv", index=False)
    OUT.mkdir(parents=True)
    (OUT / "machine_measures.json").write_text(json.dumps(measures, indent=2), encoding="utf-8")
    print(json.dumps(measures, indent=1))


def receive(source: str, slot: str) -> None:
    pages.receive(STUDY, Path(source), int(slot))


def third() -> None:
    items = pages.disagreements(STUDY)
    if not items:
        raise SystemExit("The two reviewers agree on every step.")
    pages.write_page(STUDY, "actions_third_person.html", title="Recommended steps: third reviewer", items=items, header=pages.ADJUDICATION_FIELDS,
                     filename="actions_third_person.csv", storage_key=f"triagemind-{STUDY.name}-3")


def labelled() -> pd.DataFrame:
    """People's answers to every step, with its group (old or new)."""
    given = []
    for slot in (1, 2):
        rows = read_csv(STUDY / f"reviewer_{slot}_claims.csv")
        given.append({r["item_id"]: r["recommendation_supported"].strip().lower() for r in rows})
        if not set(given[-1].values()) <= set(pages.YES_NO):
            raise SystemExit(f"Reviewer {slot} is not complete.")
    final = {r["item_id"]: r["final_judgement"].strip().lower() for r in read_csv(STUDY / "adjudication.csv")}
    frame = pd.DataFrame([{"item_id": r["item_id"], "case_id": r["case_id"], "text": r["claim_text"], "one": given[0][r["item_id"]], "two": given[1][r["item_id"]]} for r in rows])
    frame["final"] = [a if a == b else final.get(i) for i, a, b in zip(frame.item_id, frame.one, frame.two)]
    if not frame["final"].isin(pages.YES_NO).all():
        raise SystemExit(f"{(~frame['final'].isin(pages.YES_NO)).sum()} steps wait for the third person.")
    return frame.merge(pd.read_csv(STUDY / "PRIVATE_groups.csv"), on="item_id", validate="one_to_one").rename(columns={"condition": "group"})


def compare(frame: pd.DataFrame, alerts: list[str], draws_wanted: int = 10_000) -> dict:
    """UAR of both groups and new minus old, with the same bootstrap samples of alerts for both."""
    draws, rates, spread = np.random.default_rng(SEED).integers(0, len(alerts), (draws_wanted, len(alerts))), {}, {}
    for group in GROUPS:
        part = frame[frame.group == group].assign(bad=lambda f: f.final == "no").groupby("case_id")["bad"].agg(["sum", "count"]).reindex(alerts, fill_value=0).to_numpy(float)
        picked = part[draws].sum(axis=1)
        spread[group] = picked[:, 0] / np.maximum(picked[:, 1], 1)
        rates[group] = {"steps": int(part[:, 1].sum()), "unsupported": int(part[:, 0].sum()), "rate": float(part[:, 0].sum() / max(part[:, 1].sum(), 1)),
                        "ci95": np.percentile(spread[group], [2.5, 97.5]).tolist()}
    difference, interval = rates["new"]["rate"] - rates["old"]["rate"], np.percentile(spread["new"] - spread["old"], [2.5, 97.5]).tolist()
    reading = "lower" if interval[1] < 0 else "lower in this sample, not shown in general" if difference < 0 else "not lower"
    return {"rates": rates, "new_minus_old": {"value": difference, "ci95": interval}, "reading": reading}


def adoption(comparison: dict, measures: dict) -> dict:
    old, new = measures["old"], measures["new"]
    more = lambda name: new.get(name, {"share": 1})["share"] - old.get(name, {"share": 0})["share"]  # noqa: E731  a check that did not run fails
    rules = {"unsupported_rate_lower": comparison["new_minus_old"]["value"] < 0, "at_least_54_answers_with_a_step": new["answers_with_a_step"] >= 54,
             "no_technique_outside_the_candidates": new["answers_with_a_technique_outside_the_candidates"] == 0,
             "not_more_rejected_answers": new["verifier"].get("REJECTED", 0) <= old["verifier"].get("REJECTED", 0),
             "word_check_not_worse": more("other_statements_word_check") <= 0.05, "entailment_check_not_worse": more("other_statements_entailment_check") <= 0.05}
    return {"rules": rules, "adopted": all(rules.values())}


def same_answer_again(frame: pd.DataFrame) -> dict:
    """How often a reviewer answers an old step as in the second study (matched by alert and text)."""
    before = pd.concat([pd.DataFrame(read_csv(strict.STUDY / part / f"reviewer_{slot}_claims.csv")).assign(slot=slot) for part in strict.PARTS for slot in (1, 2)])
    before = before[before.claim_type == "recommendation"].drop_duplicates(["case_id", "claim_text", "slot"])
    out = {}
    for slot, column in ((1, "one"), (2, "two")):
        pairs = frame[frame.group == "old"].merge(before[before.slot == slot], left_on=["case_id", "text"], right_on=["case_id", "claim_text"])
        out[f"reviewer_{slot}"] = {"steps": len(pairs), "same": int((pairs[column] == pairs["recommendation_supported"].str.strip().str.lower()).sum())}
    return out


def evaluate() -> None:
    from sklearn.metrics import cohen_kappa_score

    if (OUT / "summary.json").exists():
        raise SystemExit("Already evaluated: the plan allows one evaluation.")
    frame, measures = labelled(), json.loads((OUT / "machine_measures.json").read_text(encoding="utf-8"))
    comparison = compare(frame, [r["flow_id"] for r in read_run(OLD)])
    summary = {"experiment": "grounding_actions_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "items": len(frame),
               "agreement": float((frame.one == frame.two).mean()), "cohen_kappa": float(cohen_kappa_score(frame.one, frame.two)),
               "decided_by_third_person": int((frame.one != frame.two).sum()), **comparison, "same_answer_again": same_answer_again(frame),
               "without_people": measures, "adoption": adoption(comparison, measures)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1))


if __name__ == "__main__":
    commands = {"run": run, "forms": forms, "receive": receive, "third": third, "evaluate": evaluate}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    commands[sys.argv[1]](*sys.argv[2:])
