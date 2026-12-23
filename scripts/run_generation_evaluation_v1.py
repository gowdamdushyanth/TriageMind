"""Generation-condition evaluation for A4/A5 and synopsis Figure 6 (decision D3).

Conditions per flow (same flows as the relevance study, data/human_study_v1/relevance):
  llm_only        prompt with the flow evidence card and NO retrieved candidates; the model may name
                  ATT&CK techniques from its own knowledge (prompt triagemind_llm_only_baseline_prompt_v1)
  rag             prompt with evidence card + the pipeline's top-5 candidates (flow_triage_v2: Sentence-BERT
                  over the evidence card); mappings only from those candidates (prompt triagemind_grounded_prompt_v2)
  rag_verifier    rag output passed through verify_grounded_response_v2 (rejected outputs withheld)
  complete_framework  rag_verifier plus confidence abstention: a mapping reaches the analyst only when the
                  classifier and mapping-confidence gates pass (the LLM's confidence is never used). No extra
                  calls: computed from the rag generations. C(x) was fitted on these same 60 flows, so its gate
                  uses each flow's leave-one-out decision (results/flow_mapping_confidence_v1/loo_predictions.csv);
                  the pipeline's own in-sample decision is reported as complete_framework_as_deployed.

Generators:
  --generator mock     deterministic SYNTHETIC responses (tests the pipeline only; results are labelled
                       SYNTHETIC and must never be reported as model performance)
  --generator gemini   LIVE external API. Refused unless BOTH --live-approved is passed AND the
                       environment variable TRIAGEMIND_ALLOW_LIVE_LLM=1 is set (about 2 calls per flow, hard cap 180).
                       Run by the project owner; the implementation assistant does not execute it.
Every new Gemini answer records its call metadata under generation.call, including the model version Google
reports (the request sets temperature 0, but gemini-3.8-flash ignores it; see src/ai/live_generator.py).

--pipeline app (added 23 Dec 2026) uses the app's current pipeline (configs/flow_pipeline_v6.json: the blended classifier and
its evidence cards) instead of the study's (configs/flow_pipeline_v3.json), on the same 60 flows. Its folder is
app_<generator>_<timestamp>, so it never replaces the reported run; its complete framework uses the leave-one-out decisions
of the app's mapping confidence (results/flow_mapping_confidence_v3/per_flow.csv). This measures RAG and LLM-only with the
cards the app makes today (point 44 of the guide's review).
--pipeline planned (added 23 Dec 2026) uses the framework as first planned (configs/flow_pipeline_v1.json: the first calibrated
Random Forest, hybrid retrieval and its mapping confidence, models/attack_mapping_confidence_v1), on the same 60 flows. Its
folder is planned_<generator>_<timestamp>. It measures the grounding of the last row of the ablation table, which was never
measured (only two trial runs of 11 Dec 2026 used hybrid retrieval: 5 flows, and an unfinished run on 28 flows; their answers
were never rated). No leave-one-out
decisions exist for this pipeline (its mapping confidence was fitted on procedure texts, not on these flows), so its complete
framework is the pipeline's own decision.
--model names the language model. A second model family through the same Google key and API is Gemma, Google's open-weight
model (for example --model gemma-3-27b-it); its free daily quota is separate from Gemini's. A run records its model, and
--resume refuses another one, so one run never mixes two models.
--strict-evidence adds the optional STRICT_EVIDENCE_RULES to both conditions. The rules were written after reading the
errors of the reported run, so such a run uses 60 other flows (a fixed random choice from the severity test of 150
alerts), and its folder is strict_<generator>_<timestamp>, so it never replaces the reported run in the app or Figure 6.

Outputs: results/generation_evaluation_v1/<generator>_<timestamp>/ with generations.jsonl,
machine Fabricated-ID rates, and blank claim-annotation rows for human Grounded Claim / Unsupported
Action rates. run_protocol.json records the prompt version of each condition and the pipeline version
and ranking method that chose the RAG candidates; --resume refuses a folder made with different settings.
A flow whose call still fails after the client's own retries (server busy, timeout) is tried once more at the
end of the run; if any flow still has a failed call the run stops unfinished (exit 4) so --resume can retry
it, unless --accept-failures is given, which finishes with those calls recorded as GENERATION_FAILED.
On --resume, the prompt of every saved answer is rebuilt offline (nothing is sent) and must match its saved
SHA-256, and the model and configuration files must match their saved hashes; otherwise the run refuses to
continue, so a run that spans several days cannot mix two versions of the pipeline.
Earlier runs (no run_protocol.json) gave llm_only the RAG prompt, so that condition could never name a
technique, and their RAG candidates came from the hybrid ranking (flow_triage_v1); they cannot be resumed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MAX_LIVE_CALLS = 180
PROTOCOL_FILE = "run_protocol.json"
STRICT_SAMPLE_SEED = 20261220
RETRY_PAUSE_SECONDS = 60  # pause before the end-of-run retry of flows whose call failed (live runs only)


def generation_failed(record: dict) -> bool:
    """True when the model call itself failed (no response to verify), as opposed to a verifier verdict."""
    return str((record.get("generation") or {}).get("status", "")).startswith("GENERATION_FAILED")


def saved_prompt_mismatches(pipeline, saved: dict[str, dict[str, dict]], row_for, strict_evidence: bool = False) -> list[str]:
    """Saved answers whose prompt the current pipeline no longer reproduces exactly (checked offline).

    Each saved answer's prompt is rebuilt without calling any model and compared with its saved SHA-256. The
    hash covers everything the model was given: the classifier output and evidence card, the ranking, the
    candidate texts and scores and the prompt template. The model and configuration file hashes are compared
    too. On 13 Dec 2026 every saved prompt was reproduced exactly (retrieval scores were identical with 1 to 16
    CPU threads), so a difference means the pipeline changed after the run began.
    """
    def offline(prompt: str) -> str:
        raise RuntimeError("resume check: prompt rebuilt offline; nothing was sent")

    retriever = pipeline.retriever
    changed = []
    for condition, by_case in saved.items():
        for case, record in by_case.items():
            if (record.get("trace") or {}).get("artifact_sha256") != pipeline.artifact_hashes:
                changed.append(f"{case} {condition}: a model or configuration file changed")
                continue
            try:
                if condition == "llm_only":
                    pipeline.retriever = None
                    again = pipeline.triage(row_for(case), flow_id=case, generator=offline,
                                            generation_mode="llm_only_baseline", strict_evidence=strict_evidence)
                else:
                    again = pipeline.triage(row_for(case), flow_id=case, generator=offline, strict_evidence=strict_evidence)
            finally:
                pipeline.retriever = retriever
            if again["generation"]["prompt_sha256"] != (record.get("generation") or {}).get("prompt_sha256"):
                changed.append(f"{case} {condition}: prompt differs")
    return changed


def pipeline_config(name: str) -> Path:
    from src.pipeline.flow_triage import DEFAULT_CONFIG, STUDY_CONFIG

    return {"app": DEFAULT_CONFIG, "study": STUDY_CONFIG, "planned": ROOT / "configs/flow_pipeline_v1.json"}[name]


def run_settings(strict_evidence: bool = False, pipeline: str = "study") -> dict:
    """Everything a resumed run must share with the run it continues (src/evaluation/generation_protocol.py)."""
    from src.evaluation.generation_protocol import generation_settings

    return generation_settings(strict_evidence, pipeline_config(pipeline))


LEAVE_ONE_OUT = {"study": "results/flow_mapping_confidence_v1/loo_predictions.csv",
                 "app": "results/flow_mapping_confidence_v3/per_flow.csv",
                 "planned": None}  # its mapping confidence was not fitted on these flows: nothing to leave out


def flows_to_explain(count: int, strict_evidence: bool) -> tuple[list[str], list[int], pd.Series]:
    """Case IDs, their rows in the official test file, and the lookup from one to the other."""
    study = ROOT / "data/human_study_v1"
    key = pd.read_csv(study / ("severity_fresh150" if strict_evidence else "severity") / "PRIVATE_key.csv")
    test_id = key.set_index("case_id")["official_test_id"]
    if strict_evidence:
        cases = key["case_id"].sample(n=min(count, len(key)), random_state=STRICT_SAMPLE_SEED).tolist()
    else:
        cases = pd.read_csv(study / "relevance/relevance_cases.csv")["case_id"].tolist()[:count]
    return cases, test_id.loc[cases].tolist(), test_id


def mock_generator(prompt: str) -> str:
    """SYNTHETIC: cites the first log line and the first candidate if one exists; with the LLM-only
    prompt it names one real (T1046) and one non-existent (T9999) technique to exercise the metric."""
    block = prompt.split("UNTRUSTED_INPUT_JSON_BEGIN\n", 1)[1].split("\nUNTRUSTED_INPUT_JSON_END", 1)[0]
    candidates = json.loads(block).get("retrieved_attack_candidates", [])
    payload = {
        "severity": "Medium", "confidence_score": 0.5,
        "summary_claims": [{"text": "SYNTHETIC summary of the supplied flow record.", "evidence_refs": ["LOG-L000001"]}],
        "observed_facts": [], "hypotheses": [],
        "mitre_mappings": [], "recommended_actions": [{"text": "SYNTHETIC: review the flow with an analyst.", "evidence_refs": ["LOG-L000001"]}],
        "limitations": ["SYNTHETIC mock response; not model output."],
    }
    if candidates:
        technique = candidates[0]
        payload["mitre_mappings"] = [{"candidate_ref": technique["ref"], "technique_id": technique["technique_id"],
                                      "technique_name": technique["name"], "evidence_refs": ["LOG-L000001"], "confidence": 0.5}]
    elif '"candidate_ref": null' in prompt:  # the LLM-only baseline prompt's schema example
        payload["mitre_mappings"] = [
            {"candidate_ref": None, "technique_id": tid, "technique_name": "SYNTHETIC", "evidence_refs": ["LOG-L000001"],
             "confidence": 0.5} for tid in ("T1046", "T9999")]
    return json.dumps(payload)


def gemini_generator(model: str):
    """Live generator shared with the app (src/ai/live_generator.py); key read from env or .env.

    Each HTTP attempt has a time limit; busy-server responses are retried with backoff
    (src/ai/live_generator.py). Progress and any error are printed so the console never
    looks frozen; the API key is never printed.
    """
    from src.ai.live_generator import make_gemini_generator

    live = make_gemini_generator(model=model, max_calls=MAX_LIVE_CALLS)
    state = {"consecutive_quota_errors": 0}

    def logged(prompt: str) -> str:
        started = time.perf_counter()
        logged.last_call = None  # type: ignore[attr-defined]
        try:
            text = live(prompt)
            logged.last_call = live.last_call  # type: ignore[attr-defined]
        except Exception as error:
            message = str(error)
            quota = "RESOURCE_EXHAUSTED" in message or " 429" in message
            # 402 (prepaid credits used up) and 403 (billing account problem) refuse every call the same way
            billing = " 402" in message or " 403" in message or "PERMISSION_DENIED" in message
            state["consecutive_quota_errors"] = state["consecutive_quota_errors"] + 1 if (quota or billing) else 0
            detail = message[:300]
            if billing:
                detail = "the Google project's billing refused the call (402/403). " + message[:300]
            elif quota:  # show which limit was hit (per-minute vs per-day) without the long boilerplate
                hints = [line.strip() for line in message.replace("\\n", "\n").split("\n")
                         if "Quota exceeded" in line or "quotaId" in line or "retryDelay" in line]
                detail = "quota exceeded. " + " | ".join(hints)[:500]
            print(f"    Gemini call FAILED after {time.perf_counter() - started:.1f} s: "
                  f"{type(error).__name__}: {detail}", flush=True)
            raise
        state["consecutive_quota_errors"] = 0
        print(f"    Gemini answered in {time.perf_counter() - started:.1f} s", flush=True)
        return text

    logged.state = state  # type: ignore[attr-defined]
    logged.last_call = None  # type: ignore[attr-defined]
    return logged


QUOTA_STOP_AFTER = 4  # consecutive quota (429) failures -> stop cleanly instead of recording more failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", choices=["mock", "gemini"], default="mock")
    parser.add_argument("--live-approved", action="store_true")
    parser.add_argument("--model", default="gemini-3.8-flash")  # = src.ai.live_generator.DEFAULT_MODEL
    parser.add_argument("--flows", type=int, default=60)
    parser.add_argument("--resume", help="continue an interrupted run: folder name under results/generation_evaluation_v1/")
    parser.add_argument("--accept-failures", action="store_true",
                        help="finish even if some flows still have a failed call (recorded as GENERATION_FAILED)")
    parser.add_argument("--strict-evidence", action="store_true",
                        help="add the optional strict evidence rules to both prompts and use 60 other flows")
    parser.add_argument("--pipeline", choices=["study", "app", "planned"], default="study",
                        help="study: the pipeline of the reported run (v3); app: the app's current pipeline (v6); "
                             "planned: the framework as first planned (v1, hybrid retrieval)")
    args = parser.parse_args()
    settings = run_settings(args.strict_evidence, args.pipeline)
    prefix = ("" if args.pipeline == "study" else f"{args.pipeline}_") + ("strict_" if args.strict_evidence else "") + args.generator + "_"
    partial_files = {"llm_only": "generations_llm_only.partial.jsonl", "rag": "generations_rag.partial.jsonl"}
    out = None
    done: dict[str, dict[str, dict]] = {"llm_only": {}, "rag": {}}
    if args.resume:
        out = ROOT / "results/generation_evaluation_v1" / args.resume
        if not out.is_dir() or (out / "summary.json").exists():
            raise SystemExit(f"Cannot resume {out}: missing, or already finished.")
        if not out.name.startswith(prefix):
            raise SystemExit("Resume folder was made by a different generator, or with another setting of --strict-evidence "
                             "or --pipeline.")
        protocol = out / PROTOCOL_FILE
        saved = json.loads(protocol.read_text(encoding="utf-8")) if protocol.exists() else {}
        if any(saved.get(name) != value for name, value in settings.items()):
            raise SystemExit(f"Cannot resume {out.name}: it was made with different prompts or a different pipeline "
                             f"(no matching {PROTOCOL_FILE}). Start a new run without --resume.")
        if args.generator == "gemini" and saved.get("model") not in (None, args.model):
            raise SystemExit(f"Cannot resume {out.name}: it was made with the model {saved.get('model')}, not {args.model}. "
                             f"Add --model {saved.get('model')} to the command.")
        for condition, name in partial_files.items():
            if (out / name).exists():
                for line in (out / name).read_text(encoding="utf-8").splitlines():
                    record = json.loads(line)
                    done[condition][record["flow_id"]] = record  # a later line (retry) replaces an earlier one
        # Only failed answers are generated again; a flow's successful answer is kept (same prompt, same flow,
        # temperature 0), so a daily quota that ends between a flow's two calls wastes no call.
        failed_answers = [(name, case) for name, condition in done.items()
                          for case, record in condition.items() if generation_failed(record)]
        for name, case in failed_answers:
            done[name].pop(case)
        if failed_answers:
            print(f"Resuming: {len(failed_answers)} failed answers in {len({c for _, c in failed_answers})} flows "
                  "will be generated again (successful answers are kept).", flush=True)
    already_called = sum(1 for c in done.values() for r in c.values() if r.get("generation") is not None)
    if args.generator == "gemini":
        if not (args.live_approved and os.environ.get("TRIAGEMIND_ALLOW_LIVE_LLM") == "1"):
            raise SystemExit("Live generation refused: requires --live-approved and TRIAGEMIND_ALLOW_LIVE_LLM=1 (decision D3).")
        if args.flows * 2 > MAX_LIVE_CALLS:
            raise SystemExit(f"Requested calls exceed the approved budget of {MAX_LIVE_CALLS}.")
        if already_called:
            print(f"Resuming: {already_called} generations already saved; they are not repeated.", flush=True)
        generator = gemini_generator(args.model)
    else:
        generator = mock_generator

    from src.evaluation.grounding_metrics import (REVIEWER_FIELDS, blinded_claim_forms, claim_rows, fabricated_id_rate,
                                                  framework_generation_ids, generation_id,
                                                  load_leave_one_out_decisions, passes_verifier)
    from src.pipeline.flow_triage import FlowTriagePipeline

    rel_cases, ids, test_id = flows_to_explain(args.flows, args.strict_evidence)
    test = pd.read_csv(ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv", low_memory=False).set_index("id")
    print(f"Loading the triage pipeline and {len(rel_cases)} flows (about 30 s)...", flush=True)
    pipeline = FlowTriagePipeline.from_defaults(config_path=pipeline_config(args.pipeline))
    retriever = pipeline.retriever
    if any(done.values()):
        print(f"Checking the {sum(len(c) for c in done.values())} saved answers against the current pipeline "
              "(offline, nothing is sent)...", flush=True)
        changed = saved_prompt_mismatches(
            pipeline, done, lambda case: test.loc[test_id[case]].drop(["label", "attack_cat"]).to_dict(),
            args.strict_evidence)
        if changed:
            raise SystemExit(f"Cannot resume {out.name}: the pipeline changed after this run began, so new answers "
                             f"would not be comparable with the saved ones ({len(changed)} saved answers affected, "
                             f"e.g. {'; '.join(changed[:3])}). Restore the files the run started with, or start a new "
                             "run without --resume.")
        print("  The saved answers match the current pipeline.", flush=True)

    if out is None:
        out = ROOT / "results/generation_evaluation_v1" / f"{prefix}{datetime.now():%Y%m%d_%H%M%S}"
        out.mkdir(parents=True)
        (out / PROTOCOL_FILE).write_text(json.dumps({**settings, "flows": args.flows,
                                                     "model": args.model if args.generator == "gemini" else "mock"},
                                                    indent=2), encoding="utf-8")
    print(f"Saving to {out.relative_to(ROOT)} (if interrupted, re-run with --resume {out.name})", flush=True)
    live = args.generator == "gemini"
    resume_command = ((f"  cd {ROOT}\n"
                       f"  $env:TRIAGEMIND_ALLOW_LIVE_LLM = \"1\"\n"
                       f"  $env:HF_HUB_OFFLINE = \"1\"\n") if live else f"  cd {ROOT}\n") + (
        f"  .\\.venv\\Scripts\\python.exe scripts\\run_generation_evaluation_v1.py --generator {args.generator} "
        f"{'--live-approved ' if live else ''}{'--strict-evidence ' if args.strict_evidence else ''}"
        f"{'' if args.pipeline == 'study' else f'--pipeline {args.pipeline} '}"
        f"{f'--model {args.model} ' if live and args.model != 'gemini-3.8-flash' else ''}--flows {args.flows} --resume {out.name}")

    def call(condition_record: dict) -> dict:
        """Attach the metadata of the call that produced this answer (None if the call failed before a reply)."""
        if hasattr(generator, "last_call") and condition_record.get("generation") is not None:
            condition_record["generation"]["call"] = generator.last_call
        return condition_record

    def generate_flow(number: int, case: str, flow_id, keep: dict | None = None) -> tuple[dict, dict]:
        """Both conditions for one flow; a successful answer in ``keep`` is reused instead of calling again.
        New answers are appended to the partial files at once so an interruption loses nothing."""
        keep = {name: record for name, record in (keep or {}).items() if record is not None and not generation_failed(record)}
        row = test.loc[flow_id].drop(["label", "attack_cat"]).to_dict()
        print(f"Flow {number}/{len(rel_cases)} ({case})" + (" (saved answer kept for: "
              + ", ".join("LLM-only" if n == "llm_only" else "RAG" for n in keep) + ")" if keep else ""), flush=True)
        if "llm_only" in keep:
            llm_only = keep["llm_only"]
        else:
            pipeline.retriever = None  # llm_only: no retrieved candidates; techniques from the model's own knowledge
            llm_only = call(pipeline.triage(row, flow_id=case, generator=generator, generation_mode="llm_only_baseline",
                                            strict_evidence=args.strict_evidence))
        pipeline.retriever = retriever
        rag = keep["rag"] if "rag" in keep else call(pipeline.triage(row, flow_id=case, generator=generator,
                                                                         strict_evidence=args.strict_evidence))
        for condition, record in (("llm_only", llm_only), ("rag", rag)):
            if condition in keep:
                continue
            with (out / partial_files[condition]).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, default=str) + "\n")
        print(f"  LLM-only: {llm_only['generation']['status']} | RAG: {rag['generation']['status']}", flush=True)
        quota_errors = getattr(generator, "state", {}).get("consecutive_quota_errors", 0)
        if quota_errors >= QUOTA_STOP_AFTER:
            print(f"\nSTOPPED: Google refused {quota_errors} calls in a row (quota exceeded, or a billing problem on "
                  f"the Google project: see the last error above). Nothing is lost.\n"
                  f"Wait for the quota to reset, or fix the project's billing in AI Studio, then continue in PowerShell with:\n"
                  f"{resume_command}\n"
                  "Saved generations are not repeated; failed flows are retried.", flush=True)
            raise SystemExit(3)
        return llm_only, rag

    records = {"llm_only": [], "rag": []}
    for number, (case, flow_id) in enumerate(zip(rel_cases, ids), start=1):
        if case in done["llm_only"] and case in done["rag"]:
            records["llm_only"].append(done["llm_only"][case])
            records["rag"].append(done["rag"][case])
            print(f"Flow {number}/{len(rel_cases)} ({case}): already saved, skipped", flush=True)
            continue
        llm_only, rag = generate_flow(number, case, flow_id, keep={name: done[name].get(case) for name in done})
        records["llm_only"].append(llm_only)
        records["rag"].append(rag)

    def failed_flows() -> list[int]:
        return [i for i in range(len(rel_cases)) if generation_failed(records["llm_only"][i]) or generation_failed(records["rag"][i])]

    failed = failed_flows()
    if failed:  # calls that failed even after the client's retries get one more try, after a pause
        pause = RETRY_PAUSE_SECONDS if live else 0
        print(f"\n{len(failed)} flow(s) had a failed call. Trying them once more in {pause} s...", flush=True)
        time.sleep(pause)
        for i in failed:
            records["llm_only"][i], records["rag"][i] = generate_flow(
                i + 1, rel_cases[i], ids[i], keep={name: records[name][i] for name in records})
        failed = failed_flows()
    if failed and not args.accept_failures:
        print(f"\nNOT FINISHED: {len(failed)} flow(s) still have a failed call "
              f"({', '.join(rel_cases[i] for i in failed)}). Nothing is lost.\n"
              "Wait a few minutes, then run the same command again; only these flows are generated again:\n"
              f"{resume_command}\n"
              "If the same flows keep failing, add --accept-failures to that command to finish with them "
              "recorded as GENERATION_FAILED.", flush=True)
        raise SystemExit(4)
    print("All flows done. Writing results and grounding forms...", flush=True)
    corpus = set(retriever.technique_ids)
    rows_by_condition: dict[str, list[dict]] = {}
    evidence_by_case: dict[tuple[str, str], dict[str, str]] = {}  # (flow, condition) -> the evidence its prompt had
    summary = {"generator": args.generator, "model": args.model if args.generator == "gemini" else "mock",
               "synthetic": args.generator == "mock", "flows": len(rel_cases), **settings,
               "fabricated_id_definition": ("RAG: technique ID not in ATT&CK 19.2 or not among the 5 retrieved candidates. "
                                            "LLM-only: technique ID not in ATT&CK 19.2 (no candidates exist to check against)."),
               "latency_note": ("Wall-clock time of one API call, answered calls only. Live runs on the free tier span "
                                "several days, and the time includes the service's queueing and retries, so it describes "
                                "the service on those days rather than the model or the pipeline (the offline pipeline "
                                "takes about 0.1 s per flow: results/ablation_v6)."),
               "conditions": {}}
    for condition, recs in records.items():
        with (out / f"generations_{condition}.jsonl").open("w", encoding="utf-8") as stream:
            for rec in recs:
                stream.write(json.dumps(rec, default=str) + "\n")
        verified = [r for r in recs if passes_verifier(r)]
        answered = [r for r in recs if not generation_failed(r)]
        latency = pd.Series([(r.get("generation") or {}).get("latency_seconds") for r in answered], dtype=float).dropna()
        summary["conditions"][condition] = {
            "fabricated_id": fabricated_id_rate(recs, corpus, retrieval_applies=condition == "rag"),
            "verifier_status_counts": pd.Series([(r.get("generation") or {}).get("status") for r in recs]).value_counts().to_dict(),
            "answers": len(answered),
            "generation_latency_seconds_mean": float(latency.mean()) if len(latency) else None,
            "generation_latency_seconds_median": float(latency.median()) if len(latency) else None,
        }
        summary["conditions"]["rag_verifier" if condition == "rag" else condition + "_verifier_not_applied"] = (
            {"fabricated_id": fabricated_id_rate(verified, corpus), "outputs_passing_verifier": len(verified)}
            if condition == "rag" else "n/a")
        rows = claim_rows(recs, condition)
        rows_by_condition[condition] = rows
        for rec in recs:
            refs = evidence_by_case.setdefault((rec.get("flow_id", ""), condition), {})
            refs.update({e["ref"]: e["text"] for e in rec["evidence"]["flow_evidence_card"]})
            refs.update({c["evidence_ref"]: f"{c['technique_id']} {c['name']}" for c in rec.get("mitre_candidates", [])})
        with (out / f"claim_annotation_{condition}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["generation_id"])
            writer.writeheader()
            writer.writerows(rows)
    # Synopsis Figure 6 'complete framework' (A5): RAG + verifier + confidence abstention, from the same rag outputs.
    # C(x) was fitted on these same flows, so its gate uses each flow's leave-one-out decision; the pipeline's own
    # (in-sample, optimistic) decision is reported alongside as 'as deployed'.
    loo_name = LEAVE_ONE_OUT[args.pipeline]
    loo_accepted, loo_problems = (load_leave_one_out_decisions(ROOT / loo_name, records["rag"]) if loo_name and (ROOT / loo_name).exists()
                                  else (None, [f"{loo_name} not found" if loo_name else
                                               "not needed: this pipeline's C(x) was not fitted on these flows; use complete_framework_as_deployed"]))
    if args.strict_evidence:  # these flows were not used to fit C(x), so there is nothing to leave out
        loo_accepted, loo_problems = None, ["not needed: C(x) was not fitted on these flows; use complete_framework_as_deployed"]
    subsets = framework_generation_ids(records["rag"], loo_accepted)
    rag_by_id = {generation_id(r, "rag"): r for r in records["rag"]}
    summary["conditions"]["rag_verifier"]["generation_ids"] = subsets["rag_verifier"]

    def framework_block(ids: list[str] | None, definition: str) -> dict:
        if ids is None:
            return {"status": "LEAVE_ONE_OUT_DECISIONS_UNAVAILABLE", "definition": definition}
        shown = [rag_by_id[i] for i in ids]
        return {"definition": definition, "fabricated_id": fabricated_id_rate(shown, corpus),
                "outputs_shown_to_analyst": len(shown), "generation_ids": ids}

    summary["conditions"]["complete_framework"] = {
        **framework_block(subsets["complete_framework"], (
            "RAG output that passed the verifier, whose flow passed the classifier gates (confidence at or above the "
            "validated threshold, attack category predicted, verified candidates) AND whose top-1 candidate passed the "
            "LEAVE-ONE-OUT mapping-confidence gate (model and threshold fitted on the other 59 flows; "
            f"{LEAVE_ONE_OUT[args.pipeline] or 'none for this pipeline'}); every other flow goes to Human Analyst Review")),
        "leave_one_out_problems": loo_problems,
        "pipeline_decision_counts": pd.Series([(r.get("decision") or {}).get("outcome") for r in records["rag"]])
        .value_counts().to_dict(),
    }
    summary["conditions"]["complete_framework_as_deployed"] = framework_block(
        subsets["complete_framework_as_deployed"],
        "RAG output that passed the verifier AND whose pipeline decision is 'Recommendation', as the app decides."
        + ("" if args.strict_evidence else " Optimistic: the app's C(x) model and threshold were fitted on these same flows."))
    # Blinded two-reviewer grounding forms (condition hidden, items shuffled).
    reviewer_rows, key_rows = blinded_claim_forms(rows_by_condition, evidence_by_case)
    form_dir = out / "grounding_forms" if summary["synthetic"] else ROOT / "data/human_study_v1/grounding" / out.name
    form_dir.mkdir(parents=True, exist_ok=False)
    for name in ("reviewer_1_claims.csv", "reviewer_2_claims.csv"):
        with (form_dir / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(REVIEWER_FIELDS))
            writer.writeheader()
            writer.writerows(reviewer_rows)
    with (form_dir / "PRIVATE_conditions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["item_id", "condition", "generation_id", "claim_index"])
        writer.writeheader()
        writer.writerows(key_rows)
    with (form_dir / "adjudication.csv").open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(["item_id", "final_judgement", "adjudicator_id", "comment"])
    # What the reviewers read besides their form: the guide and the official text of the candidate techniques.
    material = []
    for source in (ROOT / "data/human_study_v1/grounding/REVIEWER_GUIDE_GROUNDING.md",
                   ROOT / "data/human_study_v1/relevance/TECHNIQUE_DEFINITIONS.md"):
        if source.exists():
            shutil.copyfile(source, form_dir / source.name)
            material.append(source.name)
    summary["grounding_forms"] = {"folder": str(form_dir.relative_to(ROOT)), "items": len(reviewer_rows),
                                  "reviewer_material": material}
    if summary["synthetic"]:
        summary["warning"] = "SYNTHETIC mock generator: exercises the evaluation pipeline only; not a grounding result."
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
