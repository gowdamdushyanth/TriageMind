"""Evaluate the flow human studies using the configured returned-form sources.

The current ``v2-main300`` source path still points to the earlier returned main-round
forms. It does not load the later independent human forms received on 14 Dec 2026 under
``returned/received_20261214/``. Main-round metrics produced from its current default
must therefore be interpreted as results for the earlier source files only.

    python scripts/evaluate_flow_human_study_v1.py check-severity --phase pilot
    python scripts/evaluate_flow_human_study_v1.py severity --phase pilot
    python scripts/evaluate_flow_human_study_v1.py severity --phase main
    python scripts/evaluate_flow_human_study_v1.py relevance
    python scripts/evaluate_flow_human_study_v1.py grounding --run gemini_YYYYMMDD_HHMMSS

Severity forms: by default (--pack auto) the pilot is read from the v2 pack
(data/human_study_v1/severity_v2/returned/) and the main round from the 300-case pack
(data/human_study_v1/severity_v2_main300/returned/: the original 200 main cases + 100 added on
12 Dec 2026, using the earlier returned files). --pack v2 reads the 200-case v2 main forms; --pack v1 reads the original v1 folder. check-severity lists
blank or invalid cells in the returned forms and changes nothing.

If any form is incomplete the script reports AWAITING_HUMAN_ANNOTATION and
computes nothing. Outputs go to results/human_study_v1/<study>/ (new
timestamped folder each run; nothing is overwritten).

Severity (main) steps: rater agreement -> final labels (agreement or
adjudication) -> R(x) components from the calibrated pipeline for each flow ->
(1) the provisional initial weights (project values; the synopsis gives none) with the
synopsis §14 initial thresholds on all labelled cases,
(2) weights/thresholds fitted on a stratified development half and evaluated
once on the held-out half,
(3) the adopted risk configuration (the one the pipeline names; flow_risk_v2 was fitted on the 237 agreed
cases) on the adjudicated disagreement cases, which no fit has seen: its held-out check on reviewed labels.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.flow_studies import (  # noqa: E402
    IncompleteAnnotationError,
    check_severity_form,
    evaluate_severity_model,
    final_labels,
    fit_weights_and_thresholds,
    parse_relevance_form,
    parse_severity_form,
    read_csv,
    relevance_study,
    relevance_study_single_rater,
    severity_agreement,
    split_dev_test,
)

PACK = ROOT / "data/human_study_v1"
OUT = ROOT / "results/human_study_v1"
# The severity part of this script analyses the 12 Dec forms, so it keeps the pipeline of that analysis.
SEVERITY_PIPELINE = ROOT / "configs/flow_pipeline_v2.json"
# Severity pack layouts: v2 keeps returned forms in a separate folder; both use the same PRIVATE key content.
SEVERITY_PACKS = {
    "v2": {"key": PACK / "severity_v2/PRIVATE_key.csv", "forms": PACK / "severity_v2/returned",
           "adjudication": PACK / "severity_v2/adjudication_main.csv",
           "adjudication_pilot": PACK / "severity_v2/adjudication_pilot.csv"},
    "v2-main300": {"key": PACK / "severity_v2_main300/PRIVATE_key.csv", "forms": PACK / "severity_v2_main300/returned",
                   "adjudication": PACK / "severity_v2_main300/adjudication_main.csv"},
    "v1": {"key": PACK / "severity/PRIVATE_key.csv", "forms": PACK / "severity",
           "adjudication": PACK / "severity/adjudication_main.csv"},
}


def output_dir(study: str) -> Path:
    path = OUT / study / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    path.mkdir(parents=True, exist_ok=False)
    return path


def components_for_cases(cases: list[str], key_path: Path) -> dict[str, list[float]]:
    from src.pipeline.flow_triage import FlowTriagePipeline, load_pipeline_config

    key = {r["case_id"]: int(r["official_test_id"]) for r in read_csv(key_path)}
    test = pd.read_csv(ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv", low_memory=False).set_index("id")
    pipeline = FlowTriagePipeline(load_pipeline_config(SEVERITY_PIPELINE), retriever=None, mapping_estimator=None,
                                  mitigation_index={})
    out = {}
    for case in cases:
        row = test.loc[key[case]].drop(["label", "attack_cat"]).to_dict()
        report = pipeline.triage(row, flow_id=case)
        out[case] = [report["severity"]["components"][k] for k in ("P_A", "C_A", "E_X", "I_P", "T_I")]
    return out


SHEET_COLUMNS = ("rater_confidence", "main_factor", "rationale")


def adjudication_sheet(queue: list[dict], forms: dict[int, list[dict[str, str]]]) -> list[dict[str, str]]:
    """One row per disagreement with both reviewers' answers, confidence, main factor and rationale side by side
    (ADJUDICATION_PROTOCOL: the adjudicator reviews both original decisions and their rationales). Reviewer IDs are not copied."""
    by_case = {slot: {(r.get("case_id") or "").strip(): r for r in rows} for slot, rows in forms.items()}
    sheet = []
    for item in queue:
        row = {"case_id": item["case_id"]}
        for slot in (1, 2):
            source = by_case[slot].get(item["case_id"], {})
            row[f"reviewer_{slot}"] = item[f"reviewer_{slot}"]
            for column in SHEET_COLUMNS:
                row[f"reviewer_{slot}_{column}"] = (source.get(column) or "").strip()
        sheet.append(row)
    return sheet


def resolve_pack(pack: str, phase: str) -> str:
    """'auto': pilot from the v2 pack, main round from the 300-case pack."""
    if pack != "auto":
        return pack
    return "v2-main300" if phase == "main" else "v2"


def expected_cases(pack: str, phase: str) -> list[str]:
    return [r["case_id"] for r in read_csv(SEVERITY_PACKS[pack]["key"]) if r["phase"] == phase]


def check_severity(phase: str, pack: str) -> dict:
    """Report problems in the returned forms; never modifies them."""
    forms, expected, report = SEVERITY_PACKS[pack]["forms"], expected_cases(pack, phase), {}
    for slot in (1, 2):
        path = forms / f"reviewer_{slot}_{phase}.csv"
        if not path.exists():
            report[f"reviewer_{slot}"] = {"status": "NOT_RETURNED", "expected_file": str(path.relative_to(ROOT))}
            continue
        problems = check_severity_form(read_csv(path), expected)
        status = "READY_TO_SCORE" if not problems["errors"] else "HAS_ERRORS"
        report[f"reviewer_{slot}"] = {"status": status, "file": str(path.relative_to(ROOT)),
                                      "errors": len(problems["errors"]), "warnings": len(problems["warnings"]),
                                      "first_errors": problems["errors"][:15], "first_warnings": problems["warnings"][:15]}
    ids = []
    for slot in (1, 2):
        path = forms / f"reviewer_{slot}_{phase}.csv"
        if path.exists():
            ids.append({(r.get("reviewer_id") or "").strip() for r in read_csv(path)} - {""})
    if len(ids) == 2 and ids[0] & ids[1]:
        report["independence"] = f"The same reviewer ID appears in both files: {sorted(ids[0] & ids[1])}"
    return {"pack": pack, "phase": phase, "expected_cases": len(expected), **report}


def evaluate_pilot_exploratory(r1: dict, r2: dict, paths: dict) -> dict:
    """Optional (decision D1f): R(x) with the frozen default configuration against the adjudicated pilot labels.

    Exploratory only: 40 cases, no weight or threshold fitting (too few cases to split), and the
    pilot labels were visible before D2 was frozen. Reports the configuration hash it used.
    """
    import hashlib

    adjudication = paths.get("adjudication_pilot")
    if adjudication is None or not adjudication.exists():
        return {"status": "AWAITING_ADJUDICATION", "detail": "no pilot adjudication file for this pack"}
    try:
        labels = final_labels(r1, r2, read_csv(adjudication))
    except IncompleteAnnotationError as error:
        return {"status": "AWAITING_ADJUDICATION", "detail": str(error)}
    labelled = {c: v for c, v in labels.items() if v is not None}
    components = components_for_cases(sorted(labelled), paths["key"])
    default_w = {"P_A": 0.30, "C_A": 0.20, "E_X": 0.15, "I_P": 0.20, "T_I": 0.15}
    config = ROOT / "configs/flow_risk_v1.json"
    return {
        "status": "COMPUTED_EXPLORATORY",
        "labelled_cases": len(labelled),
        "insufficient_evidence_cases": sum(v is None for v in labels.values()),
        "default_config_all_labelled": evaluate_severity_model(components, labelled, sorted(labelled), default_w, (0.25, 0.5, 0.75)),
        "risk_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "caveat": "Pilot-scale exploratory check (decision D1f); provisional initial weights and synopsis §14 initial thresholds, nothing fitted.",
    }


def run_severity(phase: str, pack: str = "v2", evaluate_pilot: bool = False) -> dict:
    paths = SEVERITY_PACKS[pack]
    folder = paths["forms"]
    try:
        r1 = parse_severity_form(read_csv(folder / f"reviewer_1_{phase}.csv"), "reviewer 1")
        r2 = parse_severity_form(read_csv(folder / f"reviewer_2_{phase}.csv"), "reviewer 2")
    except FileNotFoundError as error:
        return {"status": "AWAITING_HUMAN_ANNOTATION", "pack": pack, "detail": f"form not returned yet: {error.filename}"}
    except IncompleteAnnotationError as error:
        return {"status": "AWAITING_HUMAN_ANNOTATION", "pack": pack, "detail": str(error)}
    expected = set(expected_cases(pack, phase))
    if set(r1) != expected or set(r2) != expected:
        return {"status": "FORM_CASES_DO_NOT_MATCH_PHASE", "pack": pack,
                "detail": "Run check-severity to list the missing or unknown case IDs."}
    agreement, queue = severity_agreement(r1, r2)
    out = output_dir(f"severity_{phase}")
    with (out / "adjudication_queue.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_id", "reviewer_1", "reviewer_2"])
        writer.writeheader()
        writer.writerows(queue)
    sheet = adjudication_sheet(queue, {slot: read_csv(folder / f"reviewer_{slot}_{phase}.csv") for slot in (1, 2)})
    with (out / "adjudication_sheet.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_id"] + [f"reviewer_{s}{c}" for s in (1, 2) for c in ("", *(f"_{x}" for x in SHEET_COLUMNS))])
        writer.writeheader()
        writer.writerows(sheet)
    result = {"status": "AGREEMENT_COMPUTED", "pack": pack, "phase": phase, "agreement": agreement, "disagreements": len(queue)}
    if phase == "pilot" and evaluate_pilot:
        result["model_evaluation_exploratory"] = evaluate_pilot_exploratory(r1, r2, paths)
    if phase == "main":
        try:
            labels = final_labels(r1, r2, read_csv(paths["adjudication"]))
        except IncompleteAnnotationError as error:
            result["model_evaluation"] = {"status": "AWAITING_ADJUDICATION", "detail": str(error)}
        else:
            labelled = {c: v for c, v in labels.items() if v is not None}
            components = components_for_cases(sorted(labelled), paths["key"])
            default_w = {"P_A": 0.30, "C_A": 0.20, "E_X": 0.15, "I_P": 0.20, "T_I": 0.15}
            dev, test = split_dev_test(labelled)
            fitted = fit_weights_and_thresholds(components, labelled, dev)
            result["model_evaluation"] = {
                "status": "COMPUTED",
                "labelled_cases": len(labelled),
                "insufficient_evidence_cases": sum(v is None for v in labels.values()),
                "default_config_all_labelled": evaluate_severity_model(components, labelled, sorted(labelled), default_w, (0.25, 0.5, 0.75)),
                "default_config_test_half": evaluate_severity_model(components, labelled, test, default_w, (0.25, 0.5, 0.75)),
                "fitted_on_development_half": fitted,
                "fitted_config_test_half": evaluate_severity_model(components, labelled, test, fitted["weights"], fitted["thresholds"]),
                "split": {"development": len(dev), "test": len(test), "rule": "stratified 50/50 by final label, seed 20261211"},
                "risk_config_sha256": hashlib.sha256((ROOT / "configs/flow_risk_v1.json").read_bytes()).hexdigest(),
                "adopted_config_on_adjudicated_cases": adopted_config_check(components, labelled, queue, default_w,
                                                                            paths["key"]),
            }
    (out / "summary.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    result["output"] = str(out.relative_to(ROOT))
    return result


def t_i_both_for_cases(cases: list[str], key_path: Path, extra_bounds: dict[str, float]) -> dict[str, float]:
    """T_I in both directions (src/evaluation/severity_candidate.py) for each case, from its UNSW-NB15 test row."""
    from src.evaluation.severity_candidate import t_i_both
    from src.pipeline.flow_triage import load_pipeline_config
    from src.risk.flow_components import load_bounds

    bounds = {**load_bounds(ROOT / load_pipeline_config(SEVERITY_PIPELINE)["artifacts"]["component_bounds"]),
              **{k: float(v) for k, v in extra_bounds.items()}}
    key = {r["case_id"]: int(r["official_test_id"]) for r in read_csv(key_path)}
    test = pd.read_csv(ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv", low_memory=False).set_index("id")
    return {case: t_i_both(test.loc[key[case]].to_dict(), bounds) for case in cases}


def candidate_check(components: dict, labelled: dict, cases: list[str], adopted_metrics: dict,
                    adopted_weights: dict[str, float], adopted_thresholds: tuple, key_path: Path) -> dict:
    """Pre-registered comparison: the frozen candidate R(x) (configs/flow_risk_v3_candidate.json) against the adopted
    configuration on the same adjudicated cases, with the decision rule frozen in the candidate file."""
    from src.evaluation.severity_candidate import candidate_decision, paired_bootstrap_difference, predict

    path = ROOT / "configs/flow_risk_v3_candidate.json"
    if not path.exists():
        return {"status": "NO_CANDIDATE"}
    candidate = json.loads(path.read_text(encoding="utf-8"))
    names = ("P_A", "C_A", "E_X", "I_P", "T_I")
    t_i = t_i_both_for_cases(cases, key_path, candidate["extra_bounds_training_only"])
    both = {c: list(components[c][:4]) + [t_i[c]] for c in cases}
    weights = {n: float(candidate["weights"][n]) for n in names}
    t = candidate["severity_thresholds"]
    thresholds = (float(t["low_medium"]), float(t["medium_high"]), float(t["high_critical"]))
    metrics = evaluate_severity_model(both, labelled, cases, weights, thresholds)
    adopted_predicted = predict(components, cases, adopted_weights, adopted_thresholds)
    truth = [labelled[c] for c in cases]
    return {
        "status": "COMPUTED",
        "candidate_config": str(path.relative_to(ROOT)),
        "candidate_config_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "candidate": metrics,
        "macro_f1_difference_candidate_minus_adopted": paired_bootstrap_difference(
            truth, predict(both, cases, weights, thresholds), adopted_predicted),
        "decision": candidate_decision(adopted_metrics, metrics, sum(v == "High" for v in truth),
                                       float(candidate["preregistration"]["cross_validated_high_recall_for_the_rule"])),
    }


def adopted_config_check(components: dict, labelled: dict, queue: list[dict], default_w: dict,
                         key_path: Path | None = None) -> dict:
    """Score the pipeline's adopted risk configuration on the adjudicated cases (unseen by its fit), and the frozen
    candidate configuration on the same cases (pre-registered comparison)."""
    from src.pipeline.flow_triage import load_pipeline_config

    path = ROOT / load_pipeline_config(SEVERITY_PIPELINE)["artifacts"]["risk_config"]
    config = json.loads(path.read_text(encoding="utf-8"))
    names = ("P_A", "C_A", "E_X", "I_P", "T_I")
    weights = {n: float(config["weights"][n]) for n in names}
    t = config["severity_thresholds"]
    thresholds = (float(t["low_medium"]), float(t["medium_high"]), float(t["high_critical"]))
    fitted_on = config.get("fitted_from", {}).get("labels", "")
    cases = sorted(row["case_id"] for row in queue if labelled.get(row["case_id"]) is not None)
    if not cases:
        return {"status": "NO_ADJUDICATED_SEVERITY_LABELS"}
    adopted = evaluate_severity_model(components, labelled, cases, weights, thresholds)
    return {
        "status": "COMPUTED",
        "risk_config": str(path.relative_to(ROOT)),
        "risk_config_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "fitted_on": fitted_on,
        "cases": len(cases),
        "note": "Disagreement cases are the harder ones, so expect lower numbers than the cross-validated estimate.",
        "adopted": adopted,
        "v1_defaults_same_cases": evaluate_severity_model(components, labelled, cases, default_w, (0.25, 0.5, 0.75)),
        "preregistered_candidate": (candidate_check(components, labelled, cases, adopted, weights, thresholds, key_path)
                                    if key_path is not None else {"status": "NOT_RUN"}),
    }


def run_relevance(single_rater: int | None = None) -> dict:
    folder = PACK / "relevance"
    if single_rater is not None:
        try:
            rater = parse_relevance_form(read_csv(folder / f"reviewer_{single_rater}_relevance.csv"), f"reviewer {single_rater}")
        except IncompleteAnnotationError as error:
            return {"status": "AWAITING_HUMAN_ANNOTATION", "detail": str(error)}
        summary = relevance_study_single_rater(rater, read_csv(folder / "PRIVATE_conditions.csv"))
        summary["rater_form"] = f"reviewer_{single_rater}_relevance.csv"
        out = output_dir("relevance_single_rater")
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        return {"status": "COMPUTED_SINGLE_RATER", "summary": summary, "output": str(out.relative_to(ROOT))}
    try:
        r1 = parse_relevance_form(read_csv(folder / "reviewer_1_relevance.csv"), "reviewer 1")
        r2 = parse_relevance_form(read_csv(folder / "reviewer_2_relevance.csv"), "reviewer 2")
    except IncompleteAnnotationError as error:
        return {"status": "AWAITING_HUMAN_ANNOTATION", "detail": str(error)}
    summary = relevance_study(r1, r2, read_csv(folder / "PRIVATE_conditions.csv"))
    out = output_dir("relevance")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return {"status": "COMPUTED", "summary": summary, "output": str(out.relative_to(ROOT))}


def run_grounding(run: str | None) -> dict:
    from src.evaluation.grounding_metrics import grounding_study

    from src.evaluation.generation_protocol import STRICT_RUN_PREFIX, generation_settings, made_with_current_settings

    base = PACK / "grounding"

    def usable(name: str) -> bool:
        # Forms are scored only for a finished run made with the current prompts and pipeline.
        summary_path = ROOT / "results/generation_evaluation_v1" / name / "summary.json"
        return summary_path.exists() and made_with_current_settings(
            json.loads(summary_path.read_text(encoding="utf-8")), generation_settings(name.startswith(STRICT_RUN_PREFIX)))

    runs = sorted(p.name for p in base.iterdir() if p.is_dir()) if base.exists() else []
    if run is None:
        candidates = [name for name in runs if not name.startswith(STRICT_RUN_PREFIX) and usable(name)]  # strict runs: name them with --run
        if not candidates:
            return {"status": "NO_LIVE_GENERATION_RUN",
                    "detail": ("No claim forms from a finished run made with the current prompts and pipeline. Run "
                               "scripts/run_generation_evaluation_v1.py --generator gemini first; it writes the claim forms.")}
        run = candidates[-1]
    folder = base / run
    if not folder.is_dir():
        raise SystemExit(f"No grounding forms at {folder}. Available: {runs}")
    if not usable(run):
        raise SystemExit(f"Refusing {run}: its generation run is unfinished or was made with older prompts or an "
                         "older pipeline (before the LLM-only fix and pipeline v2).")
    # Rates are also computed for the RAG outputs each later condition shows (RAG + verifier, complete framework):
    # the generation run lists their generation IDs. Each item is judged once; a subset only selects items.
    generation_summary = json.loads((ROOT / "results/generation_evaluation_v1" / run / "summary.json").read_text(encoding="utf-8"))
    subsets = {name: set(block["generation_ids"]) for name, block in generation_summary.get("conditions", {}).items()
               if isinstance(block, dict) and isinstance(block.get("generation_ids"), list)}
    summary = grounding_study(read_csv(folder / "reviewer_1_claims.csv"), read_csv(folder / "reviewer_2_claims.csv"),
                              read_csv(folder / "PRIVATE_conditions.csv"), read_csv(folder / "adjudication.csv"),
                              subsets=subsets)
    summary["generation_run"] = run
    if summary["status"] == "AWAITING_HUMAN_ANNOTATION":
        return summary
    # The app shows the newest run under grounding/, so a run with the strict prompts is kept apart.
    out = output_dir("grounding_strict" if run.startswith(STRICT_RUN_PREFIX) else "grounding")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    summary["output"] = str(out.relative_to(ROOT))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=["severity", "check-severity", "relevance", "grounding"])
    parser.add_argument("--phase", choices=["pilot", "main"], default="pilot")
    parser.add_argument("--pack", choices=["auto", *sorted(SEVERITY_PACKS)], default="auto",
                        help="severity only: which pack's forms to read (auto: pilot -> v2, main -> v2-main300)")
    parser.add_argument("--evaluate-model-on-pilot", action="store_true",
                        help="severity pilot only, needs guide approval (D1f) and a frozen D2: exploratory R(x) check on adjudicated pilot labels")
    parser.add_argument("--run", default=None, help="grounding only: folder name under data/human_study_v1/grounding/")
    parser.add_argument("--single-rater", type=int, choices=[1, 2], default=None,
                        help="relevance only: analyse one reviewer's form when only one rater took part (no agreement measure)")
    args = parser.parse_args()
    pack = resolve_pack(args.pack, args.phase)
    if args.study == "severity":
        result = run_severity(args.phase, pack, args.evaluate_model_on_pilot)
    elif args.study == "check-severity":
        result = check_severity(args.phase, pack)
    elif args.study == "relevance":
        result = run_relevance(args.single_rater)
    else:
        result = run_grounding(args.run)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
