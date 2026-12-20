"""SYNTHETIC demonstration of the severity validation software (synopsis §15 workflow mechanics).

Independent human ratings have now been received for the 300-case main round. This script's generated reviewer files remain synthetic test data and are not those received reviews.

Steps exercised (real library code, nothing re-implemented):
  1  form export and import (CSV round trip with the reviewer-form columns)
  2  form validation (clean synthetic forms, then a deliberately broken copy; independence check)
  3  reviewer comparison and Cohen's kappa (src.evaluation.flow_studies.severity_agreement)
  4  disagreement detection (adjudication queue)
  5  adjudication (synthetic adjudicator) and final labels (final_labels)
  6  development/test split (split_dev_test, stratified 50/50, seed 20261211)
  7  R(x) components from the pipeline, weight/threshold fit on the development half only,
     evaluation on the test half (fit_weights_and_thresholds, evaluate_severity_model)
  8  the evaluator CLI functions end to end (check_severity, run_severity) pointed, in memory only,
     at the synthetic inputs, with its output redirected into this demo folder

Writes only under archive/not_used_in_results/severity_workflow_demo_v1/run_<timestamp>/ (refuses to overwrite). Never
writes to data/, configs/ or results/human_study_v1/. No API call; nothing saved as configuration.
"""

from __future__ import annotations

import csv
import json
import random
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.evaluation.agreement import SEVERITY_ORDER  # noqa: E402
from src.evaluation.flow_studies import (  # noqa: E402
    IncompleteAnnotationError,
    check_severity_form,
    evaluate_severity_model,
    final_labels,
    fit_weights_and_thresholds,
    parse_severity_form,
    read_csv,
    severity_agreement,
    split_dev_test,
)

KEY = ROOT / "data/human_study_v1/severity_v2_main300/PRIVATE_key.csv"
DEMO_ROOT = ROOT / "archive/not_used_in_results/severity_workflow_demo_v1"
FORM_HEADER = ["case_id", "reviewer_id", "evidence_sufficiency", "severity", "rater_confidence", "main_factor", "rationale"]
ADJUDICATION_HEADER = ["case_id", "adjudicator_id", "final_severity", "final_sufficiency", "note"]
FACTORS = ["attack_confidence", "exploitation", "impact", "persistence", "abnormality", "service"]
SYNTHETIC_IDS = ("SYNTHETIC-DEMO-A", "SYNTHETIC-DEMO-B", "SYNTHETIC-DEMO-ADJUDICATOR")
ROW_TEXT = "SYNTHETIC DEMONSTRATION ROW - not a human rating"
BANNER = ("SYNTHETIC DEMONSTRATION - not human ratings. Seeded random labels generated independently of the flows, "
          "used only to exercise the software. Every value here is meaningless as a research result and must not be "
          "reported as inter-rater agreement, Cohen's kappa between reviewers, consensus or model performance.")
SEED = 20261213
DEFAULT_WEIGHTS = {"P_A": 0.30, "C_A": 0.20, "E_X": 0.15, "I_P": 0.20, "T_I": 0.15}


def assert_demo_output(path: Path) -> Path:
    """Refuse any output location outside archive/not_used_in_results/severity_workflow_demo_v1."""
    resolved = Path(path).resolve()
    if DEMO_ROOT.resolve() not in resolved.parents and resolved != DEMO_ROOT.resolve():
        raise ValueError(f"Synthetic demonstration output must stay under {DEMO_ROOT}; refused {resolved}")
    return resolved


def synthetic_forms(case_ids: list[str], seed: int = SEED) -> tuple[list[dict], list[dict]]:
    """Two synthetic reviewer forms. Labels are random draws, not derived from any flow evidence."""
    rng = random.Random(seed)
    levels = list(SEVERITY_ORDER)
    form_a, form_b = [], []
    for case in case_ids:
        a_suff = "INSUFFICIENT" if rng.random() < 0.05 else "SUFFICIENT"
        a_sev = rng.choices(levels, weights=[0.35, 0.35, 0.22, 0.08])[0] if a_suff == "SUFFICIENT" else ""
        if a_suff == "INSUFFICIENT":
            b_suff = "INSUFFICIENT" if rng.random() < 0.5 else "SUFFICIENT"
            b_sev = rng.choice(levels) if b_suff == "SUFFICIENT" else ""
        elif rng.random() < 0.03:
            b_suff, b_sev = "INSUFFICIENT", ""
        else:
            b_suff = "SUFFICIENT"
            index = levels.index(a_sev)
            b_sev = a_sev if rng.random() < 0.75 else levels[min(3, max(0, index + rng.choice((-1, 1))))]
        for form, reviewer, suff, sev in ((form_a, SYNTHETIC_IDS[0], a_suff, a_sev), (form_b, SYNTHETIC_IDS[1], b_suff, b_sev)):
            form.append({"case_id": case, "reviewer_id": reviewer, "evidence_sufficiency": suff, "severity": sev,
                         "rater_confidence": rng.choice(["LOW", "MODERATE", "HIGH"]),
                         "main_factor": rng.choice(FACTORS) if suff == "SUFFICIENT" else "",
                         "rationale": ROW_TEXT})
    return form_a, form_b


def synthetic_adjudication(queue: list[dict], case_ids: list[str], seed: int = SEED) -> list[dict]:
    """Synthetic adjudicator: for each disagreement, picks one of the two synthetic answers at random."""
    rng = random.Random(seed + 1)
    queued = {row["case_id"]: row for row in queue}
    rows = []
    for case in case_ids:
        row = {"case_id": case, "adjudicator_id": "", "final_severity": "", "final_sufficiency": "", "note": ""}
        if case in queued:
            sufficiency, severity = queued[case][rng.choice(("reviewer_1", "reviewer_2"))].split("/")
            row.update({"adjudicator_id": SYNTHETIC_IDS[2], "final_sufficiency": sufficiency,
                        "final_severity": severity if sufficiency == "SUFFICIENT" else "", "note": ROW_TEXT})
        rows.append(row)
    return rows


def write_csv(path: Path, header: list[str], rows: list[dict]) -> None:
    with assert_demo_output(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def dump(path: Path, payload: dict) -> None:
    assert_demo_output(path).write_text(json.dumps({"banner": BANNER, **payload}, indent=2, default=str), encoding="utf-8")


def main() -> None:
    import evaluate_flow_human_study_v1 as evaluator

    out = assert_demo_output(DEMO_ROOT / datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / "synthetic_inputs"
    inputs.mkdir()
    (inputs / "SYNTHETIC_NOT_HUMAN.txt").write_text(BANNER + "\n", encoding="utf-8")
    case_ids = [row["case_id"] for row in read_csv(KEY) if row["phase"] == "main"]

    # 1  export and import
    form_a, form_b = synthetic_forms(case_ids)
    write_csv(inputs / "reviewer_1_main.csv", FORM_HEADER, form_a)
    write_csv(inputs / "reviewer_2_main.csv", FORM_HEADER, form_b)
    round_trip = read_csv(inputs / "reviewer_1_main.csv") == form_a and read_csv(inputs / "reviewer_2_main.csv") == form_b
    dump(out / "step_1_export_import.json", {"rows_per_form": len(form_a), "columns": FORM_HEADER, "round_trip_identical": round_trip})

    # 2  validation: clean forms, then a deliberately broken copy
    clean = {name: check_severity_form(read_csv(inputs / f"{name}_main.csv"), case_ids) for name in ("reviewer_1", "reviewer_2")}
    broken = [dict(row) for row in form_a]
    broken[0].update(evidence_sufficiency="SUFFICIENT", severity="")
    broken[1]["case_id"] = "SEV-NOT-IN-PHASE"
    broken[2]["rater_confidence"] = "VERY"
    broken[4] = dict(broken[3])
    broken_report = check_severity_form(broken, case_ids)
    try:
        parse_severity_form(broken, "broken synthetic copy")
        parse_refused = None
    except IncompleteAnnotationError as error:
        parse_refused = str(error)
    r1 = parse_severity_form(read_csv(inputs / "reviewer_1_main.csv"), "synthetic reviewer A")
    r2 = parse_severity_form(read_csv(inputs / "reviewer_2_main.csv"), "synthetic reviewer B")
    try:
        severity_agreement(r1, r1)
        same_rater_refused = None
    except ValueError as error:
        same_rater_refused = str(error)
    dump(out / "step_2_validation.json", {
        "clean_forms": {k: {"errors": len(v["errors"]), "warnings": len(v["warnings"])} for k, v in clean.items()},
        "broken_copy_changes": ["row 1: SUFFICIENT with blank severity", "row 2: case ID not in this phase",
                                "row 3: invalid rater_confidence", "row 5: duplicate of row 4"],
        "broken_copy_errors": broken_report["errors"], "broken_copy_warnings": broken_report["warnings"],
        "parse_refused_broken_copy": parse_refused, "same_reviewer_in_both_forms_refused": same_rater_refused})

    # 3, 4  comparison, kappa and disagreement detection
    agreement, queue = severity_agreement(r1, r2)
    dump(out / "step_3_comparison_kappa.json", {"synthetic_agreement_statistics": agreement})
    write_csv(out / "step_4_disagreements.csv", ["case_id", "reviewer_1", "reviewer_2"], queue)

    # 5  adjudication and final labels
    adjudication = synthetic_adjudication(queue, case_ids)
    write_csv(inputs / "adjudication_main.csv", ADJUDICATION_HEADER, adjudication)
    try:
        final_labels(r1, r2, [{**row, "adjudicator_id": ""} for row in adjudication])
        blank_adjudication_refused = None
    except IncompleteAnnotationError as error:
        blank_adjudication_refused = str(error)
    labels = final_labels(r1, r2, read_csv(inputs / "adjudication_main.csv"))
    write_csv(out / "step_5_final_labels.csv", ["case_id", "final_label", "source"],
              [{"case_id": c, "final_label": v or "INSUFFICIENT", "source": "adjudicated" if c in {q["case_id"] for q in queue} else "agreed"}
               for c, v in labels.items()])
    labelled = {c: v for c, v in labels.items() if v is not None}

    # 6  split
    dev, test = split_dev_test(labelled)
    dump(out / "step_6_split.json", {"labelled": len(labelled), "insufficient": sum(v is None for v in labels.values()),
                                     "development": len(dev), "test": len(test), "overlap": len(set(dev) & set(test)),
                                     "blank_adjudication_refused": blank_adjudication_refused,
                                     "rule": "stratified 50/50 by final label, seed 20261211"})

    # 7  components, fit on development half, evaluate on test half
    components = evaluator.components_for_cases(sorted(labelled), KEY)
    fitted = fit_weights_and_thresholds(components, labelled, dev)
    dump(out / "step_7_fit_and_evaluate.json", {
        "note": "Fitted values are a software demonstration on random labels; they are NOT written to configs/ and must not be used.",
        "default_config_test_half": evaluate_severity_model(components, labelled, test, DEFAULT_WEIGHTS, (0.25, 0.5, 0.75)),
        "fitted_on_development_half": fitted,
        "fitted_config_test_half": evaluate_severity_model(components, labelled, test, fitted["weights"], fitted["thresholds"])})

    # 8  evaluator end to end, pointed (in memory only) at the synthetic inputs, output redirected here
    evaluator.SEVERITY_PACKS["synthetic-demo"] = {"key": KEY, "forms": inputs, "adjudication": inputs / "adjudication_main.csv"}
    evaluator.OUT = out / "evaluator_end_to_end"
    evaluator.OUT.mkdir()
    (evaluator.OUT / "SYNTHETIC_NOT_HUMAN.txt").write_text(BANNER + "\n", encoding="utf-8")
    end_to_end = {"check_severity": evaluator.check_severity("main", "synthetic-demo"),
                  "run_severity": evaluator.run_severity("main", "synthetic-demo")}
    dump(out / "step_8_evaluator_end_to_end.json", end_to_end)

    summary = {
        "steps_completed": 8, "cases": len(case_ids), "seed": SEED,
        "reviewer_ids": list(SYNTHETIC_IDS), "form_round_trip_identical": round_trip,
        "clean_form_errors": sum(len(v["errors"]) for v in clean.values()),
        "broken_copy_errors_detected": len(broken_report["errors"]),
        "disagreements_detected": len(queue), "labelled": len(labelled),
        "development": len(dev), "test": len(test),
        "evaluator_status": end_to_end["run_severity"]["status"],
        "evaluator_model_evaluation_status": end_to_end["run_severity"].get("model_evaluation", {}).get("status"),
        "values_are_research_results": False,
    }
    dump(out / "summary.json", summary)
    (out / "README.md").write_text(
        f"# Severity workflow demonstration (SYNTHETIC)\n\n**{BANNER}**\n\n"
        "Produced by `scripts/run_severity_workflow_demo_v1.py`. Reviewer IDs are SYNTHETIC-DEMO-A/B and every row's "
        f"rationale reads \"{ROW_TEXT}\". The files show that each software step runs; read `summary.json` for what ran.\n\n"
        "| Step | File |\n|---|---|\n| 1 export/import | step_1_export_import.json |\n| 2 validation | step_2_validation.json |\n"
        "| 3 comparison, kappa | step_3_comparison_kappa.json |\n| 4 disagreements | step_4_disagreements.csv |\n"
        "| 5 adjudication, final labels | synthetic_inputs/adjudication_main.csv, step_5_final_labels.csv |\n"
        "| 6 development/test split | step_6_split.json |\n| 7 fit on development, evaluate on test | step_7_fit_and_evaluate.json |\n"
        "| 8 evaluator end to end | step_8_evaluator_end_to_end.json, evaluator_end_to_end/ |\n", encoding="utf-8")
    print(json.dumps({"output": str(out.relative_to(ROOT)), **summary}, indent=2))


if __name__ == "__main__":
    main()
