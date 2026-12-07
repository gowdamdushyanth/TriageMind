"""Fail-closed evaluation of mapping-confidence screening after adjudication.

This tool evaluates a confidence screen, not operational severity. It requires
two independent reviewer labels and an adjudicated final label per case and
refuses family leakage, blank labels, and output overwrites.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/attack_mapping_abstention_v1.json"
REQUIRED = {
    "case_id", "source_family_id", "split", "condition_id", "generation_status",
    "model_mapping_id", "model_confidence", "model_abstained",
    "reviewer1_sufficient_evidence", "reviewer1_mapping_supported", "reviewer1_rationale",
    "reviewer2_sufficient_evidence", "reviewer2_mapping_supported", "reviewer2_rationale",
    "adjudicated_sufficient_evidence", "adjudicated_mapping_supported", "adjudication_rationale",
}


def yes_no(value: str, field: str) -> bool:
    normalized = value.strip().upper()
    if normalized not in {"YES", "NO"}:
        raise ValueError(f"{field} must be YES or NO")
    return normalized == "YES"


def validate_rows(rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError("No annotation rows; blank templates cannot be evaluated")
    missing = REQUIRED - set(rows[0])
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    seen: set[tuple[str, str]] = set()
    family_splits: dict[str, set[str]] = defaultdict(set)
    case_split: dict[str, str] = {}
    for number, row in enumerate(rows, start=2):
        for col in REQUIRED:
            if col not in row:
                raise ValueError(f"Row {number}: missing field {col}")
        case, family, split, condition = (row[k].strip() for k in ("case_id", "source_family_id", "split", "condition_id"))
        if not case or not family or not condition:
            raise ValueError(f"Row {number}: case, family, and condition are required")
        if split not in {"development", "evaluation"}:
            raise ValueError(f"Row {number}: split must be development or evaluation")
        key = (case, condition)
        if key in seen:
            raise ValueError(f"Duplicate case/condition row: {key}")
        seen.add(key)
        if case in case_split and case_split[case] != split:
            raise ValueError(f"Case crosses development/evaluation split: {case}")
        case_split[case] = split
        family_splits[family].add(split)
        if row["generation_status"].strip() not in {"OK", "ERROR"}:
            raise ValueError(f"Row {number}: generation_status must be OK or ERROR")
        for reviewer in ("reviewer1", "reviewer2"):
            sufficient = yes_no(row[f"{reviewer}_sufficient_evidence"], f"{reviewer}_sufficient_evidence")
            supported = row[f"{reviewer}_mapping_supported"].strip().upper()
            if supported not in {"YES", "NO", "NA"}:
                raise ValueError(f"Row {number}: {reviewer}_mapping_supported must be YES, NO, or NA")
            if sufficient and supported not in {"YES", "NO"}:
                raise ValueError(f"Row {number}: sufficient evidence requires a mapping support judgement")
            if not row[f"{reviewer}_rationale"].strip():
                raise ValueError(f"Row {number}: {reviewer} rationale is required")
        sufficient = yes_no(row["adjudicated_sufficient_evidence"], "adjudicated_sufficient_evidence")
        supported = row["adjudicated_mapping_supported"].strip().upper()
        if sufficient and supported not in {"YES", "NO"}:
            raise ValueError(f"Row {number}: sufficient case requires adjudicated mapping support YES/NO")
        if not sufficient and supported != "NO":
            raise ValueError(f"Row {number}: insufficient case must not be marked as a supported mapping")
        if not row["adjudication_rationale"].strip():
            raise ValueError(f"Row {number}: adjudication rationale is required")
        if row["generation_status"].strip() == "OK":
            abstained = yes_no(row["model_abstained"], "model_abstained")
            confidence = row["model_confidence"].strip()
            mapping_id = row["model_mapping_id"].strip()
            if abstained and (confidence or mapping_id):
                raise ValueError(f"Row {number}: an abstaining output must not include mapping/confidence")
            if not abstained:
                try:
                    score = float(confidence)
                except ValueError as exc:
                    raise ValueError(f"Row {number}: non-abstaining output requires numeric confidence") from exc
                if not np.isfinite(score) or not 0 <= score <= 1 or not mapping_id:
                    raise ValueError(f"Row {number}: invalid confidence or missing mapping ID")
        else:
            if row["model_mapping_id"].strip() or row["model_confidence"].strip():
                raise ValueError(f"Row {number}: failed generation cannot contain output mapping/confidence")
    crossing = sorted(f for f, splits in family_splits.items() if len(splits) > 1)
    if crossing:
        raise ValueError(f"Source families cross splits: {crossing}")
    if {r["split"].strip() for r in rows} != {"development", "evaluation"}:
        raise ValueError("Both development and evaluation partitions are required")
    by_condition: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        by_condition[row["condition_id"].strip()].add(row["split"].strip())
    if any(splits != {"development", "evaluation"} for splits in by_condition.values()):
        raise ValueError("Every condition must contain both development and evaluation rows")


def ece(scores: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    total = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        mask = (scores >= lo) & ((scores <= hi) if i == bins - 1 else (scores < hi))
        if mask.any():
            total += float(mask.mean()) * abs(float(scores[mask].mean()) - float(labels[mask].mean()))
    return total


def choose_threshold(rows: list[dict[str, str]], minimum_coverage: float) -> dict | None:
    completed = [r for r in rows if r["generation_status"].strip() == "OK"]
    if not completed:
        return None
    thresholds = sorted({0.0, 1.0, *(float(r["model_confidence"]) for r in completed if r["model_confidence"].strip())})
    feasible = []
    for threshold in thresholds:
        accepted = [r for r in completed if not yes_no(r["model_abstained"], "model_abstained") and float(r["model_confidence"]) >= threshold]
        coverage = len(accepted) / len(completed)
        if not accepted or coverage < minimum_coverage:
            continue
        errors = sum(not (yes_no(r["adjudicated_sufficient_evidence"], "adjudicated_sufficient_evidence") and r["adjudicated_mapping_supported"].strip().upper() == "YES") for r in accepted)
        feasible.append((errors / len(accepted), -coverage, threshold, coverage, len(accepted)))
    if not feasible:
        return None
    risk, neg_coverage, threshold, coverage, accepted_count = min(feasible)
    return {"threshold": threshold, "coverage_development": coverage, "accepted_development": accepted_count, "selective_mapping_error_development": risk}


def evaluate(rows: list[dict[str, str]], *, min_coverage: float, reference_threshold: float, bins: int = 15) -> dict:
    validate_rows(rows)
    conditions = sorted({r["condition_id"].strip() for r in rows})
    output = {}
    for condition in conditions:
        subset = [r for r in rows if r["condition_id"].strip() == condition]
        development = [r for r in subset if r["split"].strip() == "development"]
        evaluation = [r for r in subset if r["split"].strip() == "evaluation"]
        selected = choose_threshold(development, min_coverage)
        condition_result = {"development_cases":len(development),"evaluation_cases":len(evaluation),"selected_development_threshold":selected,"fixed_provisional_threshold":reference_threshold,"fixed_threshold_status":"UNVALIDATED_ENGINEERING_DEFAULT","partitions":{}}
        for name, threshold in (("fixed_0_70", reference_threshold), ("development_selected", selected["threshold"] if selected else None)):
            item = {"threshold":threshold,"partitions":{}}
            for split, group in (("development",development),("evaluation",evaluation)):
                completed=[r for r in group if r["generation_status"].strip()=="OK"]
                emitted=[r for r in completed if not yes_no(r["model_abstained"],"model_abstained")]
                if threshold is None or not completed:
                    item["partitions"][split]={"generation_errors":sum(r["generation_status"].strip()=="ERROR" for r in group),"completed":len(completed),"quality_metrics":"NOT_AVAILABLE"}
                    continue
                accepted=[r for r in completed if not yes_no(r["model_abstained"],"model_abstained") and float(r["model_confidence"])>=threshold]
                successes=np.asarray([yes_no(r["adjudicated_sufficient_evidence"],"adjudicated_sufficient_evidence") and r["adjudicated_mapping_supported"].strip().upper()=="YES" for r in accepted],dtype=bool)
                insufficient=[r for r in completed if not yes_no(r["adjudicated_sufficient_evidence"],"adjudicated_sufficient_evidence")]
                held_ids={(r["case_id"].strip(),r["condition_id"].strip()) for r in completed if yes_no(r["model_abstained"],"model_abstained") or (r["model_confidence"].strip() and float(r["model_confidence"])<threshold)}
                insuff_held=sum((r["case_id"].strip(),r["condition_id"].strip()) in held_ids for r in insufficient)
                sufficient=[r for r in completed if yes_no(r["adjudicated_sufficient_evidence"],"adjudicated_sufficient_evidence")]
                unnecessary=sum((r["case_id"].strip(),r["condition_id"].strip()) in held_ids for r in sufficient)
                emitted_scores=np.asarray([float(r["model_confidence"]) for r in emitted],dtype=float)
                emitted_success=np.asarray([yes_no(r["adjudicated_sufficient_evidence"],"adjudicated_sufficient_evidence") and r["adjudicated_mapping_supported"].strip().upper()=="YES" for r in emitted],dtype=float)
                item["partitions"][split]={"generation_errors":sum(r["generation_status"].strip()=="ERROR" for r in group),"completed":len(completed),"model_emitted_mapping":len(emitted),"accepted_by_screen":len(accepted),"held_by_abstention_or_threshold":len(held_ids),"coverage_of_completed_generations":len(accepted)/len(completed),"accepted_mapping_error":(1-float(successes.mean())) if len(successes) else None,"appropriate_hold_rate_for_insufficient_cases":(insuff_held/len(insufficient)) if insufficient else None,"unnecessary_hold_rate_for_sufficient_cases":(unnecessary/len(sufficient)) if sufficient else None,"mapping_confidence_brier_on_emitted":float(np.mean((emitted_scores-emitted_success)**2)) if len(emitted_scores) else None,"mapping_confidence_ece_15_on_emitted":ece(emitted_scores,emitted_success,bins) if len(emitted_scores) else None}
            item["evaluation_is_locked_once_only"] = True
            condition_result["partitions"][name]=item
        output[condition]=condition_result
    return {"status":"ADJUDICATED_MAPPING_CONFIDENCE_EVALUATION","metric_scope":"ATT&CK mapping confidence only; never severity","minimum_coverage":min_coverage,"results":output}


def main() -> int:
    config=json.loads(CONFIG.read_text(encoding="utf-8"))
    parser=argparse.ArgumentParser()
    parser.add_argument("--input-csv",required=True)
    parser.add_argument("--output-directory",default=config["output_directory"])
    args=parser.parse_args()
    output=Path(args.output_directory)
    if not output.is_absolute(): output=ROOT/output
    if output.exists(): raise FileExistsError(f"Refusing to overwrite: {output}")
    with Path(args.input_csv).open(encoding="utf-8-sig",newline="") as stream: rows=list(csv.DictReader(stream))
    result=evaluate(rows,min_coverage=float(config["development_threshold_selection"]["minimum_coverage"]),reference_threshold=float(config["reference_threshold"]),bins=int(config["ece_bins"]))
    output.mkdir(parents=True)
    (output/"metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(output),"condition_count":len(result["results"]),"status":result["status"]},indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
