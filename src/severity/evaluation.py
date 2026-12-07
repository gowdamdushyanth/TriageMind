"""Agreement, evidence-sufficiency, and adjudication-queue helpers."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.severity.rubric import (
    CONFIDENCE_LEVELS,
    EVIDENCE_STATES,
    IMPACT_DIMENSIONS,
    IMPACT_LEVELS,
    SEVERITY_LABELS,
    calculate_research_risk_index,
    validate_severity_label,
)


REQUIRED_COLUMNS = {
    "case_id",
    "severity",
    "evidence_sufficiency",
    "rationale",
    "confidence_level",
    "likelihood_rating_0_4",
    "impact_rating_0_4",
    "likelihood_evidence_ids",
    "impact_evidence_ids",
}
COMMON_EVIDENCE_FIELDS = (
    "source_dataset",
    "source_version",
    "record_granularity",
    "source_record_id",
    "source_reference",
    "evidence_packet_reference",
    "evidence_items_file_reference",
    "available_evidence_ids",
    "evidence_summary",
    "packet_limitations",
    "attribution",
    "source_label_handling",
)
SUFFICIENCY_VALUES = {"SUFFICIENT", "INSUFFICIENT"}


def read_review_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Review file has no header: {path}")
        missing = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        rows = list(reader)
    ids = [row["case_id"].strip() for row in rows]
    if any(not value for value in ids):
        raise ValueError(f"Review file has a blank case_id: {path}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Review file has duplicate case_id values: {path}")
    return rows


def _kappa(actual: list[str], predicted: list[str], labels: tuple[str, ...], weighted: bool = False) -> float | None:
    if not actual:
        return None
    n = len(actual)
    actual_counts = Counter(actual)
    predicted_counts = Counter(predicted)
    if weighted:
        denominator = float((len(labels) - 1) ** 2)
        if denominator == 0:
            return None
        observed_disagreement = sum(
            ((labels.index(a) - labels.index(p)) ** 2 / denominator)
            for a, p in zip(actual, predicted)
        ) / n
        expected_disagreement = 0.0
        for a in labels:
            for p in labels:
                weight = (labels.index(a) - labels.index(p)) ** 2 / denominator
                expected_disagreement += (
                    actual_counts[a] * predicted_counts[p] * weight / (n * n)
                )
        if expected_disagreement == 0:
            return None
        return 1.0 - observed_disagreement / expected_disagreement

    observed = sum(a == p for a, p in zip(actual, predicted)) / n
    expected = sum(actual_counts[label] * predicted_counts[label] for label in labels) / (n * n)
    if expected == 1.0:
        return None
    return (observed - expected) / (1.0 - expected)


def _confusion(actual: list[str], predicted: list[str]) -> dict[str, dict[str, int]]:
    matrix = {a: {p: 0 for p in SEVERITY_LABELS} for a in SEVERITY_LABELS}
    for a, p in zip(actual, predicted):
        matrix[a][p] += 1
    return matrix


def _agreement_summary(
    case_ids: list[str],
    reviewer_1: dict[str, dict[str, str]],
    reviewer_2: dict[str, dict[str, str]],
    decisions: dict[str, tuple[tuple[str, str, bool], tuple[str, str, bool]]],
) -> dict[str, Any]:
    """Summarize sufficiency and severity agreement for a fixed case subset."""

    complete = [case_id for case_id in case_ids if decisions[case_id][0][2] and decisions[case_id][1][2]]
    jointly_sufficient = [
        case_id for case_id in complete
        if decisions[case_id][0][0] == decisions[case_id][1][0] == "SUFFICIENT"
        and reviewer_1[case_id]["severity"].strip()
        and reviewer_2[case_id]["severity"].strip()
    ]
    suff_1 = [decisions[case_id][0][0] for case_id in complete]
    suff_2 = [decisions[case_id][1][0] for case_id in complete]
    labels_1 = [validate_severity_label(reviewer_1[case_id]["severity"]) for case_id in jointly_sufficient]
    labels_2 = [validate_severity_label(reviewer_2[case_id]["severity"]) for case_id in jointly_sufficient]
    return {
        "case_count": len(case_ids),
        "complete_paired_sufficiency_decisions": len(complete),
        "incomplete_paired_reviews": len(case_ids) - len(complete),
        "insufficient_evidence_decisions": {
            "reviewer_1": sum(decisions[case_id][0][0] == "INSUFFICIENT" for case_id in complete),
            "reviewer_2": sum(decisions[case_id][1][0] == "INSUFFICIENT" for case_id in complete),
            "raw_agreement": sum(a == b for a, b in zip(suff_1, suff_2)) / len(suff_1) if suff_1 else None,
            "cohen_kappa": _kappa(suff_1, suff_2, ("SUFFICIENT", "INSUFFICIENT")),
        },
        "complete_paired_severity_ratings": len(jointly_sufficient),
        "severity_agreement_on_jointly_sufficient_pairs": {
            "raw_agreement": sum(a == b for a, b in zip(labels_1, labels_2)) / len(labels_1) if labels_1 else None,
            "cohen_kappa": _kappa(labels_1, labels_2, SEVERITY_LABELS),
            "quadratic_weighted_cohen_kappa": _kappa(labels_1, labels_2, SEVERITY_LABELS, weighted=True),
            "confusion_matrix_reviewer1_rows_reviewer2_columns": _confusion(labels_1, labels_2),
            "support": {label: {"reviewer_1": labels_1.count(label), "reviewer_2": labels_2.count(label)} for label in SEVERITY_LABELS},
        },
    }


def _validate_row(
    row: dict[str, str],
    reviewer: str,
    evidence_ids_by_case: dict[str, set[str]] | None = None,
) -> tuple[str, str, bool]:
    status = row["evidence_sufficiency"].strip().upper()
    severity = row["severity"].strip()
    if status and status not in SUFFICIENCY_VALUES:
        raise ValueError(f"{reviewer} has invalid evidence_sufficiency for {row['case_id']}.")
    if severity:
        severity = validate_severity_label(severity)
    if status == "INSUFFICIENT" and severity:
        raise ValueError(f"{reviewer} must leave severity blank for insufficient evidence.")
    if not status and severity:
        raise ValueError(f"{reviewer} cannot assign severity before marking evidence sufficiency for {row['case_id']}.")
    complete = bool(status)
    confidence = row.get("confidence_level", "").strip().upper()
    if confidence and confidence not in CONFIDENCE_LEVELS:
        raise ValueError(f"{reviewer} has invalid confidence_level for {row['case_id']}.")
    if not confidence or not row.get("rationale", "").strip():
        complete = False
    if status == "SUFFICIENT" and not severity:
        complete = False
    if status == "INSUFFICIENT" and not row.get("missing_information", "").strip():
        complete = False

    dimension_evidence = False
    available_evidence_ids: set[str] = set()
    packet_json = row.get("evidence_items_json", "").strip()
    if packet_json:
        try:
            packet_items = json.loads(packet_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{reviewer} has invalid evidence_items_json for {row['case_id']}.") from exc
        if not isinstance(packet_items, list):
            raise ValueError(f"{reviewer} evidence_items_json must be a list for {row['case_id']}.")
        available_evidence_ids = {
            str(item["evidence_id"])
            for item in packet_items
            if isinstance(item, dict) and item.get("evidence_id")
        }
    else:
        available_evidence_ids = {
            part.strip()
            for part in row.get("available_evidence_ids", "").replace(",", ";").split(";")
            if part.strip()
        }
        if len(available_evidence_ids) != len(
            [part for part in row.get("available_evidence_ids", "").replace(",", ";").split(";") if part.strip()]
        ):
            raise ValueError(f"{reviewer} has duplicate available evidence IDs for {row['case_id']}.")
    if not available_evidence_ids:
        complete = False
    if evidence_ids_by_case is not None:
        expected_ids = evidence_ids_by_case.get(row["case_id"].strip(), set())
        if available_evidence_ids != expected_ids:
            raise ValueError(
                f"{reviewer} available evidence IDs do not match the evidence-items file for {row['case_id']}."
            )

    def check_refs(raw_refs: str, field: str) -> None:
        refs = {part.strip() for part in raw_refs.replace(";", ",").split(",") if part.strip()}
        if refs and not available_evidence_ids:
            raise ValueError(f"{reviewer} supplied {field}, but the row has no parseable evidence items for {row['case_id']}.")
        unknown_refs = refs - available_evidence_ids
        if unknown_refs:
            raise ValueError(f"{reviewer} supplied unknown evidence IDs in {field} for {row['case_id']}: {sorted(unknown_refs)}")

    likelihood = row.get("likelihood_rating_0_4", "").strip()
    likelihood_refs = row.get("likelihood_evidence_ids", "").strip()
    impact = row.get("impact_rating_0_4", "").strip()
    impact_refs = row.get("impact_evidence_ids", "").strip()
    if status == "INSUFFICIENT" and any((likelihood, likelihood_refs, impact, impact_refs)):
        raise ValueError(f"{reviewer} must leave numeric risk ratings blank for insufficient evidence.")
    if not status and any((likelihood, likelihood_refs, impact, impact_refs)):
        raise ValueError(f"{reviewer} cannot enter numeric risk ratings before evidence sufficiency for {row['case_id']}.")

    # `abnormality` is an explicit synopsis factor in the GUIDE alert package.
    # Keep it optional so earlier 14-dimension packs remain evaluable.
    dimensions = (*IMPACT_DIMENSIONS, "abnormality") if "abnormality_status" in row else IMPACT_DIMENSIONS
    for dimension in dimensions:
        state_key = f"{dimension}_status"
        level_key = f"{dimension}_level"
        refs_key = f"{dimension}_evidence_ids"
        state = row.get(state_key, "").strip().upper()
        level = row.get(level_key, "").strip().upper()
        refs = row.get(refs_key, "").strip()
        check_refs(refs, refs_key)
        if not state:
            complete = False
            continue
        if state not in EVIDENCE_STATES:
            raise ValueError(f"{reviewer} has invalid {state_key} for {row['case_id']}.")
        if state in {"SUPPORTED", "NO_IMPACT_EVIDENCED"}:
            allowed = IMPACT_LEVELS if state == "NO_IMPACT_EVIDENCED" else IMPACT_LEVELS[1:]
            if level and level not in allowed:
                raise ValueError(f"{reviewer} has invalid {level_key} for {row['case_id']}.")
            if not level or not refs:
                complete = False
            if state == "NO_IMPACT_EVIDENCED" and level and level != "NONE":
                raise ValueError(f"{reviewer} must use NONE for {state_key}=NO_IMPACT_EVIDENCED.")
            dimension_evidence = dimension_evidence or bool(refs)
        elif level:
            raise ValueError(f"{reviewer} must leave {level_key} blank when {state_key} is {state}.")

    for rating_key, ref_key in (
        ("likelihood_rating_0_4", "likelihood_evidence_ids"),
        ("impact_rating_0_4", "impact_evidence_ids"),
    ):
        raw_rating = row.get(rating_key, "").strip()
        rating_refs = row.get(ref_key, "").strip()
        check_refs(rating_refs, ref_key)
        if raw_rating:
            try:
                numeric = int(raw_rating)
            except ValueError as exc:
                raise ValueError(f"{reviewer} has invalid {rating_key} for {row['case_id']}.") from exc
            if str(numeric) != raw_rating or not 0 <= numeric <= 4:
                raise ValueError(f"{reviewer} has invalid {rating_key} for {row['case_id']}.")
            if not rating_refs:
                complete = False
        elif rating_refs:
            raise ValueError(f"{reviewer} supplied {ref_key} without {rating_key} for {row['case_id']}.")

    if status == "SUFFICIENT" and not dimension_evidence:
        complete = False
    if status == "SUFFICIENT" and not all((likelihood, likelihood_refs, impact, impact_refs)):
        complete = False
    if status == "SUFFICIENT" and available_evidence_ids:
        rationale = row.get("rationale", "")
        if not any(evidence_id in rationale for evidence_id in available_evidence_ids):
            complete = False
    return status, severity, complete


def evaluate_review_pair(
    reviewer_1_rows: list[dict[str, str]],
    reviewer_2_rows: list[dict[str, str]],
    *,
    evidence_ids_by_case: dict[str, set[str]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, str]], list[dict[str, str]]]:
    """Validate paired files and return metrics, adjudication queue, risk scores."""

    r1 = {row["case_id"].strip(): row for row in reviewer_1_rows}
    r2 = {row["case_id"].strip(): row for row in reviewer_2_rows}
    if set(r1) != set(r2):
        raise ValueError("Reviewer files must contain exactly the same case IDs.")

    for rows, reviewer_name in ((reviewer_1_rows, "Reviewer 1"), (reviewer_2_rows, "Reviewer 2")):
        ids = [row["case_id"].strip() for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{reviewer_name} has duplicate case IDs.")
    common_fields = ("case_id", *COMMON_EVIDENCE_FIELDS)
    for case_id in r1:
        for field in common_fields:
            if field in r1[case_id] or field in r2[case_id]:
                if r1[case_id].get(field, "") != r2[case_id].get(field, ""):
                    raise ValueError(f"Evidence context differs between reviewers for {case_id} ({field}).")

    decisions: dict[str, tuple[tuple[str, str, bool], tuple[str, str, bool]]] = {}
    for case_id in r1:
        decisions[case_id] = (
            _validate_row(r1[case_id], "Reviewer 1", evidence_ids_by_case),
            _validate_row(r2[case_id], "Reviewer 2", evidence_ids_by_case),
        )

    complete_sufficiency = [
        case_id
        for case_id, pair in decisions.items()
        if pair[0][2] and pair[1][2]
    ]
    complete_severity = [
        case_id
        for case_id in complete_sufficiency
        if decisions[case_id][0][0] == decisions[case_id][1][0] == "SUFFICIENT"
        and r1[case_id]["severity"].strip()
        and r2[case_id]["severity"].strip()
    ]
    labels_1 = [validate_severity_label(r1[c]["severity"]) for c in complete_severity]
    labels_2 = [validate_severity_label(r2[c]["severity"]) for c in complete_severity]
    suff_1 = [decisions[c][0][0] for c in complete_sufficiency]
    suff_2 = [decisions[c][1][0] for c in complete_sufficiency]
    score_rows: list[dict[str, str]] = []
    for case_id in sorted(r1):
        for reviewer, row, status in (
            ("reviewer_1", r1[case_id], decisions[case_id][0][0]),
            ("reviewer_2", r2[case_id], decisions[case_id][1][0]),
        ):
            row_index = 0 if reviewer == "reviewer_1" else 1
            row_complete = decisions[case_id][row_index][2]
            score = calculate_research_risk_index(
                row["likelihood_rating_0_4"],
                row["impact_rating_0_4"],
                evidence_sufficient=status == "SUFFICIENT" and row_complete,
                likelihood_evidence_ids=row["likelihood_evidence_ids"],
                impact_evidence_ids=row["impact_evidence_ids"],
            )
            score_rows.append(
                {
                    "case_id": case_id,
                    "source_dataset": row.get("source_dataset", ""),
                    "reviewer": reviewer,
                    "risk_index_0_100": "" if score is None else f"{score:.1f}",
                    "score_interpretation": "unvalidated impact×likelihood index; not a probability or severity label",
                }
            )

    queue: list[dict[str, str]] = []
    for case_id in sorted(r1):
        decision_1, decision_2 = decisions[case_id]
        s1, s2 = decision_1[0], decision_2[0]
        label1 = r1[case_id]["severity"].strip().upper()
        label2 = r2[case_id]["severity"].strip().upper()
        if not decision_1[2] or not decision_2[2]:
            status = "INCOMPLETE_REVIEW"
        elif s1 == s2 == "INSUFFICIENT":
            status = "BOTH_INSUFFICIENT"
        elif s1 == s2 == "SUFFICIENT" and label1 == label2:
            status = "AGREEMENT_REVIEW"
        else:
            status = "ADJUDICATION_REQUIRED"
        context = {key: r1[case_id].get(key, "") for key in common_fields}
        queue.append(
            {
                "case_id": case_id,
                **context,
                "reviewer_1_evidence_sufficiency": s1,
                "reviewer_1_severity": label1,
                "reviewer_1_confidence": r1[case_id].get("confidence_level", ""),
                "reviewer_1_rationale": r1[case_id].get("rationale", ""),
                "reviewer_1_missing_information": r1[case_id].get("missing_information", ""),
                "reviewer_2_evidence_sufficiency": s2,
                "reviewer_2_severity": label2,
                "reviewer_2_confidence": r2[case_id].get("confidence_level", ""),
                "reviewer_2_rationale": r2[case_id].get("rationale", ""),
                "reviewer_2_missing_information": r2[case_id].get("missing_information", ""),
                "preliminary_status": status,
                "adjudicator_final_severity": "",
                "adjudication_explanation": "",
                "adjudication_status": "UNRESOLVED",
            }
        )

    by_source: dict[str, Any] = {}
    source_names = sorted({r1[case_id].get("source_dataset", "UNKNOWN") or "UNKNOWN" for case_id in r1})
    for source_name in source_names:
        case_ids = [case_id for case_id in r1 if (r1[case_id].get("source_dataset", "UNKNOWN") or "UNKNOWN") == source_name]
        by_source[source_name] = _agreement_summary(case_ids, r1, r2, decisions)

    metrics: dict[str, Any] = {
        "status": "completed" if len(complete_sufficiency) == len(r1) else "partial",
        "sampled_case_count": len(r1),
        "complete_paired_sufficiency_decisions": len(complete_sufficiency),
        "complete_paired_severity_ratings": len(complete_severity),
        "incomplete_paired_reviews": len(r1) - len(complete_sufficiency),
        "insufficient_evidence_decisions": {
            "reviewer_1": sum(decisions[c][0][0] == "INSUFFICIENT" for c in complete_sufficiency),
            "reviewer_2": sum(decisions[c][1][0] == "INSUFFICIENT" for c in complete_sufficiency),
            "raw_agreement": (
                sum(a == b for a, b in zip(suff_1, suff_2)) / len(suff_1)
                if suff_1 else None
            ),
            "cohen_kappa": _kappa(suff_1, suff_2, ("SUFFICIENT", "INSUFFICIENT")),
        },
        "severity_agreement_on_jointly_sufficient_pairs": {
            "raw_agreement": (
                sum(a == b for a, b in zip(labels_1, labels_2)) / len(labels_1)
                if labels_1 else None
            ),
            "cohen_kappa": _kappa(labels_1, labels_2, SEVERITY_LABELS),
            "quadratic_weighted_cohen_kappa": _kappa(labels_1, labels_2, SEVERITY_LABELS, weighted=True),
            "confusion_matrix_reviewer1_rows_reviewer2_columns": _confusion(labels_1, labels_2),
            "support": {label: {"reviewer_1": labels_1.count(label), "reviewer_2": labels_2.count(label)} for label in SEVERITY_LABELS},
        },
        "limitations": [
            "Agreement is inter-rater consistency, not proof that either label is correct.",
            "Severity agreement excludes cases either reviewer marked insufficient evidence.",
            "The numeric risk index is unvalidated and is not a probability or severity classifier.",
        ],
        "source_stratified": by_source,
    }
    return metrics, queue, score_rows

