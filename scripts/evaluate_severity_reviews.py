"""Evaluate two returned, locked severity review files; never adjudicate them."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.severity.evaluation import evaluate_review_pair, read_review_csv


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read_evidence_ids(path: Path) -> dict[str, set[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"case_id", "evidence_id"}.issubset(reader.fieldnames):
            raise ValueError(f"Evidence items file must contain case_id and evidence_id columns: {path}")
        result: dict[str, set[str]] = {}
        for row in reader:
            case_id = (row.get("case_id") or "").strip()
            evidence_id = (row.get("evidence_id") or "").strip()
            if not case_id or not evidence_id:
                raise ValueError(f"Evidence items file has a blank case/evidence ID: {path}")
            values = result.setdefault(case_id, set())
            if evidence_id in values:
                raise ValueError(f"Evidence items file has duplicate ID {evidence_id} for {case_id}.")
            values.add(evidence_id)
    return result


def evaluate_files(
    reviewer_1_path: Path,
    reviewer_2_path: Path,
    output_dir: Path,
    evidence_items_path: Path | None = None,
) -> dict[str, Any]:
    reviewer_1_rows = read_review_csv(reviewer_1_path)
    reviewer_2_rows = read_review_csv(reviewer_2_path)
    has_evidence_table_ref = any(
        row.get("evidence_items_file_reference", "").strip()
        for row in (*reviewer_1_rows, *reviewer_2_rows)
    )
    if evidence_items_path is None and has_evidence_table_ref:
        evidence_items_path = reviewer_1_path.parent / "evidence_items.csv"
    evidence_ids_by_case = None
    if evidence_items_path is not None:
        if not evidence_items_path.is_file():
            raise FileNotFoundError(f"Evidence items file is required but was not found: {evidence_items_path}")
        evidence_ids_by_case = _read_evidence_ids(evidence_items_path)
    metrics, adjudication_queue, risk_indices = evaluate_review_pair(
        reviewer_1_rows, reviewer_2_rows, evidence_ids_by_case=evidence_ids_by_case
    )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "agreement_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_csv(output_dir / "adjudication_queue.csv", adjudication_queue)
    _write_csv(output_dir / "risk_indices.csv", risk_indices)
    (output_dir / "evaluation_inputs.json").write_text(
        json.dumps(
            {
                "reviewer_1_file": str(reviewer_1_path),
                "reviewer_2_file": str(reviewer_2_path),
                "reviewer_1_rows": len(reviewer_1_rows),
                "reviewer_2_rows": len(reviewer_2_rows),
                "evidence_items_file": str(evidence_items_path) if evidence_items_path else None,
                "evidence_items_sha256": (
                    hashlib.sha256(evidence_items_path.read_bytes()).hexdigest()
                    if evidence_items_path else None
                ),
                "evaluation_scope": "paired human inputs only; this tool does not generate labels or adjudicate disagreements",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewer-1", required=True, type=Path)
    parser.add_argument("--reviewer-2", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--evidence-items", type=Path, default=None)
    args = parser.parse_args()
    metrics = evaluate_files(args.reviewer_1, args.reviewer_2, args.output_dir, args.evidence_items)
    print(
        json.dumps(
            {
                "status": metrics["status"],
                "sampled_case_count": metrics["sampled_case_count"],
                "complete_paired_sufficiency_decisions": metrics[
                    "complete_paired_sufficiency_decisions"
                ],
                "complete_paired_severity_ratings": metrics[
                    "complete_paired_severity_ratings"
                ],
                "severity_agreement": metrics[
                    "severity_agreement_on_jointly_sufficient_pairs"
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

