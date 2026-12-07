"""Prepare versioned, blinded GUIDE severity review forms without labels.

Reads only the existing de-identified 400-incident summary pack and its
private key for integrity checks. It never reads or changes GUIDE_Train.csv,
never assigns labels, and refuses to overwrite any v2 output.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RISK_DIR = ROOT / "data/risk_assessment"
SOURCE_PACK = RISK_DIR / "guide_severity_annotation_pack.csv"
PRIVATE_KEY = RISK_DIR / "private/guide_severity_sample_key.csv"
SOURCE_MANIFEST = RISK_DIR / "guide_severity_annotation_pack.manifest.json"

COMMON_FIELDS = [
    "incident_sample_id",
    "source_dataset_reference",
    "source_record_id_note",
    "alert_time_window",
    "asset_or_service_context",
    "available_incident_evidence",
    "evidence_limitations",
]
ANNOTATOR_FIELDS = {
    1: [
        "evaluator_1_severity",
        "evaluator_1_rationale",
        "evaluator_1_uncertainty_notes",
        "evaluator_1_insufficient_evidence_flag",
        "evaluator_1_insufficient_evidence_reason",
    ],
    2: [
        "evaluator_2_severity",
        "evaluator_2_rationale",
        "evaluator_2_uncertainty_notes",
        "evaluator_2_insufficient_evidence_flag",
        "evaluator_2_insufficient_evidence_reason",
    ],
}
ADJUDICATION_FIELDS = [
    "adjudicated_severity",
    "adjudication_explanation",
    "insufficient_evidence_final_flag",
    "insufficient_evidence_final_reason",
]
OUTPUTS = {
    "master": RISK_DIR / "guide_severity_annotation_adjudication_v2.csv",
    "annotator_1": RISK_DIR / "guide_severity_annotation_v2_annotator_1.csv",
    "annotator_2": RISK_DIR / "guide_severity_annotation_v2_annotator_2.csv",
    "manifest": RISK_DIR / "guide_severity_annotation_v2.manifest.json",
}


def write_csv(path: Path, fields: list[str], records: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    for path in (SOURCE_PACK, PRIVATE_KEY, SOURCE_MANIFEST):
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in OUTPUTS.values():
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing file: {path}")

    pack = pd.read_csv(SOURCE_PACK, dtype=str, keep_default_na=False)
    key = pd.read_csv(PRIVATE_KEY, dtype=str, keep_default_na=False)
    manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    required = {
        "incident_sample_id", "source_name", "source_version",
        "source_record_id_note", "alert_time_window",
        "asset_or_service_context", "deidentified_evidence_summary",
        "evidence_limitations",
    }
    missing = required - set(pack.columns)
    if missing:
        raise ValueError(f"Source annotation pack is missing fields: {sorted(missing)}")
    record_id = "incident_sample_id"
    if pack[record_id].duplicated().any() or key[record_id].duplicated().any():
        raise ValueError("Sample and private key must have unique incident sample IDs")
    if set(pack[record_id]) != set(key[record_id]):
        raise ValueError("Private source key does not match the annotation sample")
    if len(pack) != int(manifest["sample_size"]):
        raise ValueError("Source pack row count does not match its manifest")

    # Preserve the current sample order and context; never expose OrgId,
    # IncidentId, sampling split, IncidentGrade, or product outcome fields.
    records: list[dict[str, str]] = []
    for row in pack.to_dict(orient="records"):
        records.append({
            "incident_sample_id": row["incident_sample_id"],
            "source_dataset_reference": (
                "Microsoft GUIDE training partition; GUIDE_Train.csv; "
                f"SHA-256 {manifest['source_sha256']}"
            ),
            "source_record_id_note": (
                "Original OrgId/IncidentId are retained only in the private "
                "sample key; do not disclose that key to reviewers."
            ),
            "alert_time_window": row["alert_time_window"],
            "asset_or_service_context": row["asset_or_service_context"],
            "available_incident_evidence": row["deidentified_evidence_summary"],
            "evidence_limitations": row["evidence_limitations"],
        })

    common_records = [{field: row[field] for field in COMMON_FIELDS} for row in records]
    write_csv(
        OUTPUTS["annotator_1"],
        COMMON_FIELDS + ANNOTATOR_FIELDS[1],
        [{**row, **{field: "" for field in ANNOTATOR_FIELDS[1]}}
         for row in common_records],
    )
    write_csv(
        OUTPUTS["annotator_2"],
        COMMON_FIELDS + ANNOTATOR_FIELDS[2],
        [{**row, **{field: "" for field in ANNOTATOR_FIELDS[2]}}
         for row in common_records],
    )
    master_fields = (
        COMMON_FIELDS + ANNOTATOR_FIELDS[1] + ANNOTATOR_FIELDS[2]
        + ADJUDICATION_FIELDS
    )
    master_rows = [
        {
            **row,
            **{field: "" for field in ANNOTATOR_FIELDS[1]},
            **{field: "" for field in ANNOTATOR_FIELDS[2]},
            **{field: "" for field in ADJUDICATION_FIELDS},
        }
        for row in common_records
    ]
    write_csv(OUTPUTS["master"], master_fields, master_rows)

    output_manifest = {
        "status": "blank_review_templates_prepared",
        "source_summary_pack": str(SOURCE_PACK.relative_to(ROOT)),
        "source_pack_sha256": manifest["source_sha256"],
        "record_count": len(records),
        "record_id_column": record_id,
        "reviewer_records_identical_and_ordered": True,
        "severity_labels": ["LOW", "MEDIUM", "HIGH", "CRITICAL"],
        "insufficient_evidence_is_separate_from_severity": True,
        "human_labels_entered": False,
        "reviewers_must_receive_only_their_own_file": True,
        "private_key_shared_with_reviewers": False,
        "outputs": {name: str(path.relative_to(ROOT)) for name, path in OUTPUTS.items()},
        "source_incident_ids_and_split": "Retained only in the existing private sample key; excluded from reviewer forms.",
        "not_used_as_ground_truth": ["IncidentGrade", "Severity (not present in source CSV)"],
    }
    OUTPUTS["manifest"].write_text(
        json.dumps(output_manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(output_manifest, indent=2))


if __name__ == "__main__":
    main()
