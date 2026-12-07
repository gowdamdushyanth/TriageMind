"""Create a blinded, de-identified incident sample for human severity labels.

This reads GUIDE_train.csv twice, samples unique OrgId/IncidentId groups, and
exports only coarse evidence summaries for annotation. IncidentGrade,
remediation, verdict, suspicion, and ATT&CK labels are deliberately excluded;
the supplied training CSV has no Severity column.
"""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "datasets" / "guide" / "GUIDE_Train.csv"
DEFAULT_PACK = (
    PROJECT_ROOT / "data" / "risk_assessment" / "guide_severity_annotation_pack.csv"
)
DEFAULT_KEY = (
    PROJECT_ROOT
    / "data"
    / "risk_assessment"
    / "private"
    / "guide_severity_sample_key.csv"
)

SUMMARY_FIELDS = {
    "AlertTitle": "Alert-title codes (not human-readable titles)",
    "DetectorId": "Detector codes",
    "Category": "Alert categories",
    "EntityType": "Entity types",
    "EvidenceRole": "Evidence roles",
    "Roles": "Alert roles",
    "ThreatFamily": "Threat families",
    "OSFamily": "Operating-system families",
    "ResourceType": "Resource types",
}
REQUIRED_COLUMNS = (
    {"OrgId", "IncidentId", "AlertId"} | (set(SUMMARY_FIELDS) - {"DetectorId"})
)
PACK_COLUMNS = [
    "incident_sample_id",
    "source_name",
    "source_version",
    "source_record_id_note",
    "alert_time_window",
    "asset_or_service_context",
    "deidentified_evidence_summary",
    "evidence_limitations",
    "evaluator_1_severity",
    "evaluator_1_rationale",
    "evaluator_1_uncertainty",
    "evaluator_2_severity",
    "evaluator_2_rationale",
    "evaluator_2_uncertainty",
    "evaluator_1_excluded_from_primary_evaluation",
    "evaluator_1_exclusion_reason",
    "evaluator_2_excluded_from_primary_evaluation",
    "evaluator_2_exclusion_reason",
    "adjudicated_severity",
    "adjudication_rationale",
    "excluded_from_primary_evaluation",
    "exclusion_reason",
]
COMMON_PACK_COLUMNS = [
    "incident_sample_id", "source_name", "source_version", "source_record_id_note",
    "alert_time_window", "asset_or_service_context",
    "deidentified_evidence_summary", "evidence_limitations",
]
RATER_FIELDS = {
    1: ["evaluator_1_severity", "evaluator_1_rationale", "evaluator_1_uncertainty",
        "evaluator_1_excluded_from_primary_evaluation", "evaluator_1_exclusion_reason"],
    2: ["evaluator_2_severity", "evaluator_2_rationale", "evaluator_2_uncertainty",
        "evaluator_2_excluded_from_primary_evaluation", "evaluator_2_exclusion_reason"],
}


def incident_key(row: dict[str, str]) -> tuple[str, str] | None:
    org_id = (row.get("OrgId") or "").strip()
    incident_id = (row.get("IncidentId") or "").strip()
    if not org_id or not incident_id:
        return None
    return org_id, incident_id


def sample_incidents(source: Path, sample_size: int, seed: int):
    """Reservoir-sample unique incidents without loading the full CSV in RAM."""

    rng = random.Random(seed)
    reservoir: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    row_count = 0
    incident_count = 0

    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"GUIDE file is missing required columns: {sorted(missing)}")

        for row in reader:
            row_count += 1
            key = incident_key(row)
            if key is None or key in seen:
                continue
            seen.add(key)
            incident_count += 1

            if len(reservoir) < sample_size:
                reservoir.append(key)
            else:
                candidate = rng.randrange(incident_count)
                if candidate < sample_size:
                    reservoir[candidate] = key

    if len(reservoir) < sample_size:
        raise ValueError(
            f"Requested {sample_size} incidents but found only {len(reservoir)}."
        )

    rng.shuffle(reservoir)
    return reservoir, row_count, incident_count


def build_annotation_pack(
    source: Path,
    sample_size: int = 400,
    seed: int = 42,
    pack_path: Path = DEFAULT_PACK,
    key_path: Path = DEFAULT_KEY,
) -> dict:
    if sample_size < 200 or sample_size > 500:
        raise ValueError("sample_size must be between 200 and 500 per the synopsis.")

    selected, row_count, incident_count = sample_incidents(
        source=source,
        sample_size=sample_size,
        seed=seed,
    )
    sample_ids = {
        key: f"GUIDE-{index:04d}"
        for index, key in enumerate(selected, start=1)
    }
    # Assign incident groups to splits before labels exist. The split is kept
    # only in the private key so reviewers cannot see or be influenced by it.
    orgs = sorted({key[0] for key in selected})
    split_rng = random.Random(seed + 1)
    split_rng.shuffle(orgs)
    train_end = max(1, int(0.60 * len(orgs)))
    validation_end = max(train_end + 1, int(0.80 * len(orgs)))
    validation_end = min(validation_end, len(orgs))
    split_by_org = {
        org: ("train" if index < train_end else
              "validation" if index < validation_end else "test")
        for index, org in enumerate(orgs)
    }
    aggregated = defaultdict(
        lambda: {"alert_ids": set(), "row_count": 0, "values": defaultdict(set),
                 "timestamps": set()}
    )

    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = incident_key(row)
            if key not in sample_ids:
                continue

            item = aggregated[key]
            item["row_count"] += 1
            timestamp = " ".join((row.get("Timestamp") or "").split())
            if timestamp:
                item["timestamps"].add(timestamp)
            alert_id = (row.get("AlertId") or "").strip()
            if alert_id:
                item["alert_ids"].add(alert_id)

            for field in SUMMARY_FIELDS:
                value = " ".join((row.get(field) or "").split())
                if (
                    value
                    and value.lower() not in {"nan", "unknown", "none"}
                    and len(item["values"][field]) < 100
                ):
                    item["values"][field].add(value[:160])

    pack_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)

    annotator_paths = {
        1: pack_path.with_name(f"{pack_path.stem}_annotator_1.csv"),
        2: pack_path.with_name(f"{pack_path.stem}_annotator_2.csv"),
    }
    with pack_path.open("w", encoding="utf-8", newline="") as master_output:
        master_writer = csv.DictWriter(master_output, fieldnames=PACK_COLUMNS)
        master_writer.writeheader()
        rater_handles = {r: p.open("w", encoding="utf-8", newline="")
                         for r, p in annotator_paths.items()}
        rater_writers = {
            r: csv.DictWriter(h, fieldnames=COMMON_PACK_COLUMNS + RATER_FIELDS[r])
            for r, h in rater_handles.items()
        }
        for writer in rater_writers.values():
            writer.writeheader()

        for key in selected:
            item = aggregated[key]
            summary_lines = [
                f"Associated alert count: {len(item['alert_ids'])}",
                f"Evidence-row count: {item['row_count']}",
            ]
            for field, label in SUMMARY_FIELDS.items():
                values = sorted(item["values"].get(field, set()))[:8]
                if values:
                    summary_lines.append(f"{label}: " + "; ".join(values))

            timestamps = sorted(item["timestamps"])
            common = {
                "incident_sample_id": sample_ids[key],
                "source_name": "Microsoft GUIDE",
                "source_version": "Kaggle GUIDE training partition",
                "source_record_id_note": "Source keys withheld from reviewers; retained in private key",
                "alert_time_window": (
                    f"{timestamps[0]} to {timestamps[-1]}" if timestamps
                    else "Not available in selected source rows"
                ),
                "asset_or_service_context": (
                    "Use entity types, roles, and OS metadata below. "
                    "No business-service criticality field is provided in this summary."
                ),
                "deidentified_evidence_summary": "\n".join(summary_lines),
                "evidence_limitations": (
                    "This is a coarse summary of GUIDE fields, not raw event/log text. "
                    "Alert-title values are codes. Mark insufficient context when the "
                    "evidence does not support a severity decision."
                ),
            }
            master_writer.writerow(common)
            for rater, writer in rater_writers.items():
                writer.writerow(common)
        for handle in rater_handles.values():
            handle.close()

    with key_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["incident_sample_id", "OrgId", "IncidentId", "sampling_split"])
        for key in selected:
            writer.writerow([sample_ids[key], key[0], key[1], split_by_org[key[0]]])

    manifest = {
        "source_file": str(source),
        "source_size_bytes": source.stat().st_size,
        "source_sha256": sha256_file(source),
        "source_rows_scanned": row_count,
        "unique_incidents_seen": incident_count,
        "sample_size": sample_size,
        "seed": seed,
        "master_annotation_template_internal_only": str(pack_path),
        "annotator_1_pack": str(annotator_paths[1]),
        "annotator_2_pack": str(annotator_paths[2]),
        "private_sample_key": str(key_path),
        "organization_grouped_split_incident_counts": {
            split: sum(split_by_org[key[0]] == split for key in selected)
            for split in ("train", "validation", "test")
        },
        "organization_grouped_split_org_counts": {
            split: sum(value == split for value in split_by_org.values())
            for split in ("train", "validation", "test")
        },
        "excluded_fields": [
            "IncidentGrade",
            "ActionGrouped",
            "ActionGranular",
            "LastVerdict",
            "SuspicionLevel",
            "MitreTechniques",
        ],
        "source_fields_absent": ["Severity"],
        "notes": [
            "The sample is at incident level, grouped by OrgId and IncidentId.",
            "No severity labels are generated; two human evaluators must annotate the pack independently.",
            "The private sample key is excluded from git and must not be shared with blinded annotators.",
            "The two annotator CSVs contain separate response columns and must be distributed separately.",
            "The pack contains coarse metadata only; it lacks raw log text and business-service criticality, so insufficient-context exclusions may be frequent.",
            "Train/validation/test assignment is organization-grouped and stored only in the private key until annotation is complete.",
        ],
    }
    manifest_path = pack_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--sample-size", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--key", type=Path, default=DEFAULT_KEY)
    args = parser.parse_args()

    manifest = build_annotation_pack(
        source=args.source,
        sample_size=args.sample_size,
        seed=args.seed,
        pack_path=args.pack,
        key_path=args.key,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
