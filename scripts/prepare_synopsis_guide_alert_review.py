"""Prepare a blinded, synopsis-sized GUIDE alert-review package.

This uses the already selected 400 organization-grouped GUIDE incidents and
chooses one primary AlertId per incident. The reviewer unit is one alert anchor
with parent-incident context, so the pack contains exactly 400 reviewed alert
anchors without treating a multi-alert incident as independent cases. Source
labels and direct identifiers are withheld. Existing files are never replaced.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.severity.rubric import (  # noqa: E402
    CONFIDENCE_LEVELS,
    EVIDENCE_STATES,
    IMPACT_DIMENSIONS,
    IMPACT_LEVELS,
    SEVERITY_LABELS,
)

SOURCE = ROOT / "data/datasets/guide/GUIDE_Train.csv"
SEED_PACK = ROOT / "data/risk_assessment/guide_severity_annotation_pack.csv"
SEED_MANIFEST = ROOT / "data/risk_assessment/guide_severity_annotation_pack.manifest.json"
PRIVATE_SAMPLE_KEY = ROOT / "data/risk_assessment/private/guide_severity_sample_key.csv"
DEFAULT_OUTPUT = ROOT / "data/risk_assessment/guide_synopsis_alert_review_v1"
DEFAULT_PRIVATE = ROOT / "data/risk_assessment/private/guide_synopsis_alert_review_v1"
DATASET_URL = "https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction"

COMMON_COLUMNS = (
    "case_id", "source_dataset", "source_version", "record_granularity",
    "source_record_id", "source_reference", "evidence_packet_reference",
    "evidence_items_file_reference", "available_evidence_ids", "evidence_summary",
    "packet_limitations", "attribution", "source_label_handling",
)
SYNOPSIS_FACTORS = ("abnormality",)
DIMENSION_NAMES = (*IMPACT_DIMENSIONS, *SYNOPSIS_FACTORS)
DIMENSION_COLUMNS = tuple(
    column
    for name in DIMENSION_NAMES
    for column in (
        f"{name}_status", f"{name}_level", f"{name}_evidence_ids", f"{name}_notes"
    )
)
REVIEW_COLUMNS = (
    *DIMENSION_COLUMNS,
    "evidence_sufficiency", "severity", "confidence_level",
    "likelihood_rating_0_4", "likelihood_evidence_ids",
    "impact_rating_0_4", "impact_evidence_ids",
    "rationale", "missing_information", "contradictory_evidence", "reviewer_notes",
)
REVIEWER_COLUMNS = (*COMMON_COLUMNS, *REVIEW_COLUMNS)
ADJUDICATION_COLUMNS = (
    *COMMON_COLUMNS,
    "reviewer_1_evidence_sufficiency", "reviewer_1_severity",
    "reviewer_1_confidence", "reviewer_1_likelihood_rating_0_4",
    "reviewer_1_impact_rating_0_4", "reviewer_1_rationale",
    "reviewer_2_evidence_sufficiency", "reviewer_2_severity",
    "reviewer_2_confidence", "reviewer_2_likelihood_rating_0_4",
    "reviewer_2_impact_rating_0_4", "reviewer_2_rationale",
    "adjudicator_final_severity", "adjudication_explanation",
    "adjudication_status", "unresolved_reason",
)

SAFE_SUMMARY_FIELDS = (
    "AlertTitle", "DetectorId", "EntityType", "EvidenceRole", "Roles",
    "OSFamily", "ResourceType",
)
WITHHELD_FIELDS = (
    "IncidentGrade", "Category", "ThreatFamily", "MitreTechniques",
    "ActionGrouped", "ActionGranular", "SuspicionLevel", "LastVerdict",
    "DeviceId", "Sha256", "IpAddress", "Url", "AccountSid", "AccountUpn",
    "AccountObjectId", "AccountName", "DeviceName", "NetworkMessageId",
    "EmailClusterId", "RegistryKey", "RegistryValueName", "RegistryValueData",
    "ApplicationId", "ApplicationName", "OAuthApplicationId", "FileName",
    "FolderPath", "ResourceIdName",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_cell(value: Any) -> str:
    text = str(value or "")
    if text.startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: _safe_cell(row.get(name, "")) for name in columns})


def _normal(value: str) -> str:
    value = " ".join((value or "").split())
    return "" if value.lower() in {"nan", "none", "unknown", "null"} else value[:160]


def _timestamp_key(value: str) -> tuple[int, float | str]:
    try:
        return (0, float(value))
    except (TypeError, ValueError):
        return (1, value)


def _format_values(values: set[str]) -> str:
    selected = sorted(values)[:8]
    extra = max(0, len(values) - len(selected))
    result = "; ".join(selected) if selected else "not reported"
    return result + (f"; ({extra} additional distinct values omitted)" if extra else "")


def _read_seed_files() -> tuple[list[dict[str, str]], dict[tuple[str, str], dict[str, str]], dict[str, int]]:
    if not all(path.is_file() for path in (SOURCE, SEED_PACK, SEED_MANIFEST, PRIVATE_SAMPLE_KEY)):
        raise FileNotFoundError("GUIDE source, seed pack, manifest, or private key is missing.")
    seed_manifest = json.loads(SEED_MANIFEST.read_text(encoding="utf-8"))
    if seed_manifest["source_sha256"].lower() != _sha256(SOURCE):
        raise ValueError("The GUIDE source hash differs from the existing 400-incident sample manifest.")
    with SEED_PACK.open(encoding="utf-8-sig", newline="") as handle:
        pack_rows = list(csv.DictReader(handle))
    with PRIVATE_SAMPLE_KEY.open(encoding="utf-8-sig", newline="") as handle:
        key_rows = list(csv.DictReader(handle))
    pack_ids = {row["incident_sample_id"] for row in pack_rows}
    key_by_case = {row["incident_sample_id"]: row for row in key_rows}
    if len(pack_rows) != 400 or pack_ids != set(key_by_case) or len(key_by_case) != 400:
        raise ValueError("Expected matching 400-case GUIDE pack and private source key.")
    key_by_incident = {
        (row["OrgId"], row["IncidentId"]): row for row in key_rows
    }
    counts: dict[str, int] = {}
    for row in pack_rows:
        match = re.search(r"Associated alert count:\s*(\d+)", row["deidentified_evidence_summary"])
        if not match:
            raise ValueError(f"Missing alert count in case {row['incident_sample_id']}.")
        counts[row["incident_sample_id"]] = int(match.group(1))
    return pack_rows, key_by_incident, counts


def _aggregate_selected_incidents(
    source: Path, key_by_incident: dict[tuple[str, str], dict[str, str]]
) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"OrgId", "IncidentId", "AlertId", "Timestamp", *SAFE_SUMMARY_FIELDS}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"GUIDE source is missing columns: {sorted(missing)}")
        for row in reader:
            key = (row.get("OrgId", ""), row.get("IncidentId", ""))
            private = key_by_incident.get(key)
            if private is None:
                continue
            case_id = private["incident_sample_id"]
            incident = selected.setdefault(
                case_id,
                {"alerts": {}, "incident_timestamps": set(), "incident_rows": 0},
            )
            incident["incident_rows"] += 1
            stamp = _normal(row.get("Timestamp", ""))
            if stamp:
                incident["incident_timestamps"].add(stamp)
            alert_id = _normal(row.get("AlertId", ""))
            if not alert_id:
                continue
            alert = incident["alerts"].setdefault(
                alert_id,
                {"timestamps": set(), "rows": 0, "values": {name: set() for name in SAFE_SUMMARY_FIELDS}},
            )
            alert["rows"] += 1
            if stamp:
                alert["timestamps"].add(stamp)
            for name in SAFE_SUMMARY_FIELDS:
                value = _normal(row.get(name, ""))
                if value and len(alert["values"][name]) < 100:
                    alert["values"][name].add(value)

    if len(selected) != len(key_by_incident):
        raise ValueError(f"Only {len(selected)} of 400 selected incidents were found in GUIDE.")
    for case_id, incident in selected.items():
        if not incident["alerts"]:
            raise ValueError(f"No AlertId was found for selected case {case_id}.")
        for alert_id, alert in incident["alerts"].items():
            alert["first_timestamp"] = min(alert["timestamps"], key=_timestamp_key) if alert["timestamps"] else ""
        selected_id = min(
            incident["alerts"],
            key=lambda alert_id: (
                _timestamp_key(incident["alerts"][alert_id]["first_timestamp"]),
                alert_id,
            ),
        )
        incident["selected_alert_id"] = selected_id
    return selected


def _evidence_items(
    case_id: str, incident: dict[str, Any], expected_alert_count: int
) -> list[dict[str, str]]:
    chosen = incident["alerts"][incident["selected_alert_id"]]
    all_stamps = incident["incident_timestamps"]
    alert_stamps = chosen["timestamps"]
    alert_window = (
        f"{min(alert_stamps, key=_timestamp_key)} to {max(alert_stamps, key=_timestamp_key)}"
        if alert_stamps else "not reported"
    )
    incident_window = (
        f"{min(all_stamps, key=_timestamp_key)} to {max(all_stamps, key=_timestamp_key)}"
        if all_stamps else "not reported"
    )
    packet_limit = (
        "GUIDE provides de-identified evidence metadata, not raw event/log content. "
        "AlertTitle and DetectorId values are opaque codes. No business-service criticality, "
        "confirmed exploitation outcome, or impact narrative is supplied by this packet. "
        "IncidentGrade, alert Category, ThreatFamily, ATT&CK, suspicion/verdict, and action fields are withheld."
    )
    source_path = "data/datasets/guide/GUIDE_Train.csv"
    source_url = DATASET_URL
    selected_text = (
        f"Primary alert anchor: one AlertId selected from this incident. "
        f"Alert evidence rows: {chosen['rows']}. Alert time window: {alert_window}. "
        f"Opaque alert-title codes: {_format_values(chosen['values']['AlertTitle'])}. "
        f"Opaque detector codes: {_format_values(chosen['values']['DetectorId'])}."
    )
    selected_context = (
        f"Primary-alert entity types: {_format_values(chosen['values']['EntityType'])}. "
        f"Evidence roles: {_format_values(chosen['values']['EvidenceRole'])}. "
        f"Alert roles: {_format_values(chosen['values']['Roles'])}. "
        f"OS families: {_format_values(chosen['values']['OSFamily'])}. "
        f"Resource types: {_format_values(chosen['values']['ResourceType'])}."
    )
    incident_text = (
        f"Parent incident context: {expected_alert_count} associated AlertId value(s) in this incident; "
        f"{incident['incident_rows']} GUIDE evidence row(s); incident time window: {incident_window}. "
        "One primary alert is reviewed for each unique incident; other alerts are context, not separate cases."
    )
    limitations = [packet_limit]
    return [
        {
            "case_id": case_id, "evidence_id": f"{case_id}-E001",
            "evidence_class": "structured_source_field", "evidence_text": selected_text,
            "source_path": source_path, "source_record_id": case_id,
            "source_pointer": "selected AlertId summary (original IDs withheld in private coordinator key)",
            "source_url": source_url, "source_timestamp": alert_window,
            "limitations": json.dumps(limitations, ensure_ascii=False),
        },
        {
            "case_id": case_id, "evidence_id": f"{case_id}-E002",
            "evidence_class": "structured_source_field", "evidence_text": selected_context,
            "source_path": source_path, "source_record_id": case_id,
            "source_pointer": "selected AlertId entity/role/platform metadata (original IDs withheld)",
            "source_url": source_url, "source_timestamp": alert_window,
            "limitations": json.dumps(limitations, ensure_ascii=False),
        },
        {
            "case_id": case_id, "evidence_id": f"{case_id}-E003",
            "evidence_class": "structured_source_field", "evidence_text": incident_text,
            "source_path": source_path, "source_record_id": case_id,
            "source_pointer": "parent incident context summary (original IDs withheld)",
            "source_url": source_url, "source_timestamp": incident_window,
            "limitations": json.dumps(limitations, ensure_ascii=False),
        },
    ]


def _common_row(case_id: str, packet_items: list[dict[str, str]], alert_count: int) -> dict[str, str]:
    return {
        "case_id": case_id,
        "source_dataset": "Microsoft GUIDE",
        "source_version": "Local GUIDE_Train.csv; source SHA-256 recorded in coordinator manifest",
        "record_granularity": "one selected alert anchor with parent-incident context; one anchor per unique incident",
        "source_record_id": case_id,
        "source_reference": f"GUIDE_Train.csv#review_case={case_id}; original identifiers held privately",
        "evidence_packet_reference": f"evidence_items.csv#case_id={case_id}",
        "evidence_items_file_reference": "evidence_items.csv",
        "available_evidence_ids": ";".join(item["evidence_id"] for item in packet_items),
        "evidence_summary": " ".join(item["evidence_text"] for item in packet_items),
        "packet_limitations": (
            "Metadata-only; no raw logs or human-readable alert narrative. "
            "Opaque codes, counts, and missing fields are not proof of an attack or impact. "
            f"The parent incident has {alert_count} associated alert(s), while this is one selected alert anchor."
        ),
        "attribution": "Microsoft GUIDE training data; see project DATA_PROVENANCE.md and source data card.",
        "source_label_handling": (
            "IncidentGrade, Category, ThreatFamily, MitreTechniques, suspicion/verdict, "
            "actions/remediation, and product scores are withheld and never converted to severity."
        ),
    }


def _response_blank(common: dict[str, str]) -> dict[str, str]:
    return {**common, **{column: "" for column in REVIEW_COLUMNS}}


def _write_evidence(path: Path, rows: list[dict[str, str]]) -> None:
    columns = (
        "case_id", "evidence_id", "evidence_class", "evidence_text", "source_path",
        "source_record_id", "source_pointer", "source_url", "source_timestamp", "limitations",
    )
    _write_csv(path, rows, columns)


def _max_csv_cell(path: Path) -> int:
    maximum = 0
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            maximum = max(maximum, *(len(cell) for cell in row), 0)
    return maximum


def prepare(output_dir: Path, private_dir: Path, seed: int = 20261206) -> dict[str, Any]:
    if output_dir.exists() or private_dir.exists():
        raise FileExistsError("Output/private directory exists; refusing to overwrite.")
    seed_rows, key_by_incident, source_alert_counts = _read_seed_files()
    aggregates = _aggregate_selected_incidents(SOURCE, key_by_incident)
    if any(len(aggregates[row["incident_sample_id"]]["alerts"]) != source_alert_counts[row["incident_sample_id"]] for row in seed_rows):
        raise ValueError("Alert counts differ from the checked GUIDE source sample.")

    evidence_rows: list[dict[str, str]] = []
    common_by_case: dict[str, dict[str, str]] = {}
    private_rows = []
    total_context_alerts = 0
    for row in seed_rows:
        case_id = row["incident_sample_id"]
        aggregate = aggregates[case_id]
        alert_count = len(aggregate["alerts"])
        total_context_alerts += alert_count
        items = _evidence_items(case_id, aggregate, alert_count)
        evidence_rows.extend(items)
        common_by_case[case_id] = _common_row(case_id, items, alert_count)
        private = key_by_incident[(next(k[0] for k,v in key_by_incident.items() if v["incident_sample_id"] == case_id), next(k[1] for k,v in key_by_incident.items() if v["incident_sample_id"] == case_id))]
        private_rows.append({
            "case_id": case_id, "OrgId": private["OrgId"], "IncidentId": private["IncidentId"],
            "primary_AlertId": aggregate["selected_alert_id"],
            "incident_alert_count": str(alert_count), "sampling_split": private["sampling_split"],
        })

    ids = [row["incident_sample_id"] for row in seed_rows]
    if len(ids) != 400 or len(set(ids)) != 400:
        raise ValueError("Expected 400 unique selected alert anchors.")
    order_1, order_2 = list(ids), list(ids)
    random.Random(seed + 11).shuffle(order_1)
    random.Random(seed + 29).shuffle(order_2)
    if order_1 == order_2:
        raise AssertionError("Reviewer row orders unexpectedly match.")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    private_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir()
    private_dir.mkdir()
    try:
        _write_evidence(output_dir / "evidence_items.csv", evidence_rows)
        (output_dir / "evidence_packets.jsonl").write_text(
            "".join(json.dumps({"case_id": case, "evidence_items": [e for e in evidence_rows if e["case_id"] == case]}, ensure_ascii=False) + "\n" for case in ids),
            encoding="utf-8",
        )
        _write_csv(
            output_dir / "reviewer_1.csv",
            [_response_blank(common_by_case[case]) for case in order_1], REVIEWER_COLUMNS,
        )
        _write_csv(
            output_dir / "reviewer_2.csv",
            [_response_blank(common_by_case[case]) for case in order_2], REVIEWER_COLUMNS,
        )
        adjudication_rows = []
        for case in ids:
            row = dict(common_by_case[case])
            row.update({column: "" for column in ADJUDICATION_COLUMNS if column not in row})
            row["adjudication_status"] = "PENDING"
            adjudication_rows.append(row)
        _write_csv(output_dir / "adjudication_template.csv", adjudication_rows, ADJUDICATION_COLUMNS)

        private_dir.mkdir(exist_ok=True)
        _write_csv(
            private_dir / "case_source_key.csv", private_rows,
            ("case_id", "OrgId", "IncidentId", "primary_AlertId", "incident_alert_count", "sampling_split"),
        )
        allowed = {
            "severity": list(SEVERITY_LABELS),
            "evidence_sufficiency": ["SUFFICIENT", "INSUFFICIENT"],
            "confidence_level": list(CONFIDENCE_LEVELS),
            "dimension_status": list(EVIDENCE_STATES),
            "dimension_level": list(IMPACT_LEVELS),
            "likelihood_impact_rating_0_4": [0, 1, 2, 3, 4],
            "adjudication_status": ["PENDING", "ADJUDICATED", "UNRESOLVED"],
        }
        (output_dir / "allowed_values.json").write_text(json.dumps(allowed, indent=2) + "\n", encoding="utf-8")
        readme = (
            "# Synopsis-sized GUIDE alert review package\n\n"
            "This package contains 400 selected alert anchors, one from each of 400 distinct GUIDE incidents. "
            "The parent incidents contain 565 associated alerts in total; one anchor per incident is reviewed, "
            "and other alerts are parent-incident context, not extra independent cases. The synopsis recommends "
            "200-500 labelled alerts. This is an alert-anchored incident-context set, not raw alert logs.\n\n"
            "Send Reviewer 1 only `reviewer_1.csv`, Reviewer 2 only `reviewer_2.csv`; give both `evidence_items.csv`, "
            "`SYNOPSIS_ALERT_REVIEW_GUIDE.md`, and `SEVERITY_FRAMEWORK.md`. Do not share the other review file, "
            "manifest, adjudication template, JSONL, or private source key. The forms have independent row orders.\n\n"
            "The evidence is metadata-only. Reviewers must mark insufficient when attack, outcome, impact, "
            "persistence, abnormality, or affected service cannot be established. Source labels and automated "
            "scores are withheld. The packet contains no human decisions.\n"
        )
        (output_dir / "README.md").write_text(readme, encoding="utf-8")

        csv_paths = [output_dir / name for name in (
            "reviewer_1.csv", "reviewer_2.csv", "adjudication_template.csv", "evidence_items.csv"
        )]
        maxima = {path.name: _max_csv_cell(path) for path in csv_paths}
        if any(value > 30_000 for value in maxima.values()):
            raise ValueError(f"A spreadsheet cell exceeds 30,000 characters: {maxima}")
        source_manifest = json.loads(SEED_MANIFEST.read_text(encoding="utf-8"))
        manifest = {
            "status": "prepared_blank_synopsis_alert_review_forms",
            "created_by": "prepare_synopsis_guide_alert_review.py",
            "script_sha256": _sha256(Path(__file__).resolve()),
            "selection_seed": seed,
            "synopsis_target": "200-500 alerts; selected 400 alert anchors",
            "sampling_unit": "one selected AlertId anchor per unique GUIDE incident, with parent-incident evidence context",
            "selection_method": "All 400 incidents from the existing random, organization-split GUIDE sample; one earliest-timestamp AlertId per incident selected as the review anchor.",
            "case_count": 400,
            "selected_alert_anchor_count": 400,
            "incident_count": 400,
            "parent_incident_total_alert_count": total_context_alerts,
            "multi_alert_incident_context_count": sum(count > 1 for count in source_alert_counts.values()),
            "case_ids": sorted(ids),
            "source_input": {
                "path": str(SOURCE.relative_to(ROOT)), "size_bytes": SOURCE.stat().st_size,
                "sha256": _sha256(SOURCE), "source_rows": source_manifest.get("source_rows_scanned"),
            },
            "source_pack": {
                "path": str(SEED_PACK.relative_to(ROOT)), "sha256": _sha256(SEED_PACK),
                "manifest_sha256": _sha256(SEED_MANIFEST),
            },
            "withheld_source_fields": list(WITHHELD_FIELDS),
            "human_labels_entered": False,
            "spreadsheet_cell_limit": 30_000,
            "observed_max_cell_length_by_csv": maxima,
            "reviewer_orders_differ": True,
            "limitations": [
                "The selection is an alert-anchor sample nested within a previously drawn incident sample, not a fresh simple random sample of all GUIDE alerts.",
                "One anchor per incident avoids treating correlated alerts in one incident as independent review cases; parent incidents may contain additional alerts as context.",
                "GUIDE packets are metadata-only: no raw logs, readable alert description, asset criticality, or confirmed impact narrative is available.",
                "IncidentGrade, Category, ThreatFamily, MitreTechniques, suspicion/verdict/action fields and other outcome labels are withheld.",
                "This pack supports a reviewer/rubric pilot; the number of cases does not guarantee enough sufficient evidence or class support for severity-model validation.",
            ],
            "outputs": {},
        }
        for name in (
            "reviewer_1.csv", "reviewer_2.csv", "evidence_items.csv", "evidence_packets.jsonl",
            "adjudication_template.csv", "allowed_values.json", "README.md",
        ):
            path = output_dir / name
            manifest["outputs"][name] = {"size_bytes": path.stat().st_size, "sha256": _sha256(path)}
        key_path = private_dir / "case_source_key.csv"
        manifest["private_key"] = {
            "path": str(key_path.relative_to(ROOT)), "size_bytes": key_path.stat().st_size,
            "sha256": _sha256(key_path),
        }
        (output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return manifest
    except Exception:
        # Preserve any partial output for audit rather than silently deleting it.
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--private-dir", type=Path, default=DEFAULT_PRIVATE)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    manifest = prepare(args.output_dir, args.private_dir, args.seed)
    print(json.dumps({
        "status": manifest["status"],
        "selected_alert_anchor_count": manifest["selected_alert_anchor_count"],
        "parent_incident_total_alert_count": manifest["parent_incident_total_alert_count"],
        "multi_alert_incident_context_count": manifest["multi_alert_incident_context_count"],
        "output_dir": str(args.output_dir),
        "private_key": str(args.private_dir / "case_source_key.csv"),
    }, indent=2))


if __name__ == "__main__":
    main()
