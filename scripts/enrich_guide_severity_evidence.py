"""Build a source-traceable, versioned evidence packet for the 400 GUIDE cases.

All original files are read-only inputs. The script writes a separate v2
directory and refuses to overwrite it. It uses only GUIDE row IDs, the private
join key, AlertId, Timestamp, and EntityType; no source IDs or restricted
label/action/model fields are exported.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/datasets/guide/GUIDE_Train.csv"
OLD_DIR = ROOT / "data/risk_assessment/guide_synopsis_alert_review_v1"
SOURCE_MANIFEST = OLD_DIR / "manifest.json"
SOURCE_EVIDENCE = OLD_DIR / "evidence_items.csv"
SOURCE_REVIEWER_1 = OLD_DIR / "reviewer_1.csv"
SOURCE_REVIEWER_2 = OLD_DIR / "reviewer_2.csv"
PRIVATE_KEY = ROOT / "data/risk_assessment/private/guide_synopsis_alert_review_v1/case_source_key.csv"
DEFAULT_OUTPUT = ROOT / "data/risk_assessment/guide_synopsis_alert_review_v2"
SOURCE_URL = "https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction"
EXPECTED_CASES = 400

EVIDENCE_COLUMNS = (
    "case_id", "evidence_id", "evidence_class", "evidence_text",
    "source_path", "source_record_id", "source_pointer", "source_url",
    "source_timestamp", "limitations", "evidence_topic", "scope",
)
CASE_COLUMNS = (
    "case_id", "guide_source_rows",
    "primary_alert_timestamp_groups", "parent_incident_timestamp_groups",
    "primary_alert_entity_record_types", "primary_alert_entity_record_count",
    "parent_incident_entity_record_types", "parent_incident_entity_record_count",
    "not_reported_items_added", "new_source_metadata_items_added",
    "case_addition_status",
)
COVERAGE_COLUMNS = (
    "requested_evidence_field", "cases_with_requested_fact",
    "cases_marked_not_reported", "cases_with_related_source_metadata_only",
    "coverage_note",
)
REQUESTED_FIELDS = (
    ("event_outcome", "Event outcome (blocked, failed, or successful)"),
    ("exploitation_access", "Exploitation and attacker access or privilege"),
    ("persistence_lateral_movement", "Persistence or lateral movement"),
    ("affected_entities", "Confirmed affected assets, accounts, or users (type and count)"),
    ("data_access_exfiltration", "Data accessed or exfiltrated and its sensitivity"),
    ("service_disruption", "Service disruption and duration"),
    ("asset_criticality", "Asset or business-service criticality"),
    ("containment_recovery", "Containment or recovery actions and status"),
    ("incident_event_timeline", "Ordered timeline of incident events and outcomes"),
    ("human_readable_description", "Human-readable alert or event description"),
)
BASE_LIMITATIONS = [
    "Derived only from the local Microsoft GUIDE training CSV.",
    "This GUIDE source provides de-identified alert/evidence metadata, not raw event narratives or confirmed impact findings.",
    "A missing report is not evidence that the event or impact did not occur.",
    "GUIDE timestamps may be perturbed and do not by themselves establish event chronology.",
    "No source labels, response judgements, direct identifiers, or model/product scores are included in new items.",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return "'" + text if text.startswith(("=", "+", "-", "@")) else text


def clean(value: str | None) -> str:
    return (value or "").strip()


def timestamp_sort_key(value: str) -> tuple[int, str]:
    value = clean(value)
    if not value:
        return (2, "")
    try:
        return (0, datetime.fromisoformat(value.replace("Z", "+00:00")).isoformat())
    except ValueError:
        return (1, value)


def compress_lines(lines: list[int]) -> str:
    values = sorted(set(lines))
    if not values:
        return "physical row pointer unavailable"
    ranges: list[str] = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
        else:
            ranges.append(str(start) if start == previous else f"{start}-{previous}")
            start = previous = value
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return "GUIDE_Train.csv physical row(s) " + ",".join(ranges)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], columns: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: safe_cell(row.get(name, "")) for name in columns})


def absent_item(
    case_id: str,
    ordinal: int,
    topic: str,
    display_name: str,
    pointer: str,
    *,
    timestamp: str = "not reported",
    additional_note: str = "",
) -> dict[str, str]:
    text = f"{display_name}: not reported in the authorized GUIDE source for this case."
    if additional_note:
        text += " " + additional_note
    limitations = list(BASE_LIMITATIONS)
    if topic == "affected_entities":
        limitations.append(
            "Observed EntityType/source-record counts are metadata only, not confirmed affected-asset/account/user counts."
        )
    return {
        "case_id": case_id,
        "evidence_id": f"{case_id}-F{ordinal:02d}",
        "evidence_class": "source_coverage_absence",
        "evidence_text": text,
        "source_path": "data/datasets/guide/GUIDE_Train.csv",
        "source_record_id": case_id,
        "source_pointer": pointer,
        "source_url": SOURCE_URL,
        "source_timestamp": timestamp,
        "limitations": json.dumps(limitations, ensure_ascii=False),
        "evidence_topic": topic,
        "scope": "case",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    output_dir = parser.parse_args().output_dir.resolve()

    required = (SOURCE, SOURCE_MANIFEST, SOURCE_EVIDENCE, SOURCE_REVIEWER_1,
                SOURCE_REVIEWER_2, PRIVATE_KEY)
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required inputs missing: " + ", ".join(missing))
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")

    old_manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    expected_hash = str(old_manifest.get("source_input", {}).get("sha256", "")).lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
        raise ValueError("The existing packet manifest has no valid source SHA-256.")
    source_hash = sha256_file(SOURCE)
    if source_hash.lower() != expected_hash:
        raise ValueError("GUIDE source hash differs from the original 400-case packet manifest.")

    key_rows = read_csv(PRIVATE_KEY)
    case_ids = {clean(row.get("case_id")) for row in key_rows} - {""}
    if len(key_rows) != EXPECTED_CASES or len(case_ids) != EXPECTED_CASES:
        raise ValueError("Expected exactly 400 unique case IDs in the unchanged private source key.")
    needed_key_columns = {"case_id", "OrgId", "IncidentId", "primary_AlertId"}
    if not needed_key_columns.issubset(key_rows[0]):
        raise ValueError("Private source key is missing required join fields.")
    key_by_incident: dict[tuple[str, str], dict[str, str]] = {}
    key_by_case = {clean(row["case_id"]): row for row in key_rows}
    for row in key_rows:
        key = (clean(row["OrgId"]), clean(row["IncidentId"]))
        if not all(key) or key in key_by_incident:
            raise ValueError("Private source key has blank or duplicate join keys.")
        key_by_incident[key] = row

    original_items = read_csv(SOURCE_EVIDENCE)
    if not original_items or not {"case_id", "evidence_id"}.issubset(original_items[0]):
        raise ValueError("Original evidence table is missing case_id/evidence_id.")
    if {clean(row.get("case_id")) for row in original_items} != case_ids:
        raise ValueError("Original evidence and private key do not contain the same cases.")

    reviewers = {
        "reviewer_1.csv": read_csv(SOURCE_REVIEWER_1),
        "reviewer_2.csv": read_csv(SOURCE_REVIEWER_2),
    }
    for filename, rows in reviewers.items():
        if len(rows) != EXPECTED_CASES or {clean(row.get("case_id")) for row in rows} != case_ids:
            raise ValueError(f"{filename} does not match the original 400-case key.")

    states: dict[str, dict[str, Any]] = {
        case_id: {
            "source_rows": 0,
            "timeline": {},
            "entity_ids": {
                "primary_alert": defaultdict(set),
                "parent_incident": defaultdict(set),
            },
            "entity_lines": {
                "primary_alert": defaultdict(list),
                "parent_incident": defaultdict(list),
            },
            "entity_missing_ids": {
                "primary_alert": defaultdict(int),
                "parent_incident": defaultdict(int),
            },
            "scope_timestamps": {"primary_alert": set(), "parent_incident": set()},
            "matched_primary_alert": False,
        }
        for case_id in case_ids
    }

    # Stream the 2.4 GB CSV. Direct join identifiers stay in memory only.
    with SOURCE.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        needed_source_columns = {"OrgId", "IncidentId", "Id", "AlertId", "Timestamp", "EntityType"}
        absent_columns = needed_source_columns - set(reader.fieldnames or [])
        if absent_columns:
            raise ValueError(f"GUIDE CSV lacks necessary columns: {sorted(absent_columns)}")
        previous_line = reader.line_num
        for row in reader:
            row_end = reader.line_num
            row_lines = list(range(previous_line + 1, row_end + 1))
            previous_line = row_end
            private = key_by_incident.get((clean(row.get("OrgId")), clean(row.get("IncidentId"))))
            if private is None:
                continue
            case_id = clean(private["case_id"])
            state = states[case_id]
            state["source_rows"] += 1
            alert_id = clean(row.get("AlertId"))
            timestamp = clean(row.get("Timestamp"))
            source_record_id = clean(row.get("Id"))
            entity_type = clean(row.get("EntityType"))
            is_primary = bool(alert_id and alert_id == clean(private.get("primary_AlertId")))
            if is_primary:
                state["matched_primary_alert"] = True

            if timestamp:
                state["scope_timestamps"]["parent_incident"].add(timestamp)
                if is_primary:
                    state["scope_timestamps"]["primary_alert"].add(timestamp)
                group = state["timeline"].setdefault(
                    (alert_id, timestamp), {"lines": [], "record_ids": set()}
                )
                group["lines"].extend(row_lines)
                if source_record_id:
                    group["record_ids"].add(source_record_id)

            if entity_type:
                state["entity_lines"]["parent_incident"][entity_type].extend(row_lines)
                if source_record_id:
                    state["entity_ids"]["parent_incident"][entity_type].add(source_record_id)
                else:
                    state["entity_missing_ids"]["parent_incident"][entity_type] += 1
                if is_primary:
                    state["entity_lines"]["primary_alert"][entity_type].extend(row_lines)
                    if source_record_id:
                        state["entity_ids"]["primary_alert"][entity_type].add(source_record_id)
                    else:
                        state["entity_missing_ids"]["primary_alert"][entity_type] += 1

    missing_cases = [
        case_id for case_id, state in states.items()
        if state["source_rows"] == 0 or not state["matched_primary_alert"]
    ]
    if missing_cases:
        raise ValueError(
            f"Only {EXPECTED_CASES - len(missing_cases)} cases matched their source mapping and primary alert. "
            "No output was written."
        )

    evidence_by_case: dict[str, list[str]] = defaultdict(list)
    seen_original_ids: set[tuple[str, str]] = set()
    for item in original_items:
        key = (clean(item.get("case_id")), clean(item.get("evidence_id")))
        if not all(key) or key in seen_original_ids:
            raise ValueError("Original evidence table contains blank or duplicate evidence IDs.")
        seen_original_ids.add(key)
        evidence_by_case[key[0]].append(key[1])

    new_items: list[dict[str, str]] = []
    new_ids_by_case: dict[str, list[str]] = defaultdict(list)
    case_rows: list[dict[str, Any]] = []
    no_metadata_case_ids: list[str] = []
    cases_with_entities = 0
    cases_with_timestamps = 0

    for case_id in sorted(case_ids):
        state = states[case_id]
        pointer = (
            "GUIDE_Train.csv case-matched source rows selected using the unchanged private coordinator key; "
            "organization, incident, and alert identifier values are withheld."
        )
        all_timestamps = sorted(
            {stamp for _, stamp in state["timeline"] if stamp},
            key=timestamp_sort_key,
        )
        timestamp_range = (
            f"{all_timestamps[0]} to {all_timestamps[-1]}" if all_timestamps else "not reported"
        )

        field_items = [
            absent_item(case_id, 1, "event_outcome", "Event outcome (blocked, failed, or successful)", pointer),
            absent_item(case_id, 2, "exploitation_access", "Exploitation and attacker access or privilege", pointer),
            absent_item(case_id, 3, "persistence_lateral_movement", "Persistence or lateral movement", pointer),
            absent_item(
                case_id, 4, "affected_entities",
                "Confirmed affected assets/accounts/users and impact status", pointer,
                additional_note=(
                    "Entity-type and distinct source-record counts, where present, are separate metadata-only items; "
                    "they do not establish affected or compromised assets."
                ),
            ),
            absent_item(case_id, 5, "data_access_exfiltration", "Data accessed/exfiltrated and its sensitivity", pointer),
            absent_item(case_id, 6, "service_disruption", "Service disruption and duration", pointer),
            absent_item(case_id, 7, "asset_criticality", "Asset or business-service criticality", pointer),
            absent_item(case_id, 8, "containment_recovery", "Containment/recovery actions and status", pointer),
            absent_item(
                case_id, 9, "incident_event_timeline",
                "Ordered timeline of incident events and outcomes", pointer,
                timestamp=timestamp_range,
                additional_note=(
                    "Alert/evidence-record timestamps are supplied separately; they do not report the sequence "
                    "of underlying incident actions or outcomes."
                ),
            ),
            absent_item(
                case_id, 10, "human_readable_description",
                "Human-readable alert/event description", pointer,
                additional_note="The local packet has coded metadata but no readable event narrative.",
            ),
        ]
        for item in field_items:
            new_items.append(item)
            new_ids_by_case[case_id].append(item["evidence_id"])

        # Distinct source-record IDs are counted by EntityType. They are not
        # treated as distinct people/assets or as affected-entity counts.
        case_entity_types = 0
        for scope in ("primary_alert", "parent_incident"):
            groups = state["entity_ids"][scope]
            for entity_index, entity_type in enumerate(sorted(groups), start=1):
                distinct_ids = groups[entity_type]
                missing_id_rows = state["entity_missing_ids"][scope][entity_type]
                count_text = f"{len(distinct_ids)} distinct source-record ID(s)"
                if missing_id_rows:
                    count_text += f" plus {missing_id_rows} matching row(s) without a source-record ID"
                scope_label = "selected primary alert" if scope == "primary_alert" else "parent incident"
                item = {
                    "case_id": case_id,
                    "evidence_id": f"{case_id}-N{1 if scope == 'primary_alert' else 2}{entity_index:03d}",
                    "evidence_class": "structured_source_field_summary",
                    "evidence_text": (
                        f"GUIDE associates EntityType {entity_type!r} with {count_text} in the {scope_label}. "
                        "This is an evidence-record count, not a distinct affected-asset/account/user count, "
                        "and does not show that the entity was accessed, compromised, or harmed."
                    ),
                    "source_path": "data/datasets/guide/GUIDE_Train.csv",
                    "source_record_id": case_id,
                    "source_pointer": (
                        compress_lines(state["entity_lines"][scope][entity_type])
                        + "; fields EntityType and Id; source identifier values withheld."
                    ),
                    "source_url": SOURCE_URL,
                    "source_timestamp": (
                        f"{min(state['scope_timestamps'][scope], key=timestamp_sort_key)} to "
                        f"{max(state['scope_timestamps'][scope], key=timestamp_sort_key)}"
                        if state["scope_timestamps"][scope] else "not reported"
                    ),
                    "limitations": json.dumps(
                        BASE_LIMITATIONS + [
                            "Counts are distinct source-record IDs grouped by EntityType; repeated rows sharing an ID count once.",
                            "The source does not establish that these records identify affected assets or users.",
                        ],
                        ensure_ascii=False,
                    ),
                    "evidence_topic": "observed_entity_record_count",
                    "scope": scope,
                }
                new_items.append(item)
                new_ids_by_case[case_id].append(item["evidence_id"])
                case_entity_types += 1

        timeline = sorted(
            state["timeline"].items(),
            key=lambda value: (timestamp_sort_key(value[0][1]), value[0][0]),
        )
        if timeline:
            cases_with_timestamps += 1
        for timeline_index, ((alert_id, timestamp), group) in enumerate(timeline, start=1):
            item = {
                "case_id": case_id,
                "evidence_id": f"{case_id}-T{timeline_index:03d}",
                "evidence_class": "source_record_timestamp",
                "evidence_text": (
                    f"GUIDE records an associated alert/evidence-record timestamp of {timestamp} "
                    f"(source-record sequence {timeline_index} of {len(timeline)}). "
                    f"The source group contains {len(group['record_ids'])} distinct evidence-record ID(s). "
                    "This is record chronology only; it does not establish an incident action, outcome, or actual event time."
                ),
                "source_path": "data/datasets/guide/GUIDE_Train.csv",
                "source_record_id": case_id,
                "source_pointer": (
                    compress_lines(group["lines"])
                    + "; fields Timestamp, AlertId, and Id; identifier values withheld."
                ),
                "source_url": SOURCE_URL,
                "source_timestamp": timestamp,
                "limitations": json.dumps(
                    BASE_LIMITATIONS + [
                        "GUIDE timestamps may be perturbed; ordering is limited to timestamps supplied by this source.",
                        "Multiple alerts can share a timestamp; original alert IDs are withheld.",
                    ],
                    ensure_ascii=False,
                ),
                "evidence_topic": "ordered_source_record_timestamp",
                "scope": "parent_incident",
            }
            new_items.append(item)
            new_ids_by_case[case_id].append(item["evidence_id"])

        if case_entity_types:
            cases_with_entities += 1
        metadata_count = case_entity_types + len(timeline)
        if metadata_count == 0:
            no_metadata_case_ids.append(case_id)
        case_rows.append(
            {
                "case_id": case_id,
                "guide_source_rows": state["source_rows"],
                "primary_alert_timestamp_groups": len(state["scope_timestamps"]["primary_alert"]),
                "parent_incident_timestamp_groups": len(state["scope_timestamps"]["parent_incident"]),
                "primary_alert_entity_record_types": len(state["entity_ids"]["primary_alert"]),
                "primary_alert_entity_record_count": sum(
                    len(values) + state["entity_missing_ids"]["primary_alert"][kind]
                    for kind, values in state["entity_ids"]["primary_alert"].items()
                ),
                "parent_incident_entity_record_types": len(state["entity_ids"]["parent_incident"]),
                "parent_incident_entity_record_count": sum(
                    len(values) + state["entity_missing_ids"]["parent_incident"][kind]
                    for kind, values in state["entity_ids"]["parent_incident"].items()
                ),
                "not_reported_items_added": len(field_items),
                "new_source_metadata_items_added": metadata_count,
                "case_addition_status": (
                    "timestamp/entity metadata added; no positive severity fact available"
                    if metadata_count
                    else "only not-reported notices; no new source metadata fact"
                ),
            }
        )

    # Preserve every original evidence item value, appending only new rows.
    all_items: list[dict[str, Any]] = []
    for row in original_items:
        copied = {column: row.get(column, "") for column in EVIDENCE_COLUMNS}
        copied["evidence_topic"] = "existing_metadata"
        copied["scope"] = "existing_packet"
        all_items.append(copied)
    all_items.extend(new_items)

    # New copies of the blank response forms must list every valid evidence ID;
    # this also satisfies the project's evaluator, which checks exact ID sets.
    updated_reviewers: dict[str, list[dict[str, str]]] = {}
    for filename, rows in reviewers.items():
        updated_rows = []
        for row in rows:
            case_id = clean(row["case_id"])
            updated = dict(row)
            updated["available_evidence_ids"] = ";".join(
                evidence_by_case[case_id] + new_ids_by_case[case_id]
            )
            updated["evidence_items_file_reference"] = "evidence_items.csv"
            updated["evidence_summary"] = (
                row.get("evidence_summary", "").strip()
                + " Additional metadata and per-field not-reported findings are in evidence_items.csv; "
                "filter by case_id and cite the exact evidence_id."
            ).strip()
            updated_rows.append(updated)
        updated_reviewers[filename] = updated_rows

    related_metadata = {
        "affected_entities": sum(
            bool(row["primary_alert_entity_record_types"] or row["parent_incident_entity_record_types"])
            for row in case_rows
        ),
        "incident_event_timeline": cases_with_timestamps,
    }
    coverage_notes = {
        "event_outcome": "No permitted GUIDE fact establishes that the event was blocked, failed, or successful.",
        "exploitation_access": "No source fact establishes exploitation success, attacker access, or privilege.",
        "persistence_lateral_movement": "No source fact establishes persistence or lateral movement.",
        "affected_entities": "EntityType and source-record counts are included as metadata only; affected status and affected-entity counts are not reported.",
        "data_access_exfiltration": "No fact establishes data access, exfiltration, or data sensitivity.",
        "service_disruption": "No service-impact or outage-duration fact is supplied.",
        "asset_criticality": "No asset or business-service criticality fact is supplied.",
        "containment_recovery": "No permitted source fact establishes containment or recovery status.",
        "incident_event_timeline": "Ordered alert/evidence-record timestamps are added as a limited proxy; underlying incident action/outcome chronology is not reported and source times may be perturbed.",
        "human_readable_description": "The local packet contains coded metadata but no readable alert/event narrative.",
    }
    coverage_rows = [
        {
            "requested_evidence_field": display,
            "cases_with_requested_fact": 0,
            "cases_marked_not_reported": EXPECTED_CASES,
            "cases_with_related_source_metadata_only": related_metadata.get(topic, 0),
            "coverage_note": coverage_notes[topic],
        }
        for topic, display in REQUESTED_FIELDS
    ]

    # Write into a temporary sibling and rename only after every output is
    # complete. Existing package files and the private key remain untouched.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = output_dir.with_name(output_dir.name + ".tmp")
    if temp_dir.exists():
        raise FileExistsError(f"Refusing to overwrite temporary output directory: {temp_dir}")
    temp_dir.mkdir()
    write_csv(temp_dir / "evidence_items.csv", all_items, EVIDENCE_COLUMNS)
    write_csv(temp_dir / "coverage_report.csv", coverage_rows, COVERAGE_COLUMNS)
    write_csv(temp_dir / "case_coverage.csv", case_rows, CASE_COLUMNS)
    for filename, rows in updated_reviewers.items():
        write_csv(temp_dir / filename, rows, tuple(rows[0].keys()))

    no_metadata_text = (
        "None. Every case has a new source timestamp or entity-record metadata item."
        if not no_metadata_case_ids else ", ".join(sorted(no_metadata_case_ids))
    )
    lines = [
        "# GUIDE severity evidence coverage",
        "",
        f"- Cases scanned: {EXPECTED_CASES}",
        f"- GUIDE source SHA-256: {source_hash}",
        f"- Original evidence items retained: {len(original_items)}",
        f"- New evidence items added: {len(new_items)}",
        f"- Cases with ordered source-record timestamps: {cases_with_timestamps}/{EXPECTED_CASES}",
        f"- Cases with associated entity-record metadata: {cases_with_entities}/{EXPECTED_CASES}",
        "- Cases with a new severity-determining outcome or impact fact: 0/400",
        "",
        "## Requested evidence fields",
        "",
        "| Field | Cases with requested fact | Marked not reported | Related metadata only | Note |",
        "|---|---:|---:|---:|---|",
    ]
    for row in coverage_rows:
        lines.append(
            f"| {row['requested_evidence_field']} | {row['cases_with_requested_fact']} "
            f"| {row['cases_marked_not_reported']} | {row['cases_with_related_source_metadata_only']} "
            f"| {row['coverage_note']} |"
        )
    lines.extend(
        [
            "",
            "## Cases with no new source metadata fact",
            "",
            no_metadata_text,
            "",
            "## Interpretation",
            "",
            "The local GUIDE CSV supplies alert/evidence metadata, not incident narratives. Timestamp items provide an "
            "ordered view of source-record timestamps only; they do not reconstruct attack actions or outcomes. Entity "
            "summaries count distinct GUIDE evidence-record IDs by EntityType, not affected people/assets. Outcome, "
            "exploitation, persistence, impact, criticality, response, and readable-description facts remain not reported "
            "for all 400 cases. No severity, confidence, likelihood, impact, or risk-index label was assigned.",
            "",
            "The original v1 evidence table, reviewer forms, manifest, and private source key were not modified. "
            "This version contains copied blank reviewer forms with unchanged case IDs and updated complete evidence-ID lists.",
        ]
    )
    (temp_dir / "coverage_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    readme = [
        "# GUIDE synopsis severity review — richer evidence package",
        "",
        "Use the reviewer CSVs in this directory with this directory's evidence_items.csv. The package preserves all "
        "400 case IDs and original metadata items, then adds source-traceable timestamps/entity metadata and explicit "
        "not-reported notices. The private mapping remains outside this directory.",
        "",
        "- Reviewer 1 receives reviewer_1.csv only; Reviewer 2 receives reviewer_2.csv only.",
        "- Give both reviewers evidence_items.csv, coverage_report.md, REVIEWER_INSTRUCTIONS.md, and docs/SEVERITY_FRAMEWORK.md.",
        "- Do not share one reviewer's decisions with the other before both forms are returned and locked.",
        "- This package assigns no severity or numeric scores. Timestamp/entity metadata does not prove compromise, affected scope, or impact.",
        "- Do not distribute the private source-key file.",
        "",
        "After both forms are locked, evaluate using this package's evidence_items.csv and a new results directory.",
    ]
    (temp_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    reviewer_instructions = [
        "# Independent human severity review instructions",
        "",
        "## Files",
        "",
        "- Reviewer 1: complete only reviewer_1.csv.",
        "- Reviewer 2: complete only reviewer_2.csv.",
        "- Both reviewers receive evidence_items.csv, coverage_report.md, this instruction file, and the project rubric at docs/SEVERITY_FRAMEWORK.md.",
        "",
        "## Review process",
        "",
        "Review all 400 case IDs independently. For each case, read every evidence_items.csv row with the same case_id. "
        "Cite the exact evidence_id values that support each material decision. Do not discuss decisions or progress with "
        "the other reviewer until both completed forms have been returned and locked. These are human ratings; do not use "
        "AI-generated labels or predictions as annotation advice.",
        "",
        "Complete every severity dimension and abnormality field according to the rubric. Distinguish UNKNOWN, NOT_OBSERVED, "
        "NOT_APPLICABLE, INSUFFICIENT_EVIDENCE, and explicit NO_IMPACT_EVIDENCED. Missing information is not evidence of no impact.",
        "",
        "If the packet is insufficient to choose a severity without guessing, select INSUFFICIENT, explain what is missing, "
        "and leave severity, confidence, likelihood, and impact ratings blank. If sufficient, assign exactly one of LOW, "
        "MEDIUM, HIGH, or CRITICAL; include the required rationale, confidence, and evidence-backed 0–4 likelihood and "
        "impact ratings with citations. Do not calculate the derived risk index; the evaluator calculates it only when eligible.",
        "",
        "## Limits of this GUIDE source",
        "",
        "This packet has 400 selected alert anchors, one per distinct GUIDE incident. It preserves the original GUIDE "
        "metadata and adds source-record timestamps and entity-type record counts where available. A timestamp is a "
        "source-record time, may be perturbed, and does not establish an attack step or event outcome. EntityType counts "
        "are counts of GUIDE evidence-record IDs, not counts of affected assets, accounts, or users. The source does not "
        "provide readable incident narratives or confirmed outcome/impact facts for these requested fields. Treat every "
        "not-reported item as missing information, not proof that an event or impact did not occur.",
        "",
        "Do not infer severity from an entity count, timestamp, coded alert metadata, or missing field. Do not add or "
        "infer facts from another dataset; none is linked to these GUIDE case IDs.",
        "",
        "## Return and evaluation",
        "",
        "Preserve all rows, case IDs, and column names. Save a completed copy; do not overwrite the blank template. "
        "Return it to the coordinator. After both files are locked, the coordinator can run:",
        "",
        "    python scripts/evaluate_severity_reviews.py --reviewer-1 data/risk_assessment/guide_synopsis_alert_review_v2/reviewer_1_completed.csv --reviewer-2 data/risk_assessment/guide_synopsis_alert_review_v2/reviewer_2_completed.csv --evidence-items data/risk_assessment/guide_synopsis_alert_review_v2/evidence_items.csv --output-dir results/guide_synopsis_alert_review_v2_run1",
        "",
        "Use a new, empty output directory. Agreement is calculated only on complete, jointly sufficient severity pairs; "
        "report the reviewed count separately from the number of sufficient labelled cases. The evaluator does not adjudicate.",
    ]
    (temp_dir / "REVIEWER_INSTRUCTIONS.md").write_text(
        "\n".join(reviewer_instructions) + "\n",
        encoding="utf-8",
    )

    output_names = (
        "evidence_items.csv", "coverage_report.csv", "coverage_report.md",
        "case_coverage.csv", "reviewer_1.csv", "reviewer_2.csv", "README.md",
        "REVIEWER_INSTRUCTIONS.md",
    )
    output_hashes = {name: sha256_file(temp_dir / name) for name in output_names}
    manifest = {
        "package": "GUIDE synopsis alert review v2, richer evidence",
        "source_dataset": "Microsoft GUIDE training CSV",
        "source_path": "data/datasets/guide/GUIDE_Train.csv",
        "source_sha256": source_hash,
        "source_manifest": "data/risk_assessment/guide_synopsis_alert_review_v1/manifest.json",
        "private_key_path": "data/risk_assessment/private/guide_synopsis_alert_review_v1/case_source_key.csv",
        "private_key_modified": False,
        "case_count": EXPECTED_CASES,
        "case_ids_changed": False,
        "severity_labels_assigned": False,
        "numeric_scores_assigned": False,
        "original_evidence_rows_retained": len(original_items),
        "new_evidence_rows_added": len(new_items),
        "cases_with_requested_severity_facts": 0,
        "cases_with_source_record_timestamps": cases_with_timestamps,
        "cases_with_entity_type_record_metadata": cases_with_entities,
        "source_columns_used": ["Id", "OrgId", "IncidentId", "AlertId", "Timestamp", "EntityType"],
        "restricted_label_action_model_columns_exported": [],
        "output_sha256": output_hashes,
    }
    (temp_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    temp_dir.rename(output_dir)
    print(json.dumps(
        {
            "output_dir": str(output_dir),
            "cases": EXPECTED_CASES,
            "original_evidence_items_retained": len(original_items),
            "new_evidence_items_added": len(new_items),
            "total_evidence_items": len(all_items),
            "cases_with_timestamp_metadata": cases_with_timestamps,
            "cases_with_entity_record_metadata": cases_with_entities,
            "cases_with_no_new_source_metadata_facts": len(no_metadata_case_ids),
            "source_sha256": source_hash,
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
