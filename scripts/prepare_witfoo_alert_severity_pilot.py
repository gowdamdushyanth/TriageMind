"""Prepare a blinded, blank WitFoo lead-signal severity feasibility pilot.

The source unit is one dataset-defined live incident-lead signal per
non-overlapping incident group. It is not assumed to be a conventional SOC
alert or a confirmed attack. No source label is copied into reviewer materials.
The script is read-only against source data and refuses existing outputs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import re
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.severity.rubric import IMPACT_DIMENSIONS, SEVERITY_LABELS


SOURCE = ROOT / "data/datasets/WitFoo_Precinct6/raw/signals/signals.parquet"
OUTPUT = ROOT / "data/risk_assessment/witfoo_alert_severity_pilot_v1"
PRIVATE_OUTPUT = ROOT / "data/risk_assessment/private/witfoo_alert_severity_pilot_v1"
SEED = 20261205
SAMPLE_SIZE = 50
DATASET_VERSION = "WitFoo Precinct6 v2.1.0"
DOI = "https://doi.org/10.57967/hf/12080"

READ_COLUMNS = (
    "artifact_id",
    "incident_ids",
    "timestamp",
    "event_time",
    "timestamp_source",
    "message_type",
    "stream_name",
    "action",
    "message_sanitized",
    "src_ip",
    "dst_ip",
    "src_host",
    "dst_host",
    "src_port",
    "dst_port",
    "protocol",
    "product_name",
    "vendor_name",
    "label_binary",
)
WITHHELD_FIELDS = (
    "label_binary",
    "label_confidence",
    "severity",
    "suspicion_score",
    "attack_techniques",
    "attack_tactics",
    "defense_techniques",
    "matched_rules",
    "set_roles",
    "mo_name",
    "lifecycle_stage",
    "disposition",
    "disposition_category",
    "is_false_positive",
    "status_name",
    "generated attack reports",
    "organization identifiers",
)
COMMON_COLUMNS = (
    "case_id",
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
DIMENSION_COLUMNS = tuple(
    column
    for dimension in IMPACT_DIMENSIONS
    for column in (
        f"{dimension}_status",
        f"{dimension}_level",
        f"{dimension}_evidence_ids",
        f"{dimension}_notes",
    )
)
REVIEW_COLUMNS = (
    "evidence_sufficiency",
    "severity",
    "confidence_level",
    "likelihood_rating_0_4",
    "likelihood_evidence_ids",
    "impact_rating_0_4",
    "impact_evidence_ids",
    "rationale",
    "missing_information",
    "contradictory_evidence",
    "reviewer_notes",
)
REVIEWER_COLUMNS = (*COMMON_COLUMNS, *DIMENSION_COLUMNS, *REVIEW_COLUMNS)
ADJUDICATION_COLUMNS = (
    *COMMON_COLUMNS,
    "reviewer_1_evidence_sufficiency",
    "reviewer_1_severity",
    "reviewer_1_confidence",
    "reviewer_1_likelihood_rating_0_4",
    "reviewer_1_impact_rating_0_4",
    "reviewer_1_rationale",
    "reviewer_2_evidence_sufficiency",
    "reviewer_2_severity",
    "reviewer_2_confidence",
    "reviewer_2_likelihood_rating_0_4",
    "reviewer_2_impact_rating_0_4",
    "reviewer_2_rationale",
    "adjudicator_final_severity",
    "adjudication_explanation",
    "adjudication_status",
    "unresolved_reason",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        result = json.dumps(value, ensure_ascii=False)
    else:
        result = value if isinstance(value, str) else str(value)
    if result[:1] in ("=", "+", "-", "@"):
        return "'" + result
    return result


def parse_incident_ids(value: Any) -> list[str]:
    if not value:
        return []
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(parsed, list):
        return []
    return list(dict.fromkeys(str(item) for item in parsed if item))


def numeric_sort(value: Any) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else math.inf
    except (TypeError, ValueError, OverflowError):
        return math.inf


def iso_utc(value: Any) -> str:
    number = numeric_sort(value)
    if not math.isfinite(number):
        return ""
    return datetime.fromtimestamp(number, tz=timezone.utc).isoformat()


def hash_rank(seed: int, incident_id: str) -> str:
    return hashlib.sha256(f"{seed}|{incident_id}".encode("utf-8")).hexdigest()


def hash_case_id(incident_id: str, artifact_id: str) -> str:
    suffix = hashlib.sha256(f"{incident_id}|{artifact_id}".encode("utf-8")).hexdigest()[:12]
    return f"WFA-{suffix.upper()}"


def text_has_outcome_keyword(message: str) -> bool:
    """A lexical diagnostic only; a hit is not a verified outcome."""

    return bool(
        re.search(
            r"\b(outcome|success(?:ful)?|failure|failed|blocked|denied|permitted|allowed|executed|completed)\b",
            message or "",
            flags=re.IGNORECASE,
        )
    )


def candidate_frame() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        import pyarrow.dataset as ds
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyArrow is required to read the local WitFoo Parquet dataset.") from exc

    parquet = pq.ParquetFile(SOURCE)
    live_row_count = parquet.metadata.num_rows
    table = ds.dataset(SOURCE, format="parquet").to_table(
        columns=list(READ_COLUMNS),
        # This source label defines the dataset's lead-signal candidate frame.
        # It is used only for frame construction and is never emitted to reviewers.
        filter=ds.field("label_binary") == "malicious",
    )
    lead_rows = table.to_pylist()
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    shared_incident_ids: set[str] = set()
    all_incident_ids: set[str] = set()
    shared_lead_rows = 0
    unlinked_lead_rows = 0
    malformed_lead_rows = 0
    lead_artifact_ids: list[str] = []

    for row in lead_rows:
        artifact_id = str(row.get("artifact_id") or "")
        if artifact_id:
            lead_artifact_ids.append(artifact_id)
        raw_ids = row.get("incident_ids")
        incident_ids = parse_incident_ids(raw_ids)
        all_incident_ids.update(incident_ids)
        if raw_ids and not incident_ids:
            malformed_lead_rows += 1
            continue
        if len(incident_ids) > 1:
            shared_lead_rows += 1
            shared_incident_ids.update(incident_ids)
            continue
        if len(incident_ids) == 0:
            unlinked_lead_rows += 1
            continue
        row["incident_id"] = incident_ids[0]
        groups[incident_ids[0]].append(row)

    non_shared = {
        incident_id: rows
        for incident_id, rows in groups.items()
        if incident_id not in shared_incident_ids
    }
    anchors: dict[str, dict[str, Any]] = {}
    for incident_id, rows in non_shared.items():
        anchors[incident_id] = min(
            rows,
            key=lambda row: (
                numeric_sort(row.get("event_time")),
                numeric_sort(row.get("timestamp")),
                str(row.get("artifact_id") or ""),
            ),
        )

    duplicate_lead_artifact_ids = len(lead_artifact_ids) - len(set(lead_artifact_ids))
    anchor_rows = list(anchors.values())
    profile = {
        "source_live_rows": live_row_count,
        "dataset_defined_malicious_lead_rows": len(lead_rows),
        "distinct_lead_artifact_ids": len(set(lead_artifact_ids)),
        "duplicate_lead_artifact_ids": duplicate_lead_artifact_ids,
        "incident_ids_across_lead_rows": len(all_incident_ids),
        "single_link_groups_before_shared_group_exclusion": len(groups),
        "shared_lead_rows_linked_to_multiple_incidents": shared_lead_rows,
        "incident_ids_touched_by_shared_leads": len(shared_incident_ids),
        "single_link_groups_touched_by_shared_leads": len(set(groups) & shared_incident_ids),
        "unlinked_lead_rows": unlinked_lead_rows,
        "malformed_lead_link_rows": malformed_lead_rows,
        "non_shared_incident_groups": len(non_shared),
        "lead_rows_within_non_shared_groups": sum(len(rows) for rows in non_shared.values()),
        "one_anchor_per_non_shared_group": len(anchor_rows),
        "anchors_with_nonempty_sanitized_message": sum(
            bool(str(row.get("message_sanitized") or "").strip()) for row in anchor_rows
        ),
        "anchors_with_timestamp": sum(math.isfinite(numeric_sort(row.get("timestamp"))) for row in anchor_rows),
        "anchors_with_event_time": sum(math.isfinite(numeric_sort(row.get("event_time"))) for row in anchor_rows),
        "anchors_without_finite_event_time": sum(not math.isfinite(numeric_sort(row.get("event_time"))) for row in anchor_rows),
        "anchors_with_timestamp_source_artifact_timeuuid": sum(
            row.get("timestamp_source") == "artifact.timeuuid" for row in anchor_rows
        ),
        "anchor_messages_matching_outcome_keyword_scan": sum(
            text_has_outcome_keyword(str(row.get("message_sanitized") or ""))
            for row in anchor_rows
        ),
        "anchor_action_counts": dict(Counter(str(row.get("action") or "NOT_REPORTED") for row in anchor_rows)),
        "anchor_message_type_counts": dict(
            Counter(str(row.get("message_type") or "NOT_REPORTED") for row in anchor_rows)
        ),
    }
    return [(incident_id, non_shared[incident_id], anchor) for incident_id, anchor in anchors.items()], profile


def build_evidence(case_id: str, row: dict[str, Any]) -> dict[str, Any]:
    fields = (
        ("message_type", "Source event type"),
        ("stream_name", "Source stream"),
        ("action", "Source event action"),
        ("product_name", "Product field"),
        ("vendor_name", "Vendor field"),
        ("protocol", "Protocol field"),
        ("src_ip", "Sanitized source address field"),
        ("src_host", "Sanitized source host field"),
        ("src_port", "Source port field"),
        ("dst_ip", "Sanitized destination address field"),
        ("dst_host", "Sanitized destination host field"),
        ("dst_port", "Destination port field"),
    )
    details: list[str] = []
    event_time = iso_utc(row.get("event_time"))
    ingest_time = iso_utc(row.get("timestamp"))
    if event_time:
        details.append(f"Source event time (event_time): {event_time}")
    else:
        details.append("Source event time field (event_time): not reported (null or NaN in the source row)")
    if ingest_time:
        details.append(
            "Dataset timestamp (timestamp; the dataset card defines this live-row value as "
            f"Precinct artifact-time/ingest time): {ingest_time}"
        )
    if row.get("timestamp_source"):
        details.append(f"timestamp_source field: {row['timestamp_source']}")
    for field, label in fields:
        value = row.get(field)
        if value not in (None, ""):
            details.append(f"{label}: {value}")
    message = str(row.get("message_sanitized") or "").strip()
    if message:
        details.append(f"Sanitized source event message: {message}")

    artifact_id = str(row.get("artifact_id") or "")
    limitations = [
        "This is one sanitized dataset event record, not the original customer SOC alert or raw telemetry.",
        "A dataset-defined incident-lead signal is not independently verified as a conventional alert or confirmed attack.",
        "The packet contains no surrounding live traffic, graph, generated report, or other incident-lead records.",
        "No business-service criticality, confirmed operational impact, data-loss finding, containment outcome, or recovery finding is supplied in this packet.",
        "Source message/action fields are not by themselves confirmation of attack success, prevention, or no impact.",
        "The structured source event_time is not reported for this row; any time embedded in the sanitized message remains source text, not a normalized timestamp field.",
    ]
    return {
        "case_id": case_id,
        "evidence_id": f"{case_id}-E001",
        "evidence_class": "sanitized_source_event",
        "evidence_text": "; ".join(details),
        "source_path": "data/datasets/WitFoo_Precinct6/raw/signals/signals.parquet",
        "source_record_id": artifact_id,
        "source_pointer": f"/artifact_id={artifact_id}",
        "source_url": DOI,
        "source_timestamp": event_time or "not reported in structured event_time field",
        "limitations": limitations,
    }


def packet_and_review_row(incident_id: str, rows: list[dict[str, Any]], anchor: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    artifact_id = str(anchor.get("artifact_id") or "")
    case_id = hash_case_id(incident_id, artifact_id)
    item = build_evidence(case_id, anchor)
    limitations = [
        "WitFoo Precinct6 v2.1.0 is a sanitized deterministic companion subset, not the full 100M-row capture.",
        "WitFoo source labels, event severity, scores, ATT&CK mappings, rule matches, dispositions, and generated reports are withheld.",
        "The case unit is one source-selected incident-lead signal. Its equivalence to an alert-level synopsis unit has not been established.",
        "Only the selected lead signal is supplied. Context signals in the same incident group are intentionally not included in this pilot.",
        "Do not infer severity, success, impact, or no impact from missing information or from the source action field.",
    ]
    evidence_summary = (
        "One sanitized live incident-lead signal candidate is supplied as the primary record. "
        "It is not independently verified as a SOC alert, and no severity conclusion is provided."
    )
    attribution = f"WitFoo Precinct6 Cybersecurity Dataset v2.1.0, Apache-2.0; {DOI}."
    packet = {
        "case_id": case_id,
        "source_dataset": "WitFoo Precinct6",
        "source_version": DATASET_VERSION,
        "record_granularity": "one live incident-lead signal candidate; alert equivalence unverified",
        "source_record_id": artifact_id,
        "source_reference": f"signals/signals.parquet#/artifact_id={artifact_id}",
        "evidence_summary": evidence_summary,
        "evidence_items": [item],
        "limitations": limitations,
        "attribution": attribution,
        "selection_note": "Selected from dataset-defined malicious lead rows for candidate-frame construction; that source label is withheld and is not a human reference label.",
    }
    common = {
        "case_id": case_id,
        "source_dataset": "WitFoo Precinct6",
        "source_version": DATASET_VERSION,
        "record_granularity": packet["record_granularity"],
        # Keep the raw pointer in the evidence table; the reviewer form uses a pseudonymous ID.
        "source_record_id": case_id,
        "source_reference": "signals/signals.parquet; source record pointer is in the cited evidence item",
        "evidence_packet_reference": f"evidence_packets.jsonl#case_id={case_id}",
        "evidence_items_file_reference": f"evidence_items.csv#case_id={case_id}",
        "available_evidence_ids": item["evidence_id"],
        "evidence_summary": evidence_summary,
        "packet_limitations": json.dumps(limitations, ensure_ascii=False),
        "attribution": attribution,
        "source_label_handling": (
            "WitFoo labels, event-severity fields, scores, ATT&CK mappings, rule matches, "
            "dispositions, and generated reports are withheld and are not mapped to severity."
        ),
    }
    reviewer = dict(common)
    for dimension in IMPACT_DIMENSIONS:
        reviewer.update(
            {
                f"{dimension}_status": "",
                f"{dimension}_level": "",
                f"{dimension}_evidence_ids": "",
                f"{dimension}_notes": "",
            }
        )
    reviewer.update({column: "" for column in REVIEW_COLUMNS})
    reviewer = {column: safe_cell(reviewer.get(column, "")) for column in REVIEWER_COLUMNS}
    key = {
        "case_id": case_id,
        "source_incident_uuid": incident_id,
        "anchor_artifact_id": artifact_id,
        "source_path": "data/datasets/WitFoo_Precinct6/raw/signals/signals.parquet",
        "anchor_event_time_utc": iso_utc(anchor.get("event_time")) or "not reported",
        "anchor_ingest_timestamp_utc": iso_utc(anchor.get("timestamp")),
        "candidate_group_lead_row_count": str(len(rows)),
    }
    return packet, reviewer, key


def write_csv(path: Path, rows: list[dict[str, Any]], columns: tuple[str, ...] | list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: safe_cell(row.get(column, "")) for column in columns})


def validate_csv_cell_lengths(paths: list[Path], limit: int = 30000) -> dict[str, int]:
    maxima: dict[str, int] = {}
    for path in paths:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            next(reader, None)
            maximum = max((len(cell) for row in reader for cell in row), default=0)
        if maximum > limit:
            raise ValueError(f"{path.name} contains a {maximum}-character cell (limit {limit}).")
        maxima[path.name] = maximum
    return maxima


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare() -> dict[str, Any]:
    if OUTPUT.exists() or PRIVATE_OUTPUT.exists():
        raise FileExistsError(
            "Public pilot output or private source-key directory already exists; refusing to overwrite."
        )
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)

    candidates, profile = candidate_frame()
    if len(candidates) < SAMPLE_SIZE:
        raise ValueError(f"Need {SAMPLE_SIZE} non-shared groups; found {len(candidates)}.")
    candidate_by_id = {incident_id: (rows, anchor) for incident_id, rows, anchor in candidates}
    ordered_ids = sorted(
        candidate_by_id,
        key=lambda incident_id: (hash_rank(SEED, incident_id), incident_id),
    )
    selected_ids = ordered_ids[:SAMPLE_SIZE]
    built = [
        packet_and_review_row(incident_id, *candidate_by_id[incident_id])
        for incident_id in selected_ids
    ]
    built.sort(key=lambda value: value[0]["case_id"])
    packets = [item[0] for item in built]
    reviewer_base = [item[1] for item in built]
    private_keys = [item[2] for item in built]

    evidence_rows = [item for packet in packets for item in packet["evidence_items"]]
    common_by_case = {row["case_id"]: row for row in reviewer_base}
    adjudication_rows: list[dict[str, str]] = []
    for row in reviewer_base:
        adjudication = dict(row)
        adjudication.update(
            {
                "reviewer_1_evidence_sufficiency": "",
                "reviewer_1_severity": "",
                "reviewer_1_confidence": "",
                "reviewer_1_likelihood_rating_0_4": "",
                "reviewer_1_impact_rating_0_4": "",
                "reviewer_1_rationale": "",
                "reviewer_2_evidence_sufficiency": "",
                "reviewer_2_severity": "",
                "reviewer_2_confidence": "",
                "reviewer_2_likelihood_rating_0_4": "",
                "reviewer_2_impact_rating_0_4": "",
                "reviewer_2_rationale": "",
                "adjudicator_final_severity": "",
                "adjudication_explanation": "",
                "adjudication_status": "PENDING",
                "unresolved_reason": "",
            }
        )
        adjudication_rows.append(adjudication)

    reviewer_orders = {}
    for reviewer_number in (1, 2):
        ordered_rows = sorted(
            reviewer_base,
            key=lambda row: hashlib.sha256(
                f"{SEED}|reviewer-{reviewer_number}|{row['case_id']}".encode("utf-8")
            ).hexdigest(),
        )
        reviewer_orders[str(reviewer_number)] = [row["case_id"] for row in ordered_rows]

    selected_profile = {
        "case_count": len(packets),
        "selected_candidate_group_lead_rows_total": sum(
            int(row["candidate_group_lead_row_count"]) for row in private_keys
        ),
        "selected_anchor_messages_with_nonempty_text": sum(
            bool(packet["evidence_items"][0]["evidence_text"]) for packet in packets
        ),
        "selected_anchor_finite_event_time_fields": sum(
            math.isfinite(numeric_sort(candidate_by_id[incident_id][1].get("event_time")))
            for incident_id in selected_ids
        ),
        "selected_anchor_finite_ingest_timestamps": sum(
            math.isfinite(numeric_sort(candidate_by_id[incident_id][1].get("timestamp")))
            for incident_id in selected_ids
        ),
        "selected_anchor_messages_matching_outcome_keyword_scan": sum(
            text_has_outcome_keyword(str(candidate_by_id[incident_id][1].get("message_sanitized") or ""))
            for incident_id in selected_ids
        ),
        "selected_anchor_action_counts": dict(
            Counter(
                str(candidate_by_id[incident_id][1].get("action") or "NOT_REPORTED")
                for incident_id in selected_ids
            )
        ),
        "selected_anchor_message_type_counts": dict(
            Counter(
                str(candidate_by_id[incident_id][1].get("message_type") or "NOT_REPORTED")
                for incident_id in selected_ids
            )
        ),
        "sampling": "Take the first 50 incident IDs after ascending SHA-256 rank of '<seed>|<incident UUID>'; choose one anchor per group by earliest finite event_time, then timestamp, then artifact_id.",
        "reviewer_ordering": "Same cases and evidence; separate stable SHA-256 orderings for Reviewer 1 and Reviewer 2.",
    }

    public_parent = OUTPUT.parent
    private_parent = PRIVATE_OUTPUT.parent
    public_parent.mkdir(parents=True, exist_ok=True)
    private_parent.mkdir(parents=True, exist_ok=True)
    temp_public = Path(tempfile.mkdtemp(prefix=".witfoo_alert_pilot_", dir=public_parent))
    temp_private = Path(tempfile.mkdtemp(prefix=".witfoo_alert_pilot_key_", dir=private_parent))
    try:
        write_csv(temp_public / "evidence_items.csv", evidence_rows, (
            "case_id", "evidence_id", "evidence_class", "evidence_text", "source_path",
            "source_record_id", "source_pointer", "source_url", "source_timestamp", "limitations",
        ))
        (temp_public / "evidence_packets.jsonl").write_text(
            "".join(json.dumps(packet, ensure_ascii=False, sort_keys=True) + "\n" for packet in packets),
            encoding="utf-8",
        )
        write_csv(temp_public / "reviewer_1.csv", [common_by_case[x] for x in reviewer_orders["1"]], REVIEWER_COLUMNS)
        write_csv(temp_public / "reviewer_2.csv", [common_by_case[x] for x in reviewer_orders["2"]], REVIEWER_COLUMNS)
        write_csv(temp_private / "adjudication_template.csv", adjudication_rows, ADJUDICATION_COLUMNS)
        write_csv(temp_private / "case_source_key.csv", private_keys, (
            "case_id", "source_incident_uuid", "anchor_artifact_id", "source_path",
            "anchor_event_time_utc", "anchor_ingest_timestamp_utc", "candidate_group_lead_row_count",
        ))

        reviewer_instructions = (
            "# Reviewer instructions: WitFoo 50-case feasibility pilot\n\n"
            "Read this sheet and the supplied `docs/SEVERITY_FRAMEWORK.md` before rating any case. The framework contains the full definitions and examples for LOW, MEDIUM, HIGH, and CRITICAL.\n\n"
            "## What the evidence is\n\n"
            "Each case contains one sanitized live event signal from WitFoo Precinct6 v2.1.0. The source dataset calls it an incident lead, but this does not prove it is a conventional SOC alert or a confirmed attack. Each case has one evidence item, E001. The packet does not include surrounding traffic, sibling signals, graph context, a customer SOC alert, business impact, asset criticality, or containment/recovery findings.\n\n"
            "For these 50 cases, the structured source `event_time` is not reported. The separate `timestamp` is the dataset's Precinct artifact/ingest clock. A time embedded in a message is source text, not a normalized `event_time`. Do not infer an outcome or impact from a source action such as `block`.\n\n"
            "## Work independently\n\n"
            "Use only your assigned reviewer CSV, this instruction sheet, the severity framework, the allowed-value reference, and the shared read-only `evidence_items.csv`. Both reviewer forms contain the same cases in different row orders; the shared evidence table is identical for both. Do not discuss or exchange ratings, rationales, or progress; do not view the other reviewer's file. Keep case IDs and column headers unchanged, and return only your completed form to the coordinator.\n\n"
            "Do not use WitFoo source labels, event-severity fields, scores, ATT&CK mappings, rule matches, dispositions, or generated reports as TriageMind severity evidence. Cite packet evidence IDs for every material judgment.\n\n"
            "## Enter your assessment\n\n"
            "In `evidence_sufficiency`, enter exactly `SUFFICIENT` or `INSUFFICIENT`. `INSUFFICIENT` means the packet does not let you assign a defensible band without guessing. Explain missing facts in `missing_information`; leave severity, confidence, likelihood, impact, and their evidence-ID fields blank. Missing information is not a zero rating.\n\n"
            "If evidence is sufficient, enter exactly one severity: `LOW`, `MEDIUM`, `HIGH`, or `CRITICAL`. Use the full criteria in the framework, cite evidence IDs in `rationale`, and complete the impact dimensions using the controlled values listed in the allowed-value reference. Confidence (`LOW`, `MODERATE`, `HIGH`) is allowed only for a sufficient case.\n\n"
            "Likelihood and impact are separate human ratings from 0 to 4, as defined in the framework. They are not probabilities or model scores. Cite evidence IDs separately for each rating. Do not use 0 to mean unknown or missing, and do not calculate the combined risk index.\n\n"
            "The controlled values are in `data/risk_assessment/severity_review_v2/allowed_values.json`. This is a feasibility pilot, not the synopsis's recommended 200-500 alert evaluation. A case marked insufficient is a valid pilot finding; do not force a label."
        )
        (temp_public / "reviewer_instructions.md").write_text(reviewer_instructions, encoding="utf-8")

        readme = (
            "# WitFoo independent severity feasibility pilot v1\n\n"
            "This is a 50-case blank feasibility pilot, not the synopsis-sized final evaluation. No severity labels or reviewer decisions have been entered.\n\n"
            "## Review unit and limitations\n\n"
            "Each case presents one sanitized live signal that the source dataset marks as an incident lead. The dataset does not establish that this is a conventional SOC alert or a confirmed attack. Only the selected signal is included. Business impact, asset criticality, surrounding traffic, sibling leads, graph context, containment, and recovery are not supplied. The source action/message do not prove success, prevention, or no impact. Structured `event_time` is not reported for the selected 50 cases; `timestamp` is the ingest/artifact clock.\n\n"
            "## Materials to give reviewers\n\n"
            "Reviewer 1: `reviewer_1.csv`, `evidence_items.csv`, `reviewer_instructions.md`, and `docs/SEVERITY_FRAMEWORK.md`. Reviewer 2: the same shared materials but only `reviewer_2.csv`. Also provide the existing `data/risk_assessment/severity_review_v2/allowed_values.json`. The general reviewer guide refers to an older mixed-source pack; the pilot-specific instructions here govern this WitFoo-only sample.\n\n"
            "Do not share the other reviewer's form, this coordinator README, `manifest.json`, `evidence_packets.jsonl`, or the coordinator-only files in `data/risk_assessment/private/witfoo_alert_severity_pilot_v1/`. Do not compare decisions until both forms are returned and locked.\n\n"
            "After both reviews are locked, use `scripts/evaluate_severity_reviews.py` with the two returned forms and `evidence_items.csv`. Report sufficiency agreement separately from severity agreement. This 50-case pilot does not satisfy the synopsis recommendation of 200-500 alerts; conclusions remain limited.\n\n"
            "Source: WitFoo Precinct6 v2.1.0, Apache-2.0, DOI " + DOI + "."
        )
        (temp_public / "README.md").write_text(readme, encoding="utf-8")

        limits = validate_csv_cell_lengths(
            [temp_public / "evidence_items.csv", temp_public / "reviewer_1.csv", temp_public / "reviewer_2.csv", temp_private / "adjudication_template.csv"]
        )
        manifest = {
            "status": "prepared_blank_feasibility_pilot",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "created_by": "scripts/prepare_witfoo_alert_severity_pilot.py",
            "preparation_script_sha256": sha256_file(Path(__file__).resolve()),
            "python_version": platform.python_version(),
            "dataset_version": DATASET_VERSION,
            "source_input": {
                "path": str(SOURCE.relative_to(ROOT)),
                "bytes": SOURCE.stat().st_size,
                "sha256": sha256_file(SOURCE),
                "parquet_schema_columns": list(READ_COLUMNS),
                "selection_only_source_field": "label_binary == malicious; withheld from both reviewer forms and evidence packets",
            },
            "candidate_frame": profile,
            "candidate_eligibility_audit_stage": {
                "confirmed_eligible_alerts": 0,
                "conditionally_eligible_structural_candidate_groups": profile["non_shared_incident_groups"],
                "human_case_level_insufficient_evidence_decisions": 0,
                "excluded_shared_link_groups": profile["single_link_groups_touched_by_shared_leads"],
                "note": "Zero confirmed eligible means none has been independently established as a defensible alert case before human review. It does not mean zero cases may prove sufficient. Human sufficiency decisions remain blank.",
            },
            "selection": {
                "seed": SEED,
                "sample_size": SAMPLE_SIZE,
                "method": selected_profile["sampling"],
                "anchor_rule": "one anchor per non-shared group; earliest finite event_time, then dataset timestamp, then artifact_id",
                "unit_caveat": "dataset-defined incident-lead signal candidate; equivalence to synopsis alert unit is unverified",
                "sample_profile": selected_profile,
            },
            "reviewer_blinding": {
                "same_cases_and_evidence": True,
                "independently_shuffled_form_orders": True,
                "severity_decisions_entered": False,
                "human_labels_entered": False,
                "source_labels_and_scores_shown": False,
            },
            "severity_labels": list(SEVERITY_LABELS),
            "risk_index_is_validated": False,
            "risk_index_is_probability": False,
            "withheld_source_fields": list(WITHHELD_FIELDS),
            "spreadsheet_cell_limit": 30000,
            "observed_max_cell_lengths": limits,
            "outputs": {},
            "private_key": {},
        }
        for filename in (
            "reviewer_1.csv", "reviewer_2.csv", "evidence_items.csv",
            "evidence_packets.jsonl", "reviewer_instructions.md", "README.md",
        ):
            path = temp_public / filename
            manifest["outputs"][filename] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        key_path = temp_private / "case_source_key.csv"
        manifest["private_key"] = {
            "path": str((PRIVATE_OUTPUT / "case_source_key.csv").relative_to(ROOT)),
            "bytes": key_path.stat().st_size,
            "sha256": sha256_file(key_path),
            "do_not_share_with_reviewers": True,
        }
        adjudication_path = temp_private / "adjudication_template.csv"
        manifest["private_adjudication_template"] = {
            "path": str((PRIVATE_OUTPUT / "adjudication_template.csv").relative_to(ROOT)),
            "bytes": adjudication_path.stat().st_size,
            "sha256": sha256_file(adjudication_path),
            "do_not_share_with_reviewers": True,
        }
        write_json(temp_public / "manifest.json", manifest)

        # Final output paths were checked above and are deliberately never replaced.
        if OUTPUT.exists() or PRIVATE_OUTPUT.exists():
            raise FileExistsError("Output appeared during generation; refusing to replace it.")
        os.replace(temp_public, OUTPUT)
        os.replace(temp_private, PRIVATE_OUTPUT)
    except Exception:
        import shutil

        if temp_public.exists():
            shutil.rmtree(temp_public)
        if temp_private.exists():
            shutil.rmtree(temp_private)
        raise
    return manifest


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2, ensure_ascii=False))
