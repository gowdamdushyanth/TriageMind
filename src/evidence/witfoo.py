"""Read-only WitFoo incident-signal grouping for blinded evidence review."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.evidence.models import EvidenceItem, EvidencePacket


WITFOO_SIGNALS = Path("data/datasets/WitFoo_Precinct6/raw/signals/incident_signals.parquet")
WITFOO_VERSION = "2.1.0 (local dataset card)"
WITFOO_WITHHELD_FIELDS = (
    "label_binary",
    "label_confidence",
    "attack_techniques",
    "attack_tactics",
    "defense_techniques",
    "severity",
    "suspicion_score",
    "disposition",
    "disposition_category",
    "is_false_positive",
    "status_name",
    "matched_rules",
    "set_roles",
    "mo_name",
    "lifecycle_stage",
)

_SAFE_COLUMNS = (
    "timestamp",
    "org_id",
    "artifact_id",
    "message_type",
    "stream_name",
    "src_ip",
    "dst_ip",
    "src_port",
    "dst_port",
    "protocol",
    "src_host",
    "dst_host",
    "action",
    "message_sanitized",
    "product_name",
    "vendor_name",
    "incident_ids",
)


def _incident_ids(value: Any) -> list[str]:
    if not value:
        return []
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return list(dict.fromkeys(str(item) for item in parsed if item))


def _timestamp(value: Any) -> str:
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return ""


def load_witfoo_signal_groups(
    parquet_path: str | Path = WITFOO_SIGNALS,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    """Load only evidence-safe columns; labels/scores are never returned."""

    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "PyArrow is required to read the local WitFoo Parquet files."
        ) from exc

    table = parquet.read_table(parquet_path, columns=list(_SAFE_COLUMNS))
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    malformed = 0
    unlinked = 0
    shared_signal_rows = 0
    shared_incident_ids: set[str] = set()
    all_incident_ids: set[str] = set()

    for row in table.to_pylist():
        raw_ids = row.pop("incident_ids", None)
        ids = _incident_ids(raw_ids)
        all_incident_ids.update(ids)
        if raw_ids and not ids:
            malformed += 1
            continue
        if len(ids) > 1:
            shared_signal_rows += 1
            shared_incident_ids.update(ids)
            continue
        if len(ids) != 1:
            unlinked += 1
            continue
        row["incident_id"] = ids[0]
        groups[ids[0]].append(row)

    non_overlapping_groups = {
        incident_id: rows
        for incident_id, rows in groups.items()
        if incident_id not in shared_incident_ids
    }
    return non_overlapping_groups, {
        "source_rows": table.num_rows,
        "unique_incident_ids_in_source": len(all_incident_ids),
        "incident_ids_with_at_least_one_single_linked_row": len(groups),
        "incident_ids_with_any_shared_signal_excluded": len(shared_incident_ids),
        "non_overlapping_incident_ids": len(non_overlapping_groups),
        "unlinked_rows": unlinked,
        "malformed_incident_link_rows": malformed,
        "rows_linked_to_multiple_incidents_excluded": shared_signal_rows,
    }


def witfoo_candidate(incident_id: str, rows: list[dict[str, Any]]) -> bool:
    """Select packets with a bounded, non-overlapping set of event records."""

    return (
        bool(incident_id)
        and 2 <= len(rows) <= 20
        and all(row.get("incident_id") == incident_id for row in rows)
        and any(str(row.get("message_sanitized") or "").strip() for row in rows)
    )


def make_witfoo_packet(
    incident_id: str,
    rows: list[dict[str, Any]],
    *,
    source_version: str = WITFOO_VERSION,
) -> EvidencePacket:
    """Create a telemetry-only incident packet; do not expose dataset labels."""

    case_suffix = hashlib.sha256(incident_id.encode("utf-8")).hexdigest()[:10].upper()
    case_id = f"WIT-{case_suffix}"
    ordered = sorted(
        rows,
        key=lambda row: (_timestamp_sort_key(row.get("timestamp")), str(row.get("artifact_id") or "")),
    )
    items: list[EvidenceItem] = []
    for row in ordered:
        artifact_id = str(row.get("artifact_id") or "")
        context_fields = (
            ("message_type", "message type"),
            ("action", "action"),
            ("stream_name", "stream"),
            ("product_name", "product"),
            ("vendor_name", "vendor"),
            ("protocol", "protocol"),
            ("src_ip", "source IP"),
            ("dst_ip", "destination IP"),
            ("src_port", "source port"),
            ("dst_port", "destination port"),
            ("src_host", "source host"),
            ("dst_host", "destination host"),
        )
        details = [
            f"{label}: {row[key]}"
            for key, label in context_fields
            if row.get(key) not in (None, "")
        ]
        message = str(row.get("message_sanitized") or "").strip()
        if message:
            details.append(f"sanitized event message: {message}")
        timestamp = _timestamp(row.get("timestamp"))
        if timestamp:
            details.insert(0, f"event timestamp: {timestamp}")
        items.append(
            EvidenceItem(
                evidence_id=f"{case_id}-E{len(items) + 1:03d}",
                evidence_class="sanitized_source_event",
                text="; ".join(details)[:5000],
                source_path="signals/incident_signals.parquet",
                source_record_id=incident_id,
                source_pointer=f"/artifact_id={artifact_id}",
                source_timestamp=timestamp,
                limitations=(
                    "Sanitized, dataset-provided event record; not the original raw telemetry.",
                ),
            )
        )

    return EvidencePacket(
        case_id=case_id,
        source_dataset="WitFoo Precinct6",
        source_version=source_version,
        record_granularity="incident-linked security events",
        source_record_id=incident_id,
        source_reference=f"signals/incident_signals.parquet#incident_id={incident_id}",
        evidence_summary=(
            f"{len(items)} linked, sanitized event records are included. "
            "No severity or incident label is inferred by this adapter."
        ),
        evidence_items=tuple(items),
        limitations=(
            "The public dataset is a deterministic companion subset, not the 100M full-capture release.",
            "WitFoo labels, suspicion scores, ATT&CK tags, disposition, and generated attack reports are withheld from this review packet.",
            "The dataset's labels are machine-derived, not independent analyst-adjudicated severity ground truth.",
            "Asset criticality and business impact may be unavailable; do not treat missing context as low severity.",
        ),
        attribution="WitFoo Precinct6 Cybersecurity Dataset v2.1.0, Apache-2.0; cite DOI 10.57967/hf/12080.",
    )


def _timestamp_sort_key(value: Any) -> float:
    try:
        parsed = float(value)
        return parsed if parsed == parsed and abs(parsed) != float("inf") else 0.0
    except (TypeError, ValueError, OverflowError):
        return 0.0

