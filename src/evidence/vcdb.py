"""Read-only VCDB access and source-reported evidence extraction."""

from __future__ import annotations

import hashlib
import json
import pathlib
import zipfile
from collections.abc import Iterator
from typing import Any

from src.evidence.models import EvidenceItem, EvidencePacket


VCDB_ARCHIVE = pathlib.Path("data/datasets/vcdb/raw/VCDB-master.zip")
VCDB_LICENSE = "CC BY-SA 4.0"
_ELIGIBLE_STATUSES = frozenset({"Reviewed", "Finalized"})
_CIA_KEYS = ("confidentiality", "integrity", "availability")


def _nonempty(value: Any) -> bool:
    return value is not None and value != "" and value != [] and value != {}


def iter_vcdb_records(
    archive_path: str | pathlib.Path = VCDB_ARCHIVE,
) -> Iterator[tuple[str, dict[str, Any] | None, str | None]]:
    """Yield public incident JSON records and parse errors without extraction."""

    with zipfile.ZipFile(archive_path) as archive:
        for name in archive.namelist():
            normalized = name.replace("\\", "/")
            if not normalized.lower().endswith(".json"):
                continue
            if "/data/json/" not in normalized.lower():
                continue
            try:
                record = json.loads(archive.read(name))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                yield normalized, None, f"{type(exc).__name__}: {exc}"
                continue
            if not isinstance(record, dict):
                yield normalized, None, "Record root is not a JSON object."
                continue
            yield normalized, record, None


def vcdb_candidate(record: dict[str, Any]) -> bool:
    """Conservative evidence-pack inclusion rule, never a severity label."""

    plus = record.get("plus") or {}
    status = plus.get("analysis_status")
    notes = str(plus.get("analyst_notes") or "").lower()
    if status not in _ELIGIBLE_STATUSES:
        return False
    if any(marker in notes for marker in ("encoded by ai", "claude", "gpt")):
        return False
    reference = record.get("reference")
    if not isinstance(reference, str) or not reference.startswith(("http://", "https://")):
        return False
    if not isinstance(record.get("summary"), str) or not record["summary"].strip():
        return False
    attributes = record.get("attribute") or {}
    return any(_nonempty(attributes.get(key)) for key in _CIA_KEYS)


def _flatten_values(value: Any, pointer: str) -> list[tuple[str, str]]:
    """Flatten only categorical/numeric source values, not analyst notes."""

    output: list[tuple[str, str]] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower() in {"notes", "analyst_notes", "name"}:
                continue
            output.extend(_flatten_values(child, f"{pointer}/{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            output.extend(_flatten_values(child, f"{pointer}/{index}"))
    elif _nonempty(value):
        text = str(value).strip()
        if text:
            output.append((pointer, text[:1200]))
    return output


def make_vcdb_packet(
    record: dict[str, Any],
    archive_member: str,
    *,
    source_version: str = "VCDB repository archive (release not pinned)",
) -> EvidencePacket:
    """Build a packet from explicit source-reported facts, with no severity."""

    source_record_id = str(record.get("incident_id") or pathlib.PurePosixPath(archive_member).stem)
    case_suffix = hashlib.sha256(source_record_id.encode("utf-8")).hexdigest()[:10].upper()
    case_id = f"VCDB-{case_suffix}"
    items: list[EvidenceItem] = []
    url_value = record.get("reference")
    source_url = str(url_value).strip() if isinstance(url_value, str) else ""

    summary = str(record.get("summary") or "").strip()
    if summary:
        items.append(
            EvidenceItem(
                evidence_id=f"{case_id}-E001",
                evidence_class="source_reported",
                text=summary[:5000],
                source_path=archive_member,
                source_record_id=source_record_id,
                source_pointer="/summary",
                source_url=source_url,
                limitations=("This is a curated source summary, not raw telemetry.",),
            )
        )

    fields: list[tuple[str, Any]] = []
    for top in ("action", "asset", "attribute", "timeline", "victim"):
        section = record.get(top)
        if not isinstance(section, dict):
            continue
        if top == "action":
            # Keep coded action/vector/result values; omit notes and actor names.
            fields.extend((f"/{top}{pointer}", value) for pointer, value in _flatten_values(section, ""))
        else:
            fields.extend((f"/{top}{pointer}", value) for pointer, value in _flatten_values(section, ""))

    for pointer, value in fields[:80]:
        items.append(
            EvidenceItem(
                evidence_id=f"{case_id}-E{len(items) + 1:03d}",
                evidence_class="structured_source_field",
                text=f"VCDB source field {pointer} records: {value}",
                source_path=archive_member,
                source_record_id=source_record_id,
                source_pointer=pointer,
                source_url=source_url,
                limitations=("VERIS-coded/source-reported information; not independently verified by this adapter.",),
            )
        )

    timeline = record.get("timeline") or {}
    incident = timeline.get("incident") or {}
    year = incident.get("year")
    month = incident.get("month")
    when = "-".join(str(x) for x in (year, month) if x is not None)
    abstract = summary if summary else "No source summary was supplied."
    if when:
        abstract = f"Incident date recorded by VCDB: {when}. {abstract}"

    return EvidencePacket(
        case_id=case_id,
        source_dataset="VCDB",
        source_version=source_version,
        record_granularity="incident",
        source_record_id=source_record_id,
        source_reference=f"{archive_member}#{source_record_id}",
        evidence_summary=abstract[:5000],
        evidence_items=tuple(items),
        limitations=(
            "VCDB contains curated public incident records, not SOC alert telemetry.",
            "VERIS fields and the source summary are source-reported/coded evidence, not independent ground truth.",
            "This packet assigns no TriageMind severity and does not convert VERIS fields into severity labels.",
            "Reviewers should consult the cited public source if authorized and record the exact source evidence used.",
        ),
        attribution=f"VERIS Community Database (VCDB), {VCDB_LICENSE}; preserve attribution and share-alike terms.",
    )

