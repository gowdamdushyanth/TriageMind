"""Typed, provenance-preserving records used in human evidence review."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


EVIDENCE_CLASSES = frozenset(
    {
        "source_reported",
        "structured_source_field",
        "sanitized_source_event",
        "analyst_interpretation",
        "model_generated",
        "unknown",
    }
)


@dataclass(frozen=True)
class EvidenceItem:
    """One source-backed item with an exact source pointer."""

    evidence_id: str
    evidence_class: str
    text: str
    source_path: str
    source_record_id: str
    source_pointer: str
    source_url: str = ""
    source_timestamp: str = ""
    limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.evidence_id.strip():
            raise ValueError("Evidence items require an ID.")
        if self.evidence_class not in EVIDENCE_CLASSES:
            raise ValueError(f"Unsupported evidence class: {self.evidence_class}")
        if not self.text.strip():
            raise ValueError("Evidence item text must not be blank.")
        if not self.source_path.strip() or not self.source_pointer.strip():
            raise ValueError("Evidence items require source path and pointer.")


@dataclass(frozen=True)
class EvidencePacket:
    """Evidence about one source record; it contains no TriageMind label."""

    case_id: str
    source_dataset: str
    source_version: str
    record_granularity: str
    source_record_id: str
    source_reference: str
    evidence_summary: str
    evidence_items: tuple[EvidenceItem, ...]
    limitations: tuple[str, ...]
    attribution: str = ""

    def __post_init__(self) -> None:
        required = (
            self.case_id,
            self.source_dataset,
            self.record_granularity,
            self.source_record_id,
            self.source_reference,
        )
        if any(not value.strip() for value in required):
            raise ValueError("Evidence packet provenance fields must be present.")
        ids = [item.evidence_id for item in self.evidence_items]
        if len(ids) != len(set(ids)):
            raise ValueError("Evidence IDs must be unique within a packet.")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["evidence_items"] = [asdict(item) for item in self.evidence_items]
        return value

