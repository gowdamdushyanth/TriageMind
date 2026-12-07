"""
Data models for the Triage Mind Incident Analysis Platform.

Defines standard data structures for incidents, extracted indicators,
and incident triage reports.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class ExtractedIOCs:
    """Indicators of Compromise extracted from security logs."""

    ipv4_addresses: list[str] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)
    file_hashes: list[str] = field(default_factory=list)
    commands: list[str] = field(default_factory=list)


@dataclass
class TriageReport:
    """Structured report produced by the incident triage engine."""

    incident_id: str
    title: str
    category: str
    log_source: str
    severity: str
    confidence_score: float
    summary: str
    observed_evidence: list[str]
    ai_hypotheses: list[str]
    mitre_mappings: list[dict[str, Any]]
    recommended_actions: list[str]
    limitations: list[str]
    raw_logs: str
    iocs: ExtractedIOCs = field(default_factory=ExtractedIOCs)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
    )
    is_demo_mode: bool = True

    def __post_init__(self) -> None:
        """Validate fields that should always contain sensible values."""

        allowed_severities = {
            "Critical",
            "High",
            "Medium",
            "Low",
            "Informational",
        }

        if self.severity not in allowed_severities:
            raise ValueError(
                f"Invalid severity '{self.severity}'. "
                f"Expected one of {sorted(allowed_severities)}."
            )

        if not 0.0 <= self.confidence_score <= 1.0:
            raise ValueError("confidence_score must be between 0.0 and 1.0.")
