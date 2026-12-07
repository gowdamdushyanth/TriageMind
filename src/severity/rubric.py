"""Shared labels, impact dimensions, and cautious human risk-index scoring."""

from __future__ import annotations

import math
from typing import Any


SEVERITY_LABELS = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
EVIDENCE_STATES = (
    "SUPPORTED",
    "NO_IMPACT_EVIDENCED",
    "NOT_OBSERVED",
    "UNKNOWN",
    "NOT_APPLICABLE",
    "INSUFFICIENT_EVIDENCE",
)
IMPACT_LEVELS = ("NONE", "LOW", "MODERATE", "HIGH", "CRITICAL")
CONFIDENCE_LEVELS = ("LOW", "MODERATE", "HIGH")
IMPACT_DIMENSIONS = (
    "technical_impact",
    "confidentiality_impact",
    "integrity_impact",
    "availability_impact",
    "business_operational_impact",
    "scope_affected_assets",
    "privilege_attacker_access",
    "exploitation_status",
    "persistence_lateral_movement",
    "data_exposure_exfiltration",
    "critical_asset_involvement",
    "service_disruption",
    "recovery_requirements",
    "regulatory_safety_implications",
)


def _rating(value: Any, name: str) -> int | None:
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer from 0 to 4.")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer from 0 to 4.") from exc
    if str(value).strip() not in {str(result), f"{result}.0"} or not 0 <= result <= 4:
        raise ValueError(f"{name} must be an integer from 0 to 4.")
    return result


def calculate_research_risk_index(
    likelihood_rating: Any,
    impact_rating: Any,
    *,
    evidence_sufficient: bool,
    likelihood_evidence_ids: str | list[str] | tuple[str, ...] = "",
    impact_evidence_ids: str | list[str] | tuple[str, ...] = "",
) -> float | None:
    """Return the review-only impact×likelihood index in [0,100].

    This is not a probability or a severity classifier. Missing/insufficient
    evidence produces no numeric score rather than a zero.
    """

    if not evidence_sufficient:
        return None
    likelihood = _rating(likelihood_rating, "Likelihood rating")
    impact = _rating(impact_rating, "Impact rating")
    if likelihood is None or impact is None:
        return None
    if not _has_ids(likelihood_evidence_ids) or not _has_ids(impact_evidence_ids):
        return None
    score = 100.0 * (likelihood / 4.0) * (impact / 4.0)
    if not math.isfinite(score):  # Defensive; input range already bounds it.
        raise ValueError("Risk index calculation produced a non-finite value.")
    return round(score, 1)


def _has_ids(value: str | list[str] | tuple[str, ...]) -> bool:
    if isinstance(value, str):
        return any(part.strip() for part in value.replace(";", ",").split(","))
    if isinstance(value, (list, tuple)):
        return any(str(part).strip() for part in value)
    return False


def validate_severity_label(value: str) -> str:
    normalized = value.strip().upper()
    if normalized not in SEVERITY_LABELS:
        raise ValueError(f"Severity must be one of {', '.join(SEVERITY_LABELS)}.")
    return normalized

