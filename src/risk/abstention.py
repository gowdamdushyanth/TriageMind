"""Confidence-based abstention for TriageMind."""

from dataclasses import dataclass
import math
from typing import Any


ABSTENTION_MESSAGE = "Human Analyst Review Required"


@dataclass(frozen=True)
class AbstentionResult:
    confidence: float
    threshold: float
    review_required: bool
    message: str


def highest_mapping_confidence(mappings: list[dict[str, Any]]) -> float | None:
    """Return the highest explicit mapping confidence, if one is available.

    Retrieval similarity scores are intentionally ignored: they are rankings,
    not calibrated probabilities that a technique applies to an incident.
    """

    confidences = []

    for mapping in mappings:
        if not isinstance(mapping, dict):
            continue

        confidence = mapping.get("confidence")
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0.0 <= confidence <= 1.0
        ):
            continue

        confidences.append(float(confidence))

    return max(confidences) if confidences else None


def check_abstention(confidence: float, threshold: float = 0.70) -> AbstentionResult:
    """Require human review when confidence C(x) is below threshold tau."""

    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence must be between 0 and 1.")

    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")

    review_required = confidence < threshold

    return AbstentionResult(
        confidence=confidence,
        threshold=threshold,
        review_required=review_required,
        message=ABSTENTION_MESSAGE if review_required else "Eligible to proceed",
    )
