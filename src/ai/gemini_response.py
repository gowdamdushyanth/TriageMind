"""Strict, dependency-light validation for Gemini-generated triage JSON."""

from __future__ import annotations

import json
import math
import re
import time
from typing import Any, Callable


ALLOWED_SEVERITIES = {"Critical", "High", "Medium", "Low", "Informational"}
REQUIRED_FIELDS = {
    "severity", "confidence_score", "summary", "observed_evidence",
    "ai_hypotheses", "mitre_mappings", "recommended_actions", "limitations",
}
REQUIRED_MAPPING_FIELDS = {"technique_id", "technique_name", "evidence", "confidence"}
TECHNIQUE_ID_RE = re.compile(r"^T\d{4}(?:\.\d{3})?$")
TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}


def _bounded_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Gemini returned an invalid {name}.")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"Gemini returned an out-of-range {name}.")
    return number


def parse_and_validate_response(
    response_text: str,
    *,
    logs: str,
    retrieved_by_id: dict[str, dict],
) -> dict:
    """Parse required fields and enforce local ID/name/log-quote gates.

    This checks structure and mechanical provenance. It does not decide whether
    a natural-language claim is entailed by its evidence; that remains a human
    annotation task.
    """
    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("Gemini returned an empty response.")
    text = response_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        result = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError("Gemini did not return valid JSON.") from error
    if not isinstance(result, dict):
        raise ValueError("Gemini returned an invalid JSON structure.")
    missing = REQUIRED_FIELDS - set(result)
    if missing:
        raise ValueError(f"Gemini response is missing required fields: {sorted(missing)}")
    unexpected = set(result) - REQUIRED_FIELDS
    if unexpected:
        raise ValueError(f"Gemini response has unexpected fields: {sorted(unexpected)}")
    if not isinstance(result["severity"], str) or result["severity"] not in ALLOWED_SEVERITIES:
        raise ValueError("Gemini returned an unsupported severity.")
    result["confidence_score"] = _bounded_number(result["confidence_score"], "confidence score")
    if not isinstance(result["summary"], str) or not result["summary"].strip():
        raise ValueError("Gemini returned an invalid summary.")
    for field in ("observed_evidence", "ai_hypotheses", "recommended_actions", "limitations"):
        value = result[field]
        if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError(f"Gemini returned an invalid {field} list.")
    mappings = result["mitre_mappings"]
    if not isinstance(mappings, list):
        raise ValueError("Gemini returned an invalid mitre_mappings list.")
    seen_ids = set()
    for mapping in mappings:
        if (
            not isinstance(mapping, dict)
            or REQUIRED_MAPPING_FIELDS - set(mapping)
            or set(mapping) - REQUIRED_MAPPING_FIELDS
        ):
            raise ValueError("Gemini returned an incomplete ATT&CK mapping.")
        technique_id = mapping["technique_id"]
        if not isinstance(technique_id, str) or not TECHNIQUE_ID_RE.fullmatch(technique_id):
            raise ValueError("Gemini returned an invalid ATT&CK technique ID.")
        if technique_id in seen_ids:
            raise ValueError("Gemini returned a duplicate ATT&CK technique ID.")
        seen_ids.add(technique_id)
        canonical = retrieved_by_id.get(technique_id)
        if canonical is None:
            raise ValueError("Gemini returned an ATT&CK ID outside the retrieved candidates.")
        if not isinstance(mapping["technique_name"], str) or mapping["technique_name"].strip() != canonical.get("name"):
            raise ValueError("Gemini returned an ATT&CK name that does not match the retrieved corpus entry.")
        quote = mapping["evidence"]
        if not isinstance(quote, str) or not quote.strip() or quote.strip() not in logs:
            raise ValueError("Gemini returned an ATT&CK mapping without an exact log quote.")
        mapping["confidence"] = _bounded_number(mapping["confidence"], "mapping confidence")
    return result


def _http_status(error: Exception) -> int | None:
    for attribute in ("status_code", "code"):
        value = getattr(error, attribute, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    response = getattr(error, "response", None)
    value = getattr(response, "status_code", None)
    return value if isinstance(value, int) else None


def generate_with_bounded_retry(
    models_api,
    *,
    model: str,
    contents: str,
    max_attempts: int = 2,
    sleep: Callable[[float], None] = time.sleep,
):
    """Retry at most once for transient HTTP API failures; never retry bad JSON."""
    if not 1 <= max_attempts <= 2:
        raise ValueError("max_attempts must be 1 or 2 to bound API spend and latency.")
    for attempt in range(max_attempts):
        try:
            return models_api.generate_content(model=model, contents=contents)
        except Exception as error:
            status = _http_status(error)
            retryable = status in TRANSIENT_HTTP_CODES
            if not retryable or attempt + 1 >= max_attempts:
                raise
            sleep(0.5)
    raise RuntimeError("Unreachable retry state")
