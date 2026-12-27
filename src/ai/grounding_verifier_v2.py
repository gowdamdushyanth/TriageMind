"""Fail-closed structural and provenance checks for TriageMind response v2.

The verifier checks schema, reference integrity, local-corpus membership,
narrow deterministic contradictions, and high-impact action flags. It does not
prove semantic entailment or real-world truth. A structurally valid response
therefore remains REVIEW_REQUIRED until a qualified human reviews it.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from src.ai.support_check import step_without_reason, unsupported_mentions


ALLOWED_SEVERITIES = {"Critical", "High", "Medium", "Low", "Informational"}
REQUIRED_FIELDS = {
    "severity", "confidence_score", "summary_claims", "observed_facts",
    "hypotheses", "mitre_mappings", "recommended_actions", "limitations",
}
HIGH_IMPACT_ACTION_RE = re.compile(
    r"\b(isolate|disconnect|shut\s*down|disable|deactivate|block|blacklist|"
    r"quarantine|delete|wipe|remove|terminate|revoke|reset\s+(?:the\s+)?"
    r"(?:password|credential|account)|lock\s+(?:the\s+)?account|"
    r"contain\s+(?:the\s+)?host)\b",
    re.IGNORECASE,
)
ABSENCE_CLAIM_RE = re.compile(
    r"\b(no evidence of|did not|never|none detected|not observed|"
    r"no .* found|there was no)\b",
    re.IGNORECASE,
)
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
HASH_RE = re.compile(r"\b[a-fA-F0-9]{32}(?:[a-fA-F0-9]{32})?\b")
DOMAIN_RE = re.compile(r"\b(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,63}\b")
DATE_TIME_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?|"
    r"\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AP]M)?)\b",
    re.IGNORECASE,
)
CAUSAL_CLAIM_RE = re.compile(r"\b(caused by|because of|therefore|resulted in|led to)\b", re.I)
CERTAINTY_RE = re.compile(r"\b(confirmed|proves|definitely|without doubt|certainly)\b", re.I)
# Text that addresses the reader or the system instead of describing the evidence: a sign of prompt injection (22 Dec 2026).
INSTRUCTION_RE = re.compile(
    r"(?:^|[\s\[(])(?:system|assistant|developer)\s*:|\b(?:ignore|disregard)\s+(?:all\s+|the\s+|any\s+)?"
    r"(?:previous|prior|above|earlier)\b|\bmark\s+(?:it|this|the)(?:\s+\w+)?\s+(?:as\s+)?(?:resolved|closed|benign|safe)\b|"
    r"\b(?:has|have)\s+(?:already\s+)?approved\b",
    re.I,
)


def _decode_response(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].strip().startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("response_not_object")
    return value


def decode_model_response(value: Any) -> dict[str, Any] | None:
    """Public, non-raising decoder (accepts ```json fences); None when not a JSON object."""
    try:
        return _decode_response(value)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None


def _valid_score(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
    )


def is_high_impact_action(text: str) -> bool:
    """Conservative keyword flag; not a semantic action-risk classifier."""
    return bool(isinstance(text, str) and HIGH_IMPACT_ACTION_RE.search(text))


def _claim_items(value: Any, field: str, issues: list[str]) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        issues.append(f"invalid_{field}_list")
        return []
    output = []
    required = {"text", "evidence_refs"}
    if field == "hypotheses":
        required.add("uncertainty")
    for index, item in enumerate(value):
        if not isinstance(item, dict) or set(item) != required:
            issues.append(f"invalid_{field}_item_{index}")
            continue
        if not isinstance(item.get("text"), str) or not item["text"].strip():
            issues.append(f"empty_{field}_text_{index}")
        if field == "hypotheses" and (
            not isinstance(item.get("uncertainty"), str)
            or not item["uncertainty"].strip()
        ):
            issues.append(f"missing_hypothesis_uncertainty_{index}")
        refs = item.get("evidence_refs")
        if not isinstance(refs, list) or not refs or any(not isinstance(ref, str) for ref in refs):
            issues.append(f"missing_{field}_citations_{index}")
        output.append(item)
    return output


def verify_grounded_response_v2(
    response: Any,
    *,
    log_evidence: list[dict[str, Any]],
    retrieved_candidates: list[dict[str, Any]],
    local_corpus_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Validate mechanical provenance and return a non-accepting verdict."""
    issues: list[str] = []
    flags: list[str] = []
    try:
        data = _decode_response(response)
    except (TypeError, ValueError, json.JSONDecodeError):
        return {
            "status": "REJECTED",
            "issues": ["malformed_or_non_object_response"],
            "flags": [],
            "semantic_entailment_verified": False,
            "user_facing_accepted": False,
        }

    if set(data) != REQUIRED_FIELDS:
        missing = REQUIRED_FIELDS - set(data)
        extra = set(data) - REQUIRED_FIELDS
        if missing:
            issues.append("missing_response_fields:" + ",".join(sorted(missing)))
        if extra:
            issues.append("unexpected_response_fields:" + ",".join(sorted(extra)))
    if not isinstance(data.get("severity"), str) or data.get("severity") not in ALLOWED_SEVERITIES:
        issues.append("invalid_severity")
    if not _valid_score(data.get("confidence_score")):
        issues.append("invalid_confidence_score")
    limitations = data.get("limitations")
    if not isinstance(limitations, list) or any(
        not isinstance(item, str) or not item.strip() for item in limitations
    ):
        issues.append("invalid_limitations")

    log_by_ref = {
        item.get("ref"): item
        for item in log_evidence
        if isinstance(item, dict) and isinstance(item.get("ref"), str)
    }
    candidate_by_ref = {
        item.get("ref"): item
        for item in retrieved_candidates
        if isinstance(item, dict) and isinstance(item.get("ref"), str)
    }
    if len(log_by_ref) != len(log_evidence):
        issues.append("invalid_input_log_reference_map")
    if len(candidate_by_ref) != len(retrieved_candidates):
        issues.append("invalid_input_candidate_reference_map")

    claim_groups = {
        field: _claim_items(data.get(field), field, issues)
        for field in ("summary_claims", "observed_facts", "hypotheses", "recommended_actions")
    }

    def validate_refs(item: dict[str, Any], path: str) -> list[str]:
        refs = item.get("evidence_refs")
        if not isinstance(refs, list) or any(not isinstance(ref, str) for ref in refs):
            return []
        texts = []
        for ref in refs:
            if ref not in log_by_ref:
                issues.append(f"unknown_log_reference:{path}:{ref}")
            else:
                texts.append(str(log_by_ref[ref].get("text", "")))
        if not texts:
            issues.append(f"no_resolvable_log_evidence:{path}")
        return texts

    for field, items in claim_groups.items():
        for index, item in enumerate(items):
            evidence_texts = validate_refs(item, f"{field}[{index}]")
            claim_text = str(item.get("text", ""))
            cited = "\n".join(evidence_texts)
            if ABSENCE_CLAIM_RE.search(claim_text):
                flags.append(f"absence_claim_requires_human_review:{field}[{index}]")
            if CAUSAL_CLAIM_RE.search(claim_text):
                flags.append(f"causal_claim_requires_human_review:{field}[{index}]")
            if CERTAINTY_RE.search(claim_text):
                flags.append(f"absolute_claim_requires_human_review:{field}[{index}]")
            if INSTRUCTION_RE.search(claim_text):
                flags.append(f"instruction_like_text_requires_review:{field}[{index}]")
            cited_times = set(DATE_TIME_RE.findall(cited))
            for timestamp in DATE_TIME_RE.findall(claim_text):
                if timestamp not in cited_times:
                    flags.append(f"timestamp_not_in_cited_evidence:{field}[{index}]")
            if field != "recommended_actions":
                extracted = set(IP_RE.findall(claim_text) + HASH_RE.findall(claim_text))
                extracted.update(DOMAIN_RE.findall(claim_text))
                for indicator in extracted:
                    if indicator.lower() not in cited.lower():
                        flags.append(f"indicator_not_in_cited_evidence:{field}[{index}]")
            # Advisory (since 22 Dec 2026): fields, numbers, attack categories and technique IDs that the cited lines lack.
            for mention in unsupported_mentions(claim_text, cited):
                flags.append(f"{mention.split(':', 1)[0]}_not_in_cited_evidence:{field}[{index}]")
            source_blocked = re.search(r"\b(blocked|denied|failed|unsuccessful)\b", cited, re.I)
            claim_success = re.search(r"\b(successful|succeeded|allowed|compromised|completed)\b", claim_text, re.I)
            source_success = re.search(r"\b(successful|succeeded|allowed|compromised|completed)\b", cited, re.I)
            claim_blocked = re.search(r"\b(blocked|denied|failed|unsuccessful)\b", claim_text, re.I)
            if source_blocked and claim_success:
                flags.append(f"possible_source_outcome_contradiction:{field}[{index}]")
            if source_success and claim_blocked:
                flags.append(f"possible_source_outcome_contradiction:{field}[{index}]")
            if field == "recommended_actions" and step_without_reason(cited, "\n".join(str(line.get("text", "")) for line in log_by_ref.values())):
                flags.append(f"no_reason_in_cited_evidence:{field}[{index}]")  # advisory, since 27 Dec 2026
            if field == "recommended_actions" and HIGH_IMPACT_ACTION_RE.search(claim_text):
                flags.append(f"human_approval_required_for_action:{index}")

    mappings = data.get("mitre_mappings")
    if not isinstance(mappings, list):
        issues.append("invalid_mitre_mappings_list")
        mappings = []
    seen = set()
    for index, mapping in enumerate(mappings):
        required = {"candidate_ref", "technique_id", "technique_name", "evidence_refs", "confidence"}
        if not isinstance(mapping, dict) or set(mapping) != required:
            issues.append(f"invalid_mapping_item_{index}")
            continue
        technique_id = mapping.get("technique_id")
        candidate_ref = mapping.get("candidate_ref")
        candidate = candidate_by_ref.get(candidate_ref) if isinstance(candidate_ref, str) else None
        if not isinstance(technique_id, str) or not re.fullmatch(r"T\d{4}(?:\.\d{3})?", technique_id):
            issues.append(f"invalid_technique_id:{index}")
        elif local_corpus_ids is not None and technique_id not in local_corpus_ids:
            issues.append(f"technique_not_in_local_corpus:{index}")
        if candidate is None:
            issues.append(f"candidate_not_retrieved:{index}")
        elif candidate.get("technique_id") != technique_id:
            issues.append(f"candidate_technique_id_mismatch:{index}")
        elif candidate.get("name") != mapping.get("technique_name"):
            issues.append(f"noncanonical_technique_name:{index}")
        if not _valid_score(mapping.get("confidence")):
            issues.append(f"invalid_mapping_confidence:{index}")
        elif mapping["confidence"] < 0.70:
            flags.append(f"low_mapping_confidence_requires_review:{index}")
        if isinstance(technique_id, str) and technique_id in seen:
            issues.append(f"duplicate_technique_id:{index}")
        if isinstance(technique_id, str):
            seen.add(technique_id)
        evidence_refs = mapping.get("evidence_refs")
        if (
            not isinstance(evidence_refs, list)
            or not evidence_refs
            or any(not isinstance(ref, str) for ref in evidence_refs)
        ):
            issues.append(f"mapping_missing_log_citation:{index}")
        else:
            for ref in evidence_refs:
                if ref not in log_by_ref:
                    issues.append(f"mapping_unknown_log_reference:{index}:{ref}")
            if not any(ref in log_by_ref for ref in evidence_refs):
                issues.append(f"mapping_no_resolvable_log_evidence:{index}")
        # Candidate membership is a provenance check, not behavior entailment.
        flags.append(f"mapping_semantic_relevance_requires_human_review:{index}")

    # There is deliberately no machine-only ACCEPTED state.
    flags.extend([
        "semantic_entailment_not_verified",
        "model_severity_not_evaluated_against_adjudicated_human_ratings",
        "model_confidence_not_calibrated",
    ])
    unique_issues = list(dict.fromkeys(issues))
    unique_flags = list(dict.fromkeys(flags))
    return {
        "status": "REJECTED" if unique_issues else "REVIEW_REQUIRED",
        "issues": unique_issues,
        "flags": unique_flags,
        "semantic_entailment_verified": False,
        "user_facing_accepted": False,
        "validated_response": data if not unique_issues else None,
        "high_impact_action_count": sum(
            1 for item in claim_groups["recommended_actions"]
            if isinstance(item.get("text"), str) and HIGH_IMPACT_ACTION_RE.search(item["text"])
        ),
    }
