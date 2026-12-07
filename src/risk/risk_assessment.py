"""Evidence-aware operational risk assessment for TriageMind.

All component values are provisional heuristic indicators.
They are not calibrated probabilities or empirically validated scores.

Risk scoring is independent of the supplied analysis severity.
"""

from dataclasses import dataclass
import math
import re

from src.risk.risk_model import (
    RiskComponents,
    RiskResult,
    calculate_risk,
)


@dataclass(frozen=True)
class RiskAssessment:
    """Risk result with transparent evidence and limitations."""

    components: RiskComponents
    result: RiskResult
    evidence: dict[str, list[str]]
    limitations: list[str]
    is_provisional: bool = True


def _matches(text: str, patterns: dict[str, str]) -> list[str]:
    """Return names of distinct indicator patterns found in the logs."""
    return [
        name
        for name, pattern in patterns.items()
        if re.search(pattern, text, flags=re.IGNORECASE)
    ]


def _bounded_score(base: float, increments: list[float]) -> float:
    """Combine distinct indicator contributions into a bounded score."""
    return min(1.0, base + sum(increments))


def _event_count(text: str) -> int:
    """Count recognizable log records or repeated security events."""
    timestamp_pattern = (
        r"(?m)^\s*\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}"
    )
    timestamp_count = len(re.findall(timestamp_pattern, text))

    if timestamp_count:
        return timestamp_count

    event_id_count = len(
        re.findall(r"\bEventID\s*=\s*\d+", text, flags=re.IGNORECASE)
    )
    failed_login_count = len(
        re.findall(
            r"failed password|authentication failure|login failed",
            text,
            flags=re.IGNORECASE,
        )
    )
    connection_count = len(
        re.findall(
            r"connection attempt|blocked connection",
            text,
            flags=re.IGNORECASE,
        )
    )

    return max(event_id_count, failed_login_count, connection_count)


def assess_risk_components(
    logs: str,
    severity: str,
    confidence: float,
    category: str,
) -> RiskAssessment:
    """Calculate a provisional risk score from observed log indicators.

    The supplied severity is validated for backward compatibility but
    never used to calculate the score.

    Indicator contributions are engineering heuristics, not learned
    probabilities. They require calibration against independently
    reviewed incidents before predictive performance can be claimed.
    """

    if not isinstance(logs, str) or not logs.strip():
        raise ValueError("Security logs must not be empty.")

    allowed_severities = {
        "Informational",
        "Low",
        "Medium",
        "High",
        "Critical",
    }

    if severity not in allowed_severities:
        raise ValueError("Unsupported severity.")

    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not math.isfinite(confidence)
        or not 0.0 <= confidence <= 1.0
    ):
        raise ValueError(
            "Confidence must be a finite value between 0 and 1."
        )

    if not isinstance(category, str) or not category.strip():
        raise ValueError("Incident category must not be empty.")

    text = logs.lower()

    evidence: dict[str, list[str]] = {
        "attack_probability": [],
        "consequence": [],
        "exploitability": [],
        "impact": [],
        "threat_intensity": [],
    }

    # 1. Attack-likelihood proxy.
    # Stronger indicators receive larger contributions than generic activity.
    attack_patterns = {
        "Repeated authentication failures": (
            r"failed password.{0,120}failed password"
            r"|authentication failure.{0,120}authentication failure"
            r"|multiple failed login"
            r"|repeated failed"
            r"|brute.?force"
            r"|password spraying"
        ),
        "Successful authentication": (
            r"accepted password|successful authentication|successful login"
        ),
        "Execution-policy bypass": r"executionpolicy\s+bypass",
        "Encoded command execution": (
            r"-enc(?:odedcommand)?\b|encoded command"
        ),
        "Office-to-PowerShell process chain": (
            r"winword\.exe.{0,200}powershell"
            r"|powershell.{0,200}winword\.exe"
        ),
        "Malware or credential theft indicator": (
            r"\bmalware detected\b|\bransomware\b|\bmimikatz\b"
        ),
        "Exploit or vulnerability indicator": (
            r"\bexploit\b|\bvulnerability exploited\b"
        ),
        "Data exfiltration indicator": (
            r"\bdata exfiltration\b|\bexfiltration\b|\bdata theft\b"
        ),
        "Denial-of-service indicator": (
            r"\bdenial of service\b|\bdos attack\b"
        ),
        "Destructive file activity": (
            r"\bfiles encrypted\b|\bdeleted files\b|\bfiles destroyed\b"
        ),
        "Suspicious command execution": (
            r"\bcmd\.exe\s+/c\b|\bpowershell\.exe\b|\bmimikatz\b"
        ),
    }

    attack_matches = _matches(text, attack_patterns)

    attack_contributions = []
    for name in attack_matches:
        if name in {
            "Malware or credential theft indicator",
            "Office-to-PowerShell process chain",
            "Data exfiltration indicator",
            "Exploit or vulnerability indicator",
            "Destructive file activity",
        }:
            attack_contributions.append(0.22)
        elif name in {
            "Execution-policy bypass",
            "Encoded command execution",
            "Denial-of-service indicator",
            "Repeated authentication failures",
        }:
            attack_contributions.append(0.16)
        else:
            attack_contributions.append(0.08)

    attack_probability = _bounded_score(0.05, attack_contributions)

    evidence["attack_probability"].append(
        "Matched indicators: " + ", ".join(attack_matches) + "."
        if attack_matches
        else (
            "No configured attack indicators matched. "
            "This does not establish that activity is benign."
        )
    )

    # 2. Potential consequence proxy.
    consequence_patterns = {
        "Ransomware or encrypted files": (
            r"\bransomware\b|\bfiles encrypted\b|\bfile encryption\b"
        ),
        "Data exfiltration or theft": (
            r"\bdata exfiltration\b|\bexfiltration\b|\bdata theft\b"
        ),
        "Critical services unavailable": (
            r"\bcritical services unavailable\b"
            r"|\bservices unavailable\b"
        ),
        "Service stopped or disrupted": (
            r"\bservice stopped\b|\bservice disruption\b|\bdenial of service\b"
            r"|\bdos attack\b"
        ),
        "Privileged account context": (
            r"\broot\b|\badministrator\b|\bprivileged workstation\b"
        ),
        "Destructive file activity": (
            r"\bdeleted files\b|\bfiles destroyed\b"
        ),
        "Confirmed successful suspicious access": (
            r"\bsuccessful authentication\b|\bsuccessful login\b"
            r"|\baccepted password\b"
        ),
    }

    consequence_matches = _matches(text, consequence_patterns)

    consequence_weights = {
        "Ransomware or encrypted files": 0.35,
        "Data exfiltration or theft": 0.35,
        "Critical services unavailable": 0.35,
        "Service stopped or disrupted": 0.25,
        "Privileged account context": 0.12,
        "Destructive file activity": 0.30,
        "Confirmed successful suspicious access": 0.15,
    }

    consequence = _bounded_score(
        0.05,
        [consequence_weights[name] for name in consequence_matches],
    )

    evidence["consequence"].append(
        "Potential consequence indicators: "
        + (
            ", ".join(consequence_matches)
            if consequence_matches
            else "none detected"
        )
        + ". Verify actual consequences independently."
    )

    # 3. Exploitability proxy.
    exploit_patterns = {
        "Command interpreter activity": (
            r"powershell(?:\.exe)?|cmd\.exe|/bin/sh|/bin/bash"
        ),
        "Authentication attack": (
            r"failed password|brute.?force|password spraying"
        ),
        "Exploit or payload indicator": (
            r"\bexploit\b|\bpayload\b|\bvulnerability exploited\b"
        ),
        "Encoded command": r"-enc(?:odedcommand)?\b|encoded command",
        "Execution-policy bypass": r"executionpolicy\s+bypass",
        "Credential theft tool": r"\bmimikatz\b",
        "Suspicious parent-child process chain": (
            r"winword\.exe.{0,200}powershell"
            r"|powershell.{0,200}winword\.exe"
        ),
    }

    exploit_matches = _matches(text, exploit_patterns)

    exploit_weights = {
        "Command interpreter activity": 0.10,
        "Authentication attack": 0.15,
        "Exploit or payload indicator": 0.25,
        "Encoded command": 0.18,
        "Execution-policy bypass": 0.18,
        "Credential theft tool": 0.25,
        "Suspicious parent-child process chain": 0.25,
    }

    exploitability = _bounded_score(
        0.05,
        [exploit_weights[name] for name in exploit_matches],
    )

    evidence["exploitability"].append(
        "Matched indicators: "
        + (
            ", ".join(exploit_matches)
            if exploit_matches
            else "none detected"
        )
        + ". These are proxies, not a vulnerability measurement."
    )

    # 4. Potential impact proxy.
    impact_patterns = {
        "Data exfiltration or theft": (
            r"\bexfiltration\b|\bdata theft\b"
        ),
        "File encryption or destruction": (
            r"\bfiles encrypted\b|\bdeleted files\b"
            r"|\bfiles destroyed\b|\bransomware\b"
        ),
        "Service disruption": (
            r"\bservice stopped\b|\bdenial of service\b"
            r"|\bdos attack\b|\bservices unavailable\b"
        ),
        "Privileged system context": (
            r"\broot\b|\badministrator\b|\bprivileged workstation\b"
        ),
        "Critical services unavailable": (
            r"\bcritical services unavailable\b"
        ),
    }

    impact_matches = _matches(text, impact_patterns)

    impact_weights = {
        "Data exfiltration or theft": 0.35,
        "File encryption or destruction": 0.35,
        "Service disruption": 0.25,
        "Privileged system context": 0.10,
        "Critical services unavailable": 0.35,
    }

    impact = _bounded_score(
        0.05,
        [impact_weights[name] for name in impact_matches],
    )

    evidence["impact"].append(
        "Potential impact indicators: "
        + (
            ", ".join(impact_matches)
            if impact_matches
            else "none detected"
        )
        + ". These indicators do not independently prove actual damage."
    )

    # 5. Threat-intensity proxy.
    # The denominator is a provisional scale, not a time-normalized rate.
    event_count = _event_count(text)
    threat_intensity = min(1.0, event_count / 10.0)

    evidence["threat_intensity"].append(
        f"Recognized event records: {event_count}; "
        f"provisional intensity proxy: {threat_intensity:.2f}."
    )

    components = RiskComponents(
        attack_probability=attack_probability,
        consequence=consequence,
        exploitability=exploitability,
        impact=impact,
        threat_intensity=threat_intensity,
    )

    result = calculate_risk(components)

    limitations = [
        (
            "Component contributions and weights are provisional engineering "
            "heuristics, not calibrated probabilities."
        ),
        (
            "The supplied analysis severity is not used to calculate risk."
        ),
        (
            "Keyword matching can miss attacks and produce false positives."
        ),
        (
            "Related indicators can overlap; component contributions are "
            "not statistically independent."
        ),
        (
            "Potential consequence and impact indicators do not establish "
            "confirmed damage."
        ),
        (
            "Threat intensity is not normalized by observation duration "
            "or total event volume."
        ),
        (
            f"Category {category!r} is accepted, but category-specific "
            "calibration is not implemented."
        ),
        (
            f"Analysis confidence is {confidence:.2f}; it is not treated "
            "as attack probability."
        ),
        (
            "The component values have not been calibrated using independent "
            "expert-labelled incidents."
        ),
        (
            "Do not use this score alone to trigger blocking, isolation, "
            "or other consequential actions."
        ),
    ]

    return RiskAssessment(
        components=components,
        result=result,
        evidence=evidence,
        limitations=limitations,
        is_provisional=True,
    )