"""
MITRE ATT&CK candidate enrichment for Triage Mind.

Loads official technique metadata from the local MITRE ATT&CK
Enterprise STIX JSON dataset.

Keyword matches are candidate mappings and require analyst validation.
"""

import json
from pathlib import Path
from typing import Any

from src.triage.keywords import mentioned


class MitreEnrichment:
    """Suggest candidate ATT&CK techniques from incident evidence."""

    # Project root is three levels above this Python file.
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    DATASET_PATH = PROJECT_ROOT / "mitre" / "enterprise-attack.json"

    # Keep the original transparent keyword rules.
    DETECTION_RULES = {
        "T1110": (
            "failed password",
            "authentication failure",
            "failed login",
            "repeated login attempts",
            "credential guessing",
        ),
        "T1059": (
            "powershell",
            "cmd.exe",
            "/bin/sh",
            "mimikatz",
            "script execution",
        ),
        "T1071": (
            "command and control",
            "c2 beacon",
            "application layer protocol",
        ),
    }

    _techniques: dict[str, dict[str, Any]] | None = None
    _dataset_error: str | None = None

    @classmethod
    def _load_techniques(cls) -> dict[str, dict[str, Any]]:
        """Load technique IDs, names, and descriptions from the dataset."""

        if cls._techniques is not None:
            return cls._techniques

        if cls._dataset_error is not None:
            return {}

        if not cls.DATASET_PATH.is_file():
            cls._dataset_error = (
                f"MITRE dataset not found at {cls.DATASET_PATH}"
            )
            return {}

        try:
            with cls.DATASET_PATH.open("r", encoding="utf-8") as file:
                dataset = json.load(file)

            techniques: dict[str, dict[str, Any]] = {}

            for obj in dataset.get("objects", []):
                if obj.get("type") != "attack-pattern":
                    continue

                if obj.get("revoked", False):
                    continue

                if obj.get("x_mitre_deprecated", False):
                    continue

                # Keep only Enterprise ATT&CK technique references.
                external_id = None

                for reference in obj.get("external_references", []):
                    if reference.get("source_name") == "mitre-attack":
                        external_id = reference.get("external_id")
                        break

                if not external_id:
                    continue

                techniques[external_id] = {
                    "technique_id": external_id,
                    "name": obj.get("name", "Unknown technique"),
                    "description": obj.get("description", ""),
                    "url": next(
                        (
                            ref.get("url", "")
                            for ref in obj.get("external_references", [])
                            if ref.get("source_name") == "mitre-attack"
                        ),
                        "",
                    ),
                }

            cls._techniques = techniques
            return techniques

        except (OSError, json.JSONDecodeError) as error:
            cls._dataset_error = (
                f"Could not load MITRE dataset: {error}"
            )
            return {}

    @classmethod
    def dataset_status(cls) -> dict[str, Any]:
        """Return information about whether the dataset loaded successfully."""

        techniques = cls._load_techniques()

        return {
            "dataset_path": str(cls.DATASET_PATH),
            "loaded": cls._techniques is not None,
            "technique_count": len(techniques),
            "error": cls._dataset_error,
        }

    @classmethod
    def enrich(
        cls,
        logs: str,
        observed_evidence: list[str] | None = None,
        ai_hypotheses: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Return candidate mappings using existing keyword rules and
        metadata from the official local dataset.
        """

        if not logs or not logs.strip():
            return []

        # Retain these inputs for compatibility with the existing app.
        _ = ai_hypotheses

        evidence_text = " ".join(observed_evidence or [])
        searchable_text = f"{logs}\n{evidence_text}".lower()

        official_techniques = cls._load_techniques()
        mappings: list[dict[str, Any]] = []

        for technique_id, keywords in cls.DETECTION_RULES.items():
            matched_keywords = [
                keyword
                for keyword in keywords
                if mentioned(keyword, searchable_text)
            ]

            if not matched_keywords:
                continue

            # Retrieve official metadata rather than relying on the
            # manually written technique names and descriptions.
            official = official_techniques.get(technique_id)

            if official:
                name = official["name"]
                description = official["description"]
                url = official["url"]
                metadata_source = "Local MITRE ATT&CK dataset"
            else:
                # Preserve basic functionality if the dataset is missing
                # or a technique cannot be found.
                name = technique_id
                description = (
                    "Official metadata unavailable. "
                    "Validate this candidate manually."
                )
                url = ""
                metadata_source = "Fallback; official metadata unavailable"

            mappings.append(
                {
                    "technique_id": technique_id,
                    "name": name,
                    "description": description,
                    "url": url,
                    "metadata_source": metadata_source,
                    "status": (
                        "Candidate mapping; analyst validation required"
                    ),
                    "matched_keywords": matched_keywords,
                }
            )

        return mappings