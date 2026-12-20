"""ATT&CK mitigation lookup used for evidence-supported recommendations.

Recommendations in the offline pipeline are never free text: they are MITRE
ATT&CK course-of-action objects linked to the selected technique by a
``mitigates`` relationship in the local, version-pinned STIX bundle. Each
recommendation therefore carries a resolvable corpus reference.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MITRE_FILE = PROJECT_ROOT / "mitre" / "enterprise-attack.json"


def _external_id(obj: dict[str, Any], prefix: str) -> str | None:
    return next((ref.get("external_id") for ref in obj.get("external_references", [])
                 if ref.get("source_name") == "mitre-attack"
                 and isinstance(ref.get("external_id"), str)
                 and ref["external_id"].startswith(prefix)), None)


def load_mitigation_index(path: Path = MITRE_FILE, bundle: dict | None = None) -> dict[str, list[dict[str, str]]]:
    """Map technique ID -> list of {mitigation_id, name, description} (active objects only)."""
    if bundle is None:
        with Path(path).open(encoding="utf-8") as stream:
            bundle = json.load(stream)
    objects = bundle.get("objects", [])
    active = lambda o: not o.get("revoked") and not o.get("x_mitre_deprecated")  # noqa: E731
    techniques = {o["id"]: _external_id(o, "T") for o in objects
                  if o.get("type") == "attack-pattern" and active(o) and _external_id(o, "T")}
    mitigations = {o["id"]: o for o in objects
                   if o.get("type") == "course-of-action" and active(o) and _external_id(o, "M")}
    index: dict[str, list[dict[str, str]]] = defaultdict(list)
    for rel in objects:
        if rel.get("type") != "relationship" or rel.get("relationship_type") != "mitigates" or not active(rel):
            continue
        technique_id = techniques.get(rel.get("target_ref"))
        mitigation = mitigations.get(rel.get("source_ref"))
        if technique_id and mitigation:
            index[technique_id].append({
                "mitigation_id": _external_id(mitigation, "M"),
                "name": mitigation.get("name", ""),
                "description": " ".join(str(mitigation.get("description", "")).split())[:600],
            })
    for technique_id in index:
        index[technique_id] = sorted({m["mitigation_id"]: m for m in index[technique_id]}.values(),
                                     key=lambda m: m["mitigation_id"])
    return dict(index)
