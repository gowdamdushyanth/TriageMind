"""Are the techniques of ATT&CK 19.2, which TriageMind uses, still valid in ATT&CK 20.2? (29 Dec 2026)

All ratings by people belong to version 19.2, so the app keeps it. This script only counts what a change to 20.2 would mean: techniques that were
withdrawn, renamed or added, and whether one of them is a technique that people rated. Nothing is chosen with it.

Usage: python -I scripts/compare_attack_versions_v1.py <enterprise-attack-20.2.json>   -> results/attack_versions_v1/summary.json
The file: https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack-20.2.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/attack_versions_v1"


def techniques(path: Path) -> tuple[dict[str, dict], set[str]]:
    """The active techniques of a file by their number, and the numbers that are revoked or deprecated."""
    active, withdrawn = {}, set()
    for item in json.loads(path.read_text(encoding="utf-8"))["objects"]:
        if item["type"] != "attack-pattern":
            continue
        number = next(r["external_id"] for r in item["external_references"] if r["source_name"] == "mitre-attack")
        if item.get("revoked") or item.get("x_mitre_deprecated"):
            withdrawn.add(number)
        else:
            active[number] = {"name": item["name"], "description": item.get("description", "")}
    return active, withdrawn


def main() -> None:
    new_file = Path(sys.argv[1])
    old, _ = techniques(ROOT / "mitre/enterprise-attack.json")
    new, withdrawn = techniques(new_file)
    rated = {t for by_category in json.loads((ROOT / "configs/technique_feedback_v1.json").read_text(encoding="utf-8"))["techniques"].values() for t in by_category}
    gone = sorted(set(old) - set(new))
    both = set(old) & set(new)
    renamed = sorted(t for t in both if old[t]["name"] != new[t]["name"])
    result = {"experiment": "attack_versions_v1", "plan": __doc__, "sha256_20_2": hashlib.sha256(new_file.read_bytes()).hexdigest(),
              "active_19_2": len(old), "active_20_2": len(new), "withdrawn_since_19_2": {t: old[t]["name"] for t in gone},
              "all_gone_are_marked_withdrawn": set(gone) <= withdrawn, "renamed": {t: [old[t]["name"], new[t]["name"]] for t in renamed},
              "new": {t: new[t]["name"] for t in sorted(set(new) - set(old))},
              "description_changed": sum(old[t]["description"] != new[t]["description"] for t in both),
              "rated_techniques": len(rated), "rated_and_withdrawn": sorted(rated & set(gone)), "rated_and_renamed": sorted(rated & set(renamed))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "plan"}, indent=1))


if __name__ == "__main__":
    main()
