"""Build a new, read-only UNSW/ToN-IoT feature-compatibility audit version."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/cross_dataset_v4.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    output = ROOT / config["output_directory"]
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit output: {output}")
    old_map = ROOT / config["unsw_feature_map_source"]
    definitions = ROOT / "results/cross_dataset_v2/feature_table.csv"
    ton_path = ROOT / config["ton_iot_csv"]
    if sha256(ton_path) != config["ton_iot_expected_sha256"]:
        raise ValueError("Local ToN-IoT source checksum differs from the inspected audit")

    with old_map.open(encoding="utf-8-sig", newline="") as f:
        mapped = list(csv.DictReader(f))
    with definitions.open(encoding="utf-8-sig", newline="") as f:
        definition_rows = {r["unsw_feature"]: r for r in csv.DictReader(f)}
    with ton_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        ton_headers = list(reader.fieldnames or [])
        records = 0
        type_counts: dict[str, int] = {}
        for row in reader:
            records += 1
            label = row.get("type", "")
            type_counts[label] = type_counts.get(label, 0) + 1

    if len(mapped) != 42 or len(set(r["unsw_feature"] for r in mapped)) != 42:
        raise ValueError("Expected 42 unique UNSW predictor rows in prior frozen matrix")
    if records != 211043 or len(ton_headers) != 44:
        raise ValueError(f"Unexpected ToN-IoT local CSV shape: rows={records}, columns={len(ton_headers)}")
    if len(set(type_counts.values())) == 0:
        raise ValueError("ToN-IoT label counts were not read")

    output.mkdir(parents=True)
    result_rows = []
    for row in mapped:
        feature = row["unsw_feature"]
        definition = definition_rows.get(feature, {})
        candidate = row["ton_iot_feature_candidate"]
        present = bool(candidate and candidate in ton_headers)
        historical_status = row["ton_iot_status"]
        if historical_status == "UNVERIFIED" and not present:
            raise ValueError(f"Historical ToN-IoT candidate is not in the local header: {feature} -> {candidate}")
        if historical_status == "NOT_AVAILABLE" and candidate:
            raise ValueError(f"Unexpected candidate for NOT_AVAILABLE row: {feature}")
        result_rows.append({
            "unsw_feature": feature,
            "unsw_feature_status": row["unsw_feature_status"],
            "unsw_meaning_from_existing_local_audit": definition.get("meaning", ""),
            "unsw_units_from_existing_local_audit": definition.get("units", ""),
            "unsw_aggregation_from_existing_local_audit": definition.get("calculation_or_aggregation_method", ""),
            "ton_iot_candidate": candidate,
            "ton_iot_candidate_in_local_header": "YES" if present else "NO",
            "ton_iot_official_definition": "NOT AVAILABLE LOCALLY; provider describes definitions in Description_stats_datasets, whose SharePoint link is inaccessible in this audit",
            "ton_iot_compatibility_status": historical_status,
            "equivalence_dimensions_unverified": "meaning; units; flow direction/orientation; aggregation; collection and feature-generation method" if present else "no defensible local-header counterpart established; this does not prove upstream concept absence",
            "transfer_eligible": "NO",
            "historical_audit_evidence": row["ton_iot_justification"],
        })

    out_csv = output / "feature_compatibility_matrix.csv"
    with out_csv.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result_rows[0]))
        writer.writeheader(); writer.writerows(result_rows)
    audit = {
        "audit_id": config["audit_id"],
        "status": "BLOCKED_FOR_TRANSFER_TRAINING",
        "unsw_predictor_count": len(result_rows),
        "ton_iot_candidate_rows": sum(r["ton_iot_candidate_in_local_header"] == "YES" for r in result_rows),
        "verified_shared_predictors": sum(r["ton_iot_compatibility_status"] == "VERIFIED" for r in result_rows),
        "unverified_candidates": sum(r["ton_iot_compatibility_status"] == "UNVERIFIED" for r in result_rows),
        "no_local_counterpart_candidates": sum(r["ton_iot_compatibility_status"] == "NOT_AVAILABLE" for r in result_rows),
        "local_ton_iot_file": str(ton_path.relative_to(ROOT)),
        "local_ton_iot_bytes": ton_path.stat().st_size,
        "local_ton_iot_sha256": sha256(ton_path),
        "local_ton_iot_rows": records,
        "local_ton_iot_columns": len(ton_headers),
        "local_ton_iot_type_counts": type_counts,
        "provider_page": config["official_provider_page"],
        "official_provider_feature_folder": config["provider_feature_guide_folder_name"],
        "provider_doc_access": config["provider_feature_guide_access_status"],
        "provider_archive_files_formats_sizes": "NOT ESTABLISHED; no archive download or access granted/performed",
        "label_audit": "Existing read-only local cross-tab found zero inconsistencies for label=0 iff category is normal and label=1 otherwise; this does not establish feature equivalence or attack-taxonomy equivalence.",
        "transfer_model_trained": False,
        "dataset_downloaded": False,
        "output_matrix_sha256": sha256(out_csv),
        "limitation": "The official page establishes the source families and names the feature-description folder, but neither the linked SharePoint listing nor the described documentation files could be inspected. No feature is promoted based on name or observed distribution.",
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
