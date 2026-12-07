"""Read-only schema/provenance audit for UNSW-NB15 to ToN-IoT features.

The audit checks names, local dtypes, numeric coercion, documented definitions,
unit evidence and binary-label direction. It never fits a model and cannot
establish semantic equivalence without authoritative source documentation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/cross_dataset_feature_compatibility.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_label_direction(
    frame: pd.DataFrame,
    binary_column: str,
    category_column: str,
    normal_value: str,
) -> dict:
    if binary_column not in frame or category_column not in frame:
        raise ValueError(f"Missing label columns {binary_column!r}/{category_column!r}.")
    labels = pd.to_numeric(frame[binary_column], errors="raise")
    categories = frame[category_column].astype(str).str.strip()
    if labels.isna().any() or set(labels.unique()) != {0, 1}:
        raise ValueError(f"{binary_column} must contain exactly the values 0 and 1.")
    normal = categories.str.casefold().eq(normal_value.casefold())
    inconsistent = (normal & labels.ne(0)) | (~normal & labels.ne(1))
    return {
        "rows": int(len(frame)),
        "binary_counts": {str(k): int(v) for k, v in labels.value_counts().sort_index().items()},
        "normal_category": normal_value,
        "normal_label_1_rows": int((normal & labels.eq(1)).sum()),
        "non_normal_label_0_rows": int((~normal & labels.eq(0)).sum()),
        "inconsistent_rows": int(inconsistent.sum()),
        "direction_validated": bool(inconsistent.sum() == 0),
    }


def numeric_audit(series: pd.Series) -> dict:
    values = pd.to_numeric(series, errors="coerce")
    finite = values.replace([np.inf, -np.inf], np.nan).dropna()
    quantiles = finite.quantile([0, 0.5, 0.9, 0.99, 1]).to_dict() if len(finite) else {}
    return {
        "raw_dtype": str(series.dtype),
        "rows": int(len(series)),
        "raw_null_count": int(series.isna().sum()),
        "numeric_coercion_missing_count": int(values.isna().sum()),
        "non_numeric_non_null_count": int((series.notna() & values.isna()).sum()),
        "nonfinite_count": int(np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).sum()),
        "numeric_unique_count": int(finite.nunique()),
        "zero_fraction_of_rows": float((finite == 0).sum() / len(series)) if len(series) else None,
        "quantiles_min_p50_p90_p99_max": {
            str(key): float(value) for key, value in quantiles.items()
        },
    }


def audit_dictionary(dictionary: pd.DataFrame) -> dict[str, dict]:
    dictionary = dictionary.copy()
    dictionary.columns = dictionary.columns.astype(str).str.strip()
    if not {"No.", "Name", "Description"}.issubset(dictionary.columns):
        raise ValueError("UNSW feature dictionary lacks No., Name, or Description columns.")
    result = {}
    for record in dictionary.to_dict(orient="records"):
        result[str(record["Name"]).strip().casefold()] = {
            "row": int(record["No."]),
            "name": str(record["Name"]).strip(),
            "type": str(record.get("Type", "")).strip(),
            "description": str(record["Description"]).strip(),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_dir = args.output_dir or ROOT / config["output_directory"]
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty audit directory: {output_dir}")

    paths = {name: ROOT / relative for name, relative in config["paths"].items()}
    for name in ("unsw_csv", "unsw_dictionary", "ton_iot_csv"):
        if not paths[name].is_file():
            raise FileNotFoundError(paths[name])

    unsw = pd.read_csv(paths["unsw_csv"], low_memory=False)
    ton = pd.read_csv(paths["ton_iot_csv"], low_memory=False)
    dictionary = pd.read_csv(paths["unsw_dictionary"], encoding="cp1252", low_memory=False)
    dictionary_by_name = audit_dictionary(dictionary)

    labels = config["labels"]
    unsw_label_audit = audit_label_direction(
        unsw, labels["unsw_binary_column"], labels["unsw_category_column"],
        labels["unsw_normal_category"],
    )
    ton_label_audit = audit_label_direction(
        ton, labels["ton_binary_column"], labels["ton_category_column"],
        labels["ton_normal_category"],
    )

    rows = []
    for mapping in config["mappings"]:
        unsw_name = mapping["unsw_column"]
        ton_name = mapping["ton_iot_column"]
        dictionary_name = mapping["unsw_dictionary_name"].casefold()
        if unsw_name not in unsw.columns or ton_name not in ton.columns:
            raise ValueError(f"Missing mapped data column: {unsw_name} -> {ton_name}.")
        dictionary_entry = dictionary_by_name.get(dictionary_name)
        if dictionary_entry is None:
            raise ValueError(f"UNSW dictionary entry not found: {mapping['unsw_dictionary_name']}.")
        if dictionary_entry["row"] != mapping["unsw_dictionary_row"]:
            raise ValueError(f"UNSW dictionary row changed for {mapping['unsw_dictionary_name']}.")

        unsw_values = numeric_audit(unsw[unsw_name])
        ton_values = numeric_audit(ton[ton_name])
        rows.append({
            **mapping,
            "unsw_csv_present": True,
            "ton_iot_csv_present": True,
            "unsw_csv_dtype": unsw_values["raw_dtype"],
            "ton_iot_csv_dtype": ton_values["raw_dtype"],
            "unsw_dictionary_entry_verified": True,
            "unsw_dictionary_definition": dictionary_entry["description"],
            "unsw_numeric_coercion_missing": unsw_values["numeric_coercion_missing_count"],
            "ton_iot_numeric_coercion_missing": ton_values["numeric_coercion_missing_count"],
            "unsw_zero_fraction": unsw_values["zero_fraction_of_rows"],
            "ton_iot_zero_fraction": ton_values["zero_fraction_of_rows"],
            "unsw_quantiles": json.dumps(unsw_values["quantiles_min_p50_p90_p99_max"], sort_keys=True),
            "ton_iot_quantiles": json.dumps(ton_values["quantiles_min_p50_p90_p99_max"], sort_keys=True),
            "unit_documentation_verified": False,
            "semantic_equivalence_verified": False,
        })

    report = {
        "experiment": config["experiment"],
        "status": "executed_read_only_schema_and_provenance_audit",
        "model_trained": False,
        "semantic_equivalence_validated": False,
        "unit_evidence": "UNSW feature dictionary has definitions but no explicit measurement units for these mappings; no ToN-IoT feature dictionary is present locally.",
        "preprocessing_from_historical_script": config["preprocessing"],
        "datasets": {
            "unsw": {
                "path": str(paths["unsw_csv"]), "rows": len(unsw),
                "sha256": sha256_file(paths["unsw_csv"]), "label_audit": unsw_label_audit,
            },
            "ton_iot": {
                "path": str(paths["ton_iot_csv"]), "rows": len(ton),
                "sha256": sha256_file(paths["ton_iot_csv"]), "label_audit": ton_label_audit,
            },
            "unsw_dictionary": {
                "path": str(paths["unsw_dictionary"]),
                "sha256": sha256_file(paths["unsw_dictionary"]),
                "encoding": "cp1252",
            },
        },
        "binary_label_direction_validated": (
            unsw_label_audit["direction_validated"] and ton_label_audit["direction_validated"]
        ),
        "mappings": rows,
        "limitations": [
            "Numeric dtype and distribution similarity do not establish measurement equivalence.",
            "ToN-IoT source-level definitions, units, flow orientation, header/payload accounting, filtering, and aggregation are not documented in the local project files.",
            "The response-body feature name differs between the local UNSW CSV (`response_body_len`) and dictionary (`res_bdy_len`).",
            "The audit does not use target model performance to select mappings and does not train a model.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "feature_compatibility_audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    pd.DataFrame(rows).to_csv(output_dir / "feature_compatibility_table.csv", index=False)
    print(json.dumps({
        "binary_label_direction_validated": report["binary_label_direction_validated"],
        "semantic_equivalence_validated": False,
        "mapping_count": len(rows),
        "output_dir": str(output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
