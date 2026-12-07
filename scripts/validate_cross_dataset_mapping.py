"""Audit cross-dataset feature schemas and binary label direction.

Read-only: never fits a model and writes only new audit artifacts. Numeric
alignment is a diagnostic; it cannot establish that feature definitions are
semantically equivalent across Argus/Bro-derived UNSW and Zeek-derived ToN-IoT.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "cross_dataset_mapping_v2.json"


def numeric_summary(values: pd.Series) -> dict:
    numeric = pd.to_numeric(values, errors="coerce")
    finite = numeric.replace([np.inf, -np.inf], np.nan).dropna()
    quantiles = finite.quantile([0.0, 0.5, 0.9, 0.99, 1.0]).to_dict() if len(finite) else {}
    return {
        "rows": int(len(values)),
        "raw_null_count": int(values.isna().sum()),
        "numeric_coercion_missing_count": int(numeric.isna().sum()),
        "nonfinite_count": int(np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).sum()),
        "numeric_unique_count": int(finite.nunique()),
        "zero_fraction_of_rows": float((finite == 0).sum() / len(values)) if len(values) else None,
        "quantiles_min_p50_p90_p99_max": {str(key): float(value) for key, value in quantiles.items()},
    }


def label_audit(frame: pd.DataFrame, binary_column: str, category_column: str, normal_value: str) -> dict:
    if binary_column not in frame or category_column not in frame:
        raise ValueError(f"Missing label columns {binary_column!r}/{category_column!r}.")
    labels = pd.to_numeric(frame[binary_column], errors="raise")
    categories = frame[category_column].astype(str).str.strip()
    if labels.isna().any() or set(labels.unique()) != {0, 1}:
        raise ValueError(f"{binary_column} must contain exactly binary values 0 and 1.")
    normal_mask = categories.str.casefold().eq(normal_value.casefold())
    inconsistent = (normal_mask & labels.ne(0)) | (~normal_mask & labels.ne(1))
    return {
        "rows": int(len(frame)),
        "binary_label_counts": {str(k): int(v) for k, v in labels.value_counts().sort_index().items()},
        "category_counts": {str(k): int(v) for k, v in categories.value_counts().items()},
        "normal_category": normal_value,
        "normal_rows_with_label_1": int((normal_mask & labels.eq(1)).sum()),
        "non_normal_rows_with_label_0": int((~normal_mask & labels.eq(0)).sum()),
        "inconsistent_binary_category_rows": int(inconsistent.sum()),
        "positive_label_semantics": "attack" if inconsistent.sum() == 0 else "not validated",
        "positive_fraction": float(labels.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output_dir = args.output_dir or ROOT / config["label_safety"]["output"]
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty audit directory: {output_dir}")

    unsw_path = ROOT / config["paths"]["unsw"]
    ton_path = ROOT / config["paths"]["ton_iot"]
    unsw = pd.read_csv(unsw_path, low_memory=False)
    ton = pd.read_csv(ton_path, low_memory=False)
    label_config = config["labels"]
    unsw_labels = label_audit(
        unsw, label_config["unsw_binary_column"],
        label_config["unsw_category_column"], label_config["unsw_normal_category"],
    )
    ton_labels = label_audit(
        ton, label_config["ton_binary_column"],
        label_config["ton_category_column"], label_config["ton_normal_category"],
    )

    feature_rows = []
    for mapping in config["feature_mappings"]:
        source_name, target_name = mapping["unsw"], mapping["ton_iot"]
        if source_name not in unsw or target_name not in ton:
            raise ValueError(f"Mapping references missing columns: {source_name} -> {target_name}.")
        row = {
            "unsw_feature": source_name,
            "ton_iot_feature": target_name,
            "kind": mapping["kind"],
            "role": mapping["role"],
            "semantic_status": mapping["semantic_status"],
        }
        if mapping["kind"].startswith("numeric"):
            row["unsw_stats"] = json.dumps(numeric_summary(unsw[source_name]), sort_keys=True)
            row["ton_iot_stats"] = json.dumps(numeric_summary(ton[target_name]), sort_keys=True)
        else:
            row["unsw_stats"] = json.dumps({
                "dtype": str(unsw[source_name].dtype),
                "unique_count": int(unsw[source_name].nunique(dropna=False)),
                "top_values": {str(k): int(v) for k, v in unsw[source_name].value_counts(dropna=False).head(15).items()},
            }, sort_keys=True)
            row["ton_iot_stats"] = json.dumps({
                "dtype": str(ton[target_name].dtype),
                "unique_count": int(ton[target_name].nunique(dropna=False)),
                "top_values": {str(k): int(v) for k, v in ton[target_name].value_counts(dropna=False).head(15).items()},
            }, sort_keys=True)
        feature_rows.append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(feature_rows).to_csv(output_dir / "feature_distribution_comparison.csv", index=False)
    report = {
        "experiment": config["experiment"],
        "audit_only": True,
        "model_trained": False,
        "datasets": {
            "unsw": {"path": str(unsw_path), "rows": int(len(unsw)), "columns": int(len(unsw.columns)), "labels": unsw_labels},
            "ton_iot": {"path": str(ton_path), "rows": int(len(ton)), "columns": int(len(ton.columns)), "labels": ton_labels},
        },
        "binary_label_direction_validated": (
            unsw_labels["inconsistent_binary_category_rows"] == 0
            and ton_labels["inconsistent_binary_category_rows"] == 0
        ),
        "feature_mapping_semantic_equivalence_validated": False,
        "primary_transfer_claim_ready": False,
        "historical_results_preserved": True,
        "bot_iot": config["bot_iot"],
        "conclusion": [
            "Both local datasets use label 0 for the normal category and label 1 for non-normal attack categories; no label flip is supported by the category-label cross-tabulation.",
            "Feature names and broad direction are candidates, not proof of equivalent measurement. Compare the reported distributions and verify definitions/units with source documentation before interpreting transfer metrics as generalization.",
            "The ToN-IoT HTTP transaction-depth field is stored as text locally; numeric coercion statistics expose the rows that the historical nine-feature diagnostic would impute.",
            "This script is read-only with respect to the input CSVs and does not train or score a classifier.",
        ],
    }
    (output_dir / "mapping_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "binary_label_direction_validated": report["binary_label_direction_validated"],
        "rows": {"unsw": len(unsw), "ton_iot": len(ton)},
        "unsw_label_counts": unsw_labels["binary_label_counts"],
        "ton_iot_label_counts": ton_labels["binary_label_counts"],
        "output_dir": str(output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
