"""Build a conservative three-dataset feature/label compatibility audit.

This script does not inspect the contents of BoT-IoT ZIP archives and does not
train a cross-dataset model. It uses the previously audited UNSW feature table,
current local CSV headers, and current binary-label/category columns.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "cross_dataset_v3.json"


def header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return next(csv.reader(stream))


def binary_label_audit(path: Path, label_col: str, category_col: str, normal_name: str) -> dict:
    frame = pd.read_csv(path, usecols=[label_col, category_col], low_memory=False)
    label = pd.to_numeric(frame[label_col], errors="raise").astype(int)
    category_normal = frame[category_col].astype(str).str.casefold().eq(normal_name.casefold())
    label_normal = label.eq(0)
    mismatches = int((category_normal != label_normal).sum())
    crosstab = pd.crosstab(
        label.rename("label"),
        frame[category_col].astype(str).rename(category_col),
        dropna=False,
    )
    return {
        "rows": int(len(frame)),
        "label_counts": {str(k): int(v) for k, v in label.value_counts().sort_index().items()},
        "normal_category": normal_name,
        "normal_label_mismatches": mismatches,
        "category_counts": {str(k): int(v) for k, v in frame[category_col].value_counts().items()},
        "crosstab": {
            "index_name": crosstab.index.name,
            "columns": crosstab.columns.tolist(),
            "index": crosstab.index.tolist(),
            "values": crosstab.values.tolist(),
        },
    }


def main() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    out_dir = ROOT / config["output_directory"]
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")

    feature_table = pd.read_csv(ROOT / config["unsw_feature_table_source"], keep_default_na=False)
    if len(feature_table) != 42:
        raise ValueError(f"Expected 42 UNSW predictors in the prior audited table; found {len(feature_table)}")
    unsw_columns = set(header(ROOT / config["unsw_header_source"]))
    ton_columns = set(header(ROOT / config["ton_iot_header_source"]))
    if not set(feature_table["unsw_feature"]).issubset(unsw_columns):
        missing = sorted(set(feature_table["unsw_feature"]) - unsw_columns)
        raise ValueError(f"Previously audited UNSW predictor names absent from source header: {missing}")

    records = []
    for row in feature_table.to_dict(orient="records"):
        unsw_feature = row["unsw_feature"]
        ton_candidate = row["ton_iot_feature_candidate"].strip()
        prior_status = row["compatibility_status"].strip().casefold()
        if ton_candidate and ton_candidate in ton_columns:
            ton_status = "UNVERIFIED" if prior_status == "unverified" else "INCOMPATIBLE"
            ton_reason = (
                "The candidate field exists in the local ToN-IoT table, but authoritative units, collection rules, "
                "orientation, filtering, or aggregation equivalence have not been established."
            )
        elif ton_candidate:
            ton_status = "NOT_AVAILABLE"
            ton_reason = "The candidate named in the prior audit is absent from the current local ToN-IoT CSV header."
        else:
            ton_status = "NOT_AVAILABLE"
            ton_reason = (
                "The prior exhaustive local-header audit found no defensible ToN-IoT counterpart; this means no "
                "locally available mapping candidate, not proof that a differently derived upstream field cannot exist."
            )
        records.append(
            {
                "unsw_feature": unsw_feature,
                "unsw_feature_status": "VERIFIED",
                "unsw_evidence": "Feature is present in the local training CSV header and in the frozen 42-predictor v2 audit table; its local dictionary meanings are carried forward from that audit.",
                "ton_iot_feature_candidate": ton_candidate,
                "ton_iot_status": ton_status,
                "ton_iot_justification": ton_reason,
                "bot_iot_feature_candidate": "",
                "bot_iot_status": "NOT_AVAILABLE",
                "bot_iot_justification": "No permitted processed BoT-IoT schema is available. Protected ZIP archives were not inspected; NOT_AVAILABLE describes local evidence availability, not the upstream dataset contents.",
            }
        )

    unsw_spec = config["unsw_label_source"]
    ton_spec = config["ton_iot_label_source"]
    unsw_labels = binary_label_audit(
        ROOT / unsw_spec["path"], unsw_spec["label"], unsw_spec["category"], unsw_spec["normal_category"]
    )
    ton_labels = binary_label_audit(
        ROOT / ton_spec["path"], ton_spec["label"], ton_spec["category"], ton_spec["normal_category"]
    )
    if unsw_labels["normal_label_mismatches"] or ton_labels["normal_label_mismatches"]:
        raise ValueError("Dataset-native binary label and normal-category definitions disagree in one or more rows.")

    out_dir.mkdir(parents=True, exist_ok=False)
    matrix = pd.DataFrame(records)
    matrix.to_csv(out_dir / "feature_compatibility_matrix.csv", index=False)
    label_rows = [
        {
            "comparison": "UNSW-NB15 internal binary label vs attack_cat",
            "mapping": "0=Normal; 1=non-Normal attack_cat",
            "status": "VERIFIED",
            "evidence": f"Recomputed on {unsw_labels['rows']:,} local training rows; mismatches={unsw_labels['normal_label_mismatches']}.",
            "limitation": "Dataset-native binary target only; this does not establish severity or attack-category equivalence with another dataset.",
        },
        {
            "comparison": "ToN-IoT internal binary label vs type",
            "mapping": "0=normal; 1=non-normal type",
            "status": "VERIFIED",
            "evidence": f"Recomputed on {ton_labels['rows']:,} local rows; mismatches={ton_labels['normal_label_mismatches']}.",
            "limitation": "Dataset-native binary target only; attack categories are source-specific.",
        },
        {
            "comparison": "UNSW-NB15 binary target to ToN-IoT binary target",
            "mapping": "Normal=0 and dataset-labelled attack=1 on each side",
            "status": "VERIFIED",
            "evidence": "Both within-dataset label/category cross-tabs have zero normal-label mismatches.",
            "limitation": "This label contract alone does not authorize transfer: there are zero verified shared predictors, different collection/measurement provenance, and different attack taxonomies/prevalence.",
        },
        {
            "comparison": "UNSW-NB15 attack_cat to ToN-IoT type multiclass mapping",
            "mapping": "No one-to-one class crosswalk defined",
            "status": "INCOMPATIBLE",
            "evidence": "The locally observed category vocabularies are dataset-specific and no authoritative one-to-one semantic crosswalk is documented.",
            "limitation": "Do not treat similarly named categories as equivalent; no multiclass transfer is authorized.",
        },
        {
            "comparison": "UNSW-NB15 to BoT-IoT binary or multiclass labels",
            "mapping": "Not assessed",
            "status": "NOT_AVAILABLE",
            "evidence": "No processed schema or label file is available outside the protected archives under this task's constraints.",
            "limitation": "No archive contents were inspected; this is not a claim about BoT-IoT upstream labels.",
        },
        {
            "comparison": "ToN-IoT to BoT-IoT binary or multiclass labels",
            "mapping": "Not assessed",
            "status": "NOT_AVAILABLE",
            "evidence": "No processed schema or label file is available outside the protected archives under this task's constraints.",
            "limitation": "No archive contents were inspected; this is not a claim about BoT-IoT upstream labels.",
        },
    ]
    pd.DataFrame(label_rows).to_csv(out_dir / "label_compatibility_matrix.csv", index=False)
    status_counts = matrix["ton_iot_status"].value_counts().to_dict()
    if status_counts.get("VERIFIED", 0) != 0:
        raise ValueError("Unexpected verified ToN-IoT feature mapping; review source evidence before any transfer.")
    verified_count = int(status_counts.get("VERIFIED", 0))
    transfer_rule = f"""# Cross-Dataset Transfer Rule v3

Status before model fitting: **BLOCKED — zero verified shared predictors**.

## Frozen contract

- Candidate source and target: UNSW-NB15 and ToN-IoT in either direction; BoT-IoT is unavailable for this audit.
- Prediction scope: binary dataset-native normal versus attack only. Both local datasets have zero inconsistencies between their binary label and their explicit normal category; this does not make attack subclasses interchangeable.
- Feature eligibility: only rows marked `VERIFIED` in `feature_compatibility_matrix.csv` may enter transfer training. Current verified ToN-IoT feature count: {verified_count}.
- Preprocessing, tuning and evaluation: no model is fit unless a nonempty verified feature set and valid source-only preprocessing contract are established. The target labels must remain locked until one frozen evaluation.
- Multiclass labels: prohibited because no supported UNSW `attack_cat` ↔ ToN-IoT `type` crosswalk exists.
- BoT-IoT: excluded until an authorized, already processed schema and label documentation are available. The protected ZIPs remain unopened.
- Pass/fail: no experiment is eligible when verified shared predictors are empty. Do not fit a substitute model, infer mappings from column-name similarity, or choose features from target results.

## Decision

No transfer model was trained. The empty feature contract is a scientifically valid blocked result. Historical `results/cross_dataset/` and v2 artifacts remain unchanged.
"""
    (out_dir / "TRANSFER_EXPERIMENT_RULE.md").write_text(transfer_rule, encoding="utf-8")
    (out_dir / "label_compatibility_audit.json").write_text(
        json.dumps({"unsw": unsw_labels, "ton_iot": ton_labels}, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "FEATURE_MAPPING_METHODOLOGY.md").write_text(
        """# Feature Mapping Methodology v3

Statuses are `VERIFIED`, `UNVERIFIED`, `INCOMPATIBLE`, and `NOT_AVAILABLE`.

- `VERIFIED`: source evidence establishes the named local field and semantic contract.
- `UNVERIFIED`: a local candidate field exists, but collection, units, orientation, aggregation, or filtering equivalence is not established.
- `INCOMPATIBLE`: available authoritative evidence establishes semantic non-equivalence.
- `NOT_AVAILABLE`: the field/candidate or permitted dataset schema is absent from the local evidence; this does not assert that an upstream release cannot contain a related field.

The 42 UNSW predictors and 10 ToN-IoT candidates come from the frozen local audit `results/cross_dataset_v2/feature_table.csv`; current local CSV headers were checked. The BoT-IoT archives were not opened, listed internally, hashed, extracted, streamed, or processed. The local ToN-IoT directory contains only the combined network CSV, not UNSW's provider-described `Description_stats_datasets` feature-definition folder. The UNSW dictionary file `data/datasets/unsw_nb15/NUSW-NB15_features.csv` was attempted with the default UTF-8 CSV reader and failed with `UnicodeDecodeError: 'utf-8' codec can't decode byte 0x92 in position 1646: invalid start byte`; no encoding fallback was attempted. Existing v2 descriptions are carried forward as audit evidence, not re-decoded here.

The official UNSW source describes 49 generated features from Argus/Bro-IDS-based processing; the official ToN-IoT source describes a heterogeneous dataset and states that processed feature descriptions are in `Description_stats_datasets`. Those facts do not establish equivalence for this local combined CSV. The official BoT-IoT page documents very large flow files and academic research access, but this project task does not permit inspecting its two protected archives. See [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset), [ToN-IoT](https://research.unsw.edu.au/projects/toniot-datasets), and [BoT-IoT](https://research.unsw.edu.au/projects/bot-iot-dataset).

No candidate is promoted to `VERIFIED` based on matching names, similar distributions, or model performance. No transfer model is trained when the verified shared-feature set is empty.
""",
        encoding="utf-8",
    )
    report = (
        "# Cross-Dataset Audit v3\n\n"
        "Status: **BLOCKED for transfer training**; feature and label audits were executed.\n\n"
        f"- UNSW predictors audited: {len(matrix)}.\n"
        f"- ToN-IoT mapping statuses: {json.dumps(status_counts, sort_keys=True)}.\n"
        "- Verified shared predictors: 0.\n"
        f"- BoT-IoT: all {len(matrix)} rows are `NOT_AVAILABLE` because no permitted processed schema was inspected.\n"
        f"- UNSW training binary/normal-category mismatches: {unsw_labels['normal_label_mismatches']} / {unsw_labels['rows']}.\n"
        f"- ToN-IoT binary/normal-category mismatches: {ton_labels['normal_label_mismatches']} / {ton_labels['rows']}.\n"
        "- Binary normal/attack mapping is verified within and between UNSW and ToN-IoT, but not sufficient to authorize transfer without verified features.\n"
        "- Attack-category multiclass mapping is incompatible/unestablished; no taxonomy crosswalk is applied.\n"
        "- No models were trained and no historical results were modified.\n"
    )
    (out_dir / "cross_dataset_report.md").write_text(report, encoding="utf-8")
    (out_dir / "config_used.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"predictors={len(matrix)} ton_statuses={json.dumps(status_counts, sort_keys=True)} verified_shared=0")
    print(f"unsw_rows={unsw_labels['rows']} unsw_label_mismatches={unsw_labels['normal_label_mismatches']}")
    print(f"ton_iot_rows={ton_labels['rows']} ton_iot_label_mismatches={ton_labels['normal_label_mismatches']}")
    print("bot_iot_schema=NOT_AVAILABLE protected_archives_opened=false transfer_model=NOT_RUN")
    print(f"output={out_dir}")


if __name__ == "__main__":
    main()
