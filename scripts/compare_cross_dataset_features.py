from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

UNSW_TRAIN = (
    ROOT / "data" / "datasets" / "unsw_nb15"
    / "UNSW_NB15_training-set.csv"
)

TON_DATA = (
    ROOT / "data" / "datasets" / "ton_iot"
    / "train_test_network.csv"
)

OUTPUT_DIR = ROOT / "results" / "cross_dataset"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Candidate mappings based on feature names and their apparent meanings.
# These are hypotheses to inspect, not proof of equivalence.
CANDIDATE_MAPPINGS = {
    "proto": ("proto", "Protocol"),
    "service": ("service", "Service"),
    "dur": ("duration", "Connection duration; units require verification"),
    "spkts": ("src_pkts", "Source packet count"),
    "dpkts": ("dst_pkts", "Destination packet count"),
    "sbytes": ("src_bytes", "Source bytes"),
    "dbytes": ("dst_bytes", "Destination bytes"),
    "state": ("conn_state", "Connection state; semantics require verification"),
    "trans_depth": (
        "http_trans_depth",
        "HTTP transaction depth; definitions require verification",
    ),
    "response_body_len": (
        "http_response_body_len",
        "HTTP response body length; definitions require verification",
    ),
}


def inspect_dataset(path, name):
    if not path.exists():
        raise FileNotFoundError(f"{name} dataset not found: {path}")

    # Read a small sample first to inspect the schema efficiently.
    sample = pd.read_csv(path, nrows=1000, low_memory=False)

    # Read only column names and basic metadata from the sample here.
    return {
        "dataset": name,
        "path": str(path),
        "sample_rows_read": len(sample),
        "columns": list(sample.columns),
        "dtypes": {
            col: str(dtype)
            for col, dtype in sample.dtypes.items()
        },
    }


def main():
    unsw = inspect_dataset(UNSW_TRAIN, "UNSW-NB15")
    ton = inspect_dataset(TON_DATA, "ToN-IoT")

    unsw_columns = set(unsw["columns"])
    ton_columns = set(ton["columns"])

    exact_common = sorted(unsw_columns & ton_columns)

    mappings = []

    for unsw_feature, (ton_feature, description) in CANDIDATE_MAPPINGS.items():
        mappings.append({
            "unsw_feature": unsw_feature,
            "ton_iot_feature": ton_feature,
            "description": description,
            "unsw_column_exists": unsw_feature in unsw_columns,
            "ton_iot_column_exists": ton_feature in ton_columns,
            "exact_name_match": unsw_feature == ton_feature,
            "status": (
                "candidate_requires_semantic_verification"
                if unsw_feature in unsw_columns and ton_feature in ton_columns
                else "missing_column"
            ),
        })

    result = {
        "purpose": (
            "Initial feature-schema comparison before cross-dataset "
            "training or evaluation."
        ),
        "unsw_nb15": unsw,
        "ton_iot": ton,
        "exact_common_columns": exact_common,
        "candidate_mappings": mappings,
        "important_limitations": [
            "Matching names or apparent meanings do not prove equivalent definitions.",
            "Feature units, collection methods, and preprocessing must be verified.",
            "Label definitions and class mappings must be documented separately.",
            "No model has been trained or evaluated by this script.",
        ],
    }

    output_path = OUTPUT_DIR / "feature_mapping_report.json"
    output_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    print("EXACT COMMON COLUMNS")
    print(exact_common)

    print("\nCANDIDATE FEATURE MAPPINGS")
    print(pd.DataFrame(mappings).to_string(index=False))

    print("\nSaved report:", output_path)


if __name__ == "__main__":
    main()