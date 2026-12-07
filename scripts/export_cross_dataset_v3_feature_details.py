"""Add the feature semantics/distribution companion table for cross-dataset v3.

Reads the frozen local v2 feature audit and v3 status matrix. It does not read
the UNSW feature dictionary again or inspect any BoT-IoT archive.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/cross_dataset_v2/feature_table.csv"
STATUS = ROOT / "results/cross_dataset_v3/feature_compatibility_matrix.csv"
OUT = ROOT / "results/cross_dataset_v3/feature_mapping_details.csv"


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {OUT}")
    source = pd.read_csv(SOURCE, keep_default_na=False)
    status = pd.read_csv(STATUS, keep_default_na=False)
    joined = source.merge(status, on="unsw_feature", how="inner", validate="one_to_one")
    if len(joined) != 42:
        raise ValueError(f"Expected 42 joined UNSW predictors; got {len(joined)}")
    keep = [
        "unsw_feature", "ton_iot_feature_candidate", "meaning", "units",
        "calculation_or_aggregation_method", "short_distribution_summary",
        "compatibility_status", "evidence_sources", "unsw_feature_status",
        "ton_iot_status", "ton_iot_justification", "bot_iot_status",
        "bot_iot_justification",
    ]
    joined[keep].rename(columns={"compatibility_status": "prior_v2_status"}).to_csv(OUT, index=False)
    print(f"rows={len(joined)} columns={len(keep)}")
    print("included=feature meanings, unit evidence, aggregation notes, distributions, source references, v3 statuses")
    print("bot_iot_archive_contents_read=false unsw_dictionary_retried=false")
    print(f"output={OUT}")


if __name__ == "__main__":
    main()
