"""Stratify frozen UNSW grouped OOF predictions by exact-vector label consistency.

This analysis verifies the row-level feature fingerprints against the original
training CSV in chunks. It does not train, filter, relabel, or use the official
test CSV, and writes to a new versioned results directory only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
SUBGROUPS = (
    "singleton_vector",
    "repeated_label_consistent_vector",
    "repeated_label_conflicting_vector",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_source_against_oof(
    training_path: Path,
    oof: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    chunk_rows: int,
) -> dict:
    """Recompute exact 42-feature fingerprints and labels without a full load."""
    required = {"training_row_index", "feature_group_fingerprint_hex", "y_true"}
    if not required.issubset(oof.columns):
        raise ValueError(f"OOF file is missing columns: {sorted(required - set(oof.columns))}")
    if len(oof) == 0 or chunk_rows < 1:
        raise ValueError("OOF rows and verification chunk size must be positive")
    if not np.array_equal(
        oof["training_row_index"].to_numpy(dtype=np.int64),
        np.arange(len(oof), dtype=np.int64),
    ):
        raise ValueError("Saved OOF row order is not the original training row order")

    columns = feature_columns + [target_column]
    seen = 0
    for chunk in pd.read_csv(
        training_path,
        usecols=columns,
        chunksize=chunk_rows,
        low_memory=False,
    ):
        stop = seen + len(chunk)
        expected = oof.iloc[seen:stop]
        if len(expected) != len(chunk):
            raise ValueError("Training CSV and grouped OOF row counts differ")
        labels = chunk[target_column].astype(str).str.strip().to_numpy()
        if not np.array_equal(expected["y_true"].astype(str).to_numpy(), labels):
            raise ValueError(f"Target labels differ from grouped OOF at rows {seen}:{stop}")
        fingerprints = pd.util.hash_pandas_object(
            chunk[feature_columns], index=False
        ).to_numpy(dtype="uint64")
        saved = np.fromiter(
            (int(value, 16) for value in expected["feature_group_fingerprint_hex"]),
            dtype="uint64",
            count=len(expected),
        )
        if not np.array_equal(fingerprints, saved):
            raise ValueError(f"Feature-vector fingerprints differ at rows {seen}:{stop}")
        seen = stop
    if seen != len(oof):
        raise ValueError("Training CSV and grouped OOF row counts differ")
    return {"rows_verified": seen, "chunks": int(np.ceil(seen / chunk_rows))}


def derive_group_table(oof: pd.DataFrame, group_column: str) -> pd.DataFrame:
    """Assign each exact vector to a non-overlapping consistency subgroup."""
    grouped = oof.groupby(group_column, sort=False, dropna=False)
    table = grouped.agg(
        group_rows=("y_true", "size"),
        distinct_labels=("y_true", "nunique"),
        fold_count=("fold", "nunique"),
        majority_label_count=("y_true", lambda values: int(values.value_counts().max())),
    ).reset_index()
    if (table["fold_count"] != 1).any():
        raise ValueError("An identical feature-vector group crosses saved outer folds")
    table["subgroup"] = np.select(
        [
            table["group_rows"].eq(1),
            table["group_rows"].gt(1) & table["distinct_labels"].eq(1),
            table["group_rows"].gt(1) & table["distinct_labels"].gt(1),
        ],
        SUBGROUPS,
        default="invalid_group",
    )
    if table["subgroup"].eq("invalid_group").any():
        raise ValueError("Could not assign every exact-vector group to a subgroup")
    return table


def validate_grouped_predictions(
    oof: pd.DataFrame,
    group_column: str,
    prediction_columns: dict[str, str],
) -> None:
    """Check each frozen deterministic model predicts an exact vector consistently."""
    for model, prediction_column in prediction_columns.items():
        prediction_counts = oof.groupby(group_column)[prediction_column].nunique()
        if (prediction_counts > 1).any():
            raise ValueError(f"{model} produced different OOF predictions for identical feature vectors")


def subgroup_metrics(
    oof: pd.DataFrame,
    groups: pd.DataFrame,
    labels: list[str],
    prediction_columns: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_row = oof.merge(
        groups[["feature_group_fingerprint_hex", "group_rows", "distinct_labels", "subgroup"]],
        on="feature_group_fingerprint_hex",
        how="left",
        validate="many_to_one",
    )
    if by_row["subgroup"].isna().any():
        raise ValueError("A prediction row has no exact-vector subgroup")

    summary_rows = []
    per_class_rows = []
    for subgroup in SUBGROUPS:
        selected = by_row.loc[by_row["subgroup"] == subgroup]
        if selected.empty:
            continue
        group_rows = groups.loc[groups["subgroup"] == subgroup]
        rows = len(selected)
        group_consistency = int(group_rows["majority_label_count"].sum())
        base = {
            "subgroup": subgroup,
            "rows": rows,
            "groups": int(len(group_rows)),
            "classes_present": int(selected["y_true"].nunique()),
            "empirical_vector_majority_consistency": group_consistency / rows,
        }
        for model, prediction_column in prediction_columns.items():
            y_true = selected["y_true"].astype(str).to_numpy()
            y_pred = selected[prediction_column].astype(str).to_numpy()
            summary_rows.append(
                {
                    **base,
                    "model": model,
                    "accuracy": float(accuracy_score(y_true, y_pred)),
                    "macro_f1_fixed_global_classes": float(
                        f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
                    ),
                    "balanced_accuracy": float(
                        recall_score(
                            y_true,
                            y_pred,
                            labels=sorted(set(y_true)),
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    "weighted_f1": float(
                        f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
                    ),
                }
            )
            precision, recall, f1, support = precision_recall_fscore_support(
                y_true, y_pred, labels=labels, zero_division=0
            )
            for index, label in enumerate(labels):
                per_class_rows.append(
                    {
                        "subgroup": subgroup,
                        "model": model,
                        "class": label,
                        "precision": float(precision[index]),
                        "recall": float(recall[index]),
                        "f1": float(f1[index]),
                        "support": int(support[index]),
                    }
                )
    return pd.DataFrame(summary_rows), pd.DataFrame(per_class_rows)


def run(config_path: Path) -> dict:
    started = datetime.now(timezone.utc).isoformat()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    training_path = ROOT / config["training_csv"]
    oof_path = ROOT / config["saved_grouped_predictions"]
    feature_config_path = ROOT / config["predictor_contract_config"]
    output_dir = ROOT / config["output_directory"]
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")
    if not training_path.is_file() or not oof_path.is_file() or not feature_config_path.is_file():
        raise FileNotFoundError("A frozen UNSW source, OOF prediction file, or feature config is absent")
    source_hash = sha256_file(training_path)
    oof_hash = sha256_file(oof_path)
    if source_hash != config["expected_training_csv_sha256"]:
        raise ValueError("Training CSV checksum differs from the frozen analysis configuration")
    if oof_hash != config["expected_saved_grouped_predictions_sha256"]:
        raise ValueError("Grouped prediction checksum differs from the frozen analysis configuration")
    feature_config = json.loads(feature_config_path.read_text(encoding="utf-8"))
    features = feature_config["expected_predictor_columns"]
    if len(features) != int(config["expected_predictor_count"]):
        raise ValueError("Frozen feature configuration does not contain the expected predictor count")

    oof = pd.read_csv(
        oof_path,
        dtype={
            "feature_group_fingerprint_hex": "string",
            "y_true": "string",
            "rf_y_pred": "string",
            "dt_y_pred": "string",
        },
    )
    required = {
        "training_row_index", "fold", "feature_group_fingerprint_hex", "y_true",
        *config["prediction_columns"].values(),
    }
    if not required.issubset(oof.columns):
        raise ValueError(f"Grouped predictions are missing columns: {sorted(required - set(oof.columns))}")
    if len(oof) != int(config["expected_rows"]):
        raise ValueError("Grouped prediction row count differs from frozen configuration")
    folds = sorted(oof["fold"].astype(int).unique().tolist())
    if folds != config["folds"]:
        raise ValueError("Grouped prediction fold set differs from frozen configuration")
    labels = sorted(oof["y_true"].astype(str).unique().tolist())
    source_verification = verify_source_against_oof(
        training_path,
        oof,
        features,
        config["target_column"],
        int(config["source_verification_chunk_rows"]),
    )
    groups = derive_group_table(oof, config["group_column"])
    validate_grouped_predictions(oof, config["group_column"], config["prediction_columns"])

    groups["majority_consistency"] = groups["majority_label_count"] / groups["group_rows"]
    group_composition = groups.groupby("subgroup", sort=False).agg(
        groups=(config["group_column"], "size"),
        rows=("group_rows", "sum"),
        majority_consistent_rows=("majority_label_count", "sum"),
        min_group_rows=("group_rows", "min"),
        max_group_rows=("group_rows", "max"),
    ).reset_index()
    group_composition["empirical_vector_majority_consistency"] = (
        group_composition["majority_consistent_rows"] / group_composition["rows"]
    )
    summary, per_class = subgroup_metrics(
        oof, groups, labels, config["prediction_columns"]
    )
    result = {
        "status": "completed_descriptive_grouped_oof_subgroup_analysis",
        "started_utc": started,
        "training_csv": config["training_csv"],
        "training_csv_sha256": source_hash,
        "saved_grouped_predictions": config["saved_grouped_predictions"],
        "saved_grouped_predictions_sha256": oof_hash,
        "predictor_count": len(features),
        "target_column": config["target_column"],
        "training_rows": int(len(oof)),
        "folds": folds,
        "all_source_rows_and_labels_fingerprints_verified_in_chunks": True,
        "source_verification": source_verification,
        "exact_vector_groups": int(len(groups)),
        "groups_crossing_outer_folds": int(groups["fold_count"].gt(1).sum()),
        "labels": labels,
        "models": list(config["prediction_columns"]),
        "output_directory": config["output_directory"],
        "environment": {
            "python": __import__("sys").version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "group_composition": group_composition.to_dict(orient="records"),
        "metrics": summary.to_dict(orient="records"),
        "limitations": config["limitations"],
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config_used.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    group_composition.to_csv(output_dir / "group_composition.csv", index=False)
    summary.to_csv(output_dir / "subgroup_metrics.csv", index=False)
    per_class.to_csv(output_dir / "per_class_subgroup_metrics.csv", index=False)
    (output_dir / "analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    report_lines = [
        "# UNSW-NB15 Grouped OOF Label-Consistency Subgroups V1",
        "",
        "**Status:** descriptive analysis of frozen grouped OOF predictions; no model training, record filtering, or relabelling.",
        "",
        f"- Training input SHA-256: `{source_hash}`.",
        f"- Grouped prediction SHA-256: `{oof_hash}`.",
        f"- Source verification: {source_verification['rows_verified']:,} row labels and exact 42-feature fingerprints checked in {source_verification['chunks']} chunks.",
        f"- Exact-vector groups: {len(groups):,}; groups crossing outer folds: {result['groups_crossing_outer_folds']}.",
        "- The official test CSV was not opened. All results below use the previously saved exact-vector-grouped training OOF predictions.",
        "",
        "## Vector consistency subgroups",
        "",
        "A repeated conflicting vector has the same 42 predictors but more than one observed `attack_cat`. The empirical majority-consistency figure is the row-weighted fraction matching each group’s most frequent observed label; it is a descriptive consistency ceiling for this sample, not population Bayes accuracy.",
        "",
        "| Subgroup | Groups | Rows | Empirical majority-label consistency |",
        "|---|---:|---:|---:|",
    ]
    for row in group_composition.to_dict(orient="records"):
        report_lines.append(
            f"| {row['subgroup']} | {row['groups']:,} | {row['rows']:,} | {row['empirical_vector_majority_consistency']:.4f} |"
        )
    report_lines.extend([
        "",
        "## Frozen-model metrics by subgroup",
        "",
        "Macro-F1 uses the full global class list for every subgroup; class-level support is provided separately. The historical RF and DT configurations use different class-weight settings, so this is not a fair model winner comparison.",
        "",
        "| Subgroup | Model | Rows | Accuracy | Macro-F1 (fixed classes) | Balanced accuracy | Weighted-F1 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in summary.to_dict(orient="records"):
        report_lines.append(
            f"| {row['subgroup']} | {row['model']} | {row['rows']:,} | {row['accuracy']:.4f} | {row['macro_f1_fixed_global_classes']:.4f} | {row['balanced_accuracy']:.4f} | {row['weighted_f1']:.4f} |"
        )
    report_lines.extend([
        "",
        "## Interpretation and limitations",
        "",
        "- This analysis stratifies already generated grouped OOF predictions; it does not estimate a causal effect of conflict, compare alternative label-handling policies, or alter any historical result.",
        "- Exact-vector-grouped folds hold each identical predictor vector in one outer fold. They do not control host, session, campaign, or temporal dependence.",
        "- The OOF models use the historical RF/DT weighting settings, which differ. The new matched-weight RF/DT/HGB runs remain blocked by the 6 GiB available-RAM gate.",
        "- Subgroup composition and macro-F1 depend on the class mixture in each subgroup. No inferential significance test is claimed.",
        "- Complete per-class metrics and supports are in `per_class_subgroup_metrics.csv`; exact-group counts are in `group_composition.csv`.",
        "",
    ])
    (output_dir / "report.md").write_text("\n".join(report_lines), encoding="utf-8")
    result["completed_utc"] = datetime.now(timezone.utc).isoformat()
    (output_dir / "analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/unsw_grouped_conflict_subgroups_v1.json",
        help="Frozen subgroup analysis configuration.",
    )
    args = parser.parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    result = run(config_path)
    print(json.dumps({
        "status": result["status"],
        "rows": result["training_rows"],
        "exact_vector_groups": result["exact_vector_groups"],
        "groups_crossing_outer_folds": result["groups_crossing_outer_folds"],
        "output_directory": result["output_directory"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
