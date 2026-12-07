"""Run a source-IP-grouped five-fold ToN-IoT binary evaluation.

All source rows, including exact duplicates, are retained. The script fits
preprocessing and a fixed Random Forest within each fold and writes new
artifacts only to results/ton_iot_grouped/. It does not tune from held-out
fold results or overwrite models/results.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "ton_iot_grouped_cv_v1.json"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def group_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def metrics(y_true: pd.Series, y_pred: np.ndarray, classes: list[int]) -> dict:
    report = classification_report(
        y_true, y_pred, labels=classes, output_dict=True, zero_division=0
    )
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=classes, average="weighted", zero_division=0)
        ),
        "per_class": {
            str(c): {
                "precision": float(report[str(c)]["precision"]),
                "recall": float(report[str(c)]["recall"]),
                "f1": float(report[str(c)]["f1-score"]),
                "support": int(report[str(c)]["support"]),
            }
            for c in classes
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }


def build_pipeline(x_fit: pd.DataFrame, config: dict) -> tuple[Pipeline, list[str], list[str]]:
    categorical = x_fit.select_dtypes(
        include=["object", "str", "category", "bool"]
    ).columns.tolist()
    numeric = [column for column in x_fit.columns if column not in categorical]

    prep = config["preprocessing"]
    transformer = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy=prep["numeric_imputer"]), numeric),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy=prep["categorical_imputer"])),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown=prep["one_hot_encoder"]["handle_unknown"],
                                min_frequency=prep["one_hot_encoder"]["min_frequency"],
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )
    model_config = config["model"]
    estimator = RandomForestClassifier(
        n_estimators=model_config["n_estimators"],
        min_samples_leaf=model_config["min_samples_leaf"],
        class_weight=model_config["class_weight"],
        random_state=model_config["random_state"],
        n_jobs=model_config["n_jobs"],
    )
    return Pipeline([("preprocessor", transformer), ("classifier", estimator)]), categorical, numeric


def main() -> None:
    started = time.perf_counter()
    config_bytes = CONFIG_PATH.read_bytes()
    config = json.loads(config_bytes)
    data_path = ROOT / config["dataset"]["path"]
    out_dir = ROOT / config["output_directory"]
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out_dir}")
    actual_hash = file_sha256(data_path)
    if actual_hash != config["dataset"]["sha256"]:
        raise ValueError(f"Dataset SHA-256 differs from frozen config: {actual_hash}")

    df = pd.read_csv(data_path, low_memory=False)
    if len(df) != config["dataset"]["rows_expected"]:
        raise ValueError(f"Expected {config['dataset']['rows_expected']} rows; found {len(df)}")
    target = config["target"]["column"]
    group_column = config["group"]["column"]
    excluded = set(config["excluded_columns"])
    if df[target].isna().any() or df[group_column].isna().any():
        raise ValueError("Missing target or source-IP group prevents the declared evaluation.")
    y = df[target].astype(int)
    classes = config["target"]["classes"]
    if sorted(y.unique().tolist()) != classes:
        raise ValueError(f"Expected label classes {classes}; found {sorted(y.unique().tolist())}")
    groups = df[group_column].astype(str)
    x = df.drop(columns=list(excluded), errors="ignore")
    if x.empty:
        raise ValueError("No predictors remain after the frozen exclusions.")

    splitter_config = config["splitter"]
    splitter = StratifiedGroupKFold(
        n_splits=splitter_config["n_splits"],
        shuffle=splitter_config["shuffle"],
        random_state=splitter_config["random_state"],
    )
    splits = list(splitter.split(x, y, groups=groups))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_used.json").write_bytes(config_bytes)
    (out_dir / "fold_metrics.csv").write_text(
        "fold,n,accuracy,balanced_accuracy,macro_precision,macro_recall,macro_f1,weighted_f1,fit_rows,fit_groups,heldout_rows,heldout_groups,group_crossings\n",
        encoding="utf-8",
    )
    fold_rows = []
    class_rows = []
    group_count_rows = []
    oof = pd.DataFrame(
        {
            "source_row_index": np.arange(len(df), dtype=np.int64),
            "source_ip_group_sha256": groups.map(group_hash),
            "y_true": y,
            "fold": -1,
            "y_pred": -1,
            "probability_attack": np.nan,
        }
    )

    for fold_number, (fit_idx, held_idx) in enumerate(splits, start=1):
        fit_groups = set(groups.iloc[fit_idx])
        held_groups = set(groups.iloc[held_idx])
        crossing = len(fit_groups & held_groups)
        if crossing:
            raise RuntimeError(f"Fold {fold_number} has {crossing} source-IP groups crossing.")
        if y.iloc[held_idx].nunique() != 2:
            raise RuntimeError(f"Fold {fold_number} does not contain both target classes.")

        model, categorical, numeric = build_pipeline(x.iloc[fit_idx], config)
        x_fit = x.iloc[fit_idx].copy()
        x_held = x.iloc[held_idx].copy()
        for column in numeric:
            x_fit[column] = pd.to_numeric(x_fit[column], errors="coerce")
            x_held[column] = pd.to_numeric(x_held[column], errors="coerce")

        model.fit(x_fit, y.iloc[fit_idx])
        pred = model.predict(x_held).astype(int)
        class_order = [int(c) for c in model.named_steps["classifier"].classes_]
        positive_index = class_order.index(config["target"]["positive_class"])
        prob = model.predict_proba(x_held)[:, positive_index]
        fold_result = metrics(y.iloc[held_idx], pred, classes)
        fold_result.update(
            {
                "fold": fold_number,
                "fit_rows": int(len(fit_idx)),
                "fit_groups": int(len(fit_groups)),
                "heldout_rows": int(len(held_idx)),
                "heldout_groups": int(len(held_groups)),
                "group_crossings": crossing,
                "categorical_feature_count": len(categorical),
                "numeric_feature_count": len(numeric),
            }
        )
        fold_rows.append(fold_result)
        for c, values in fold_result["per_class"].items():
            class_rows.append(
                {
                    "fold": fold_number,
                    "class": c,
                    **values,
                }
            )
        for partition, idx in (("fit", fit_idx), ("heldout", held_idx)):
            counts = y.iloc[idx].value_counts().sort_index()
            group_count_rows.append(
                {
                    "fold": fold_number,
                    "partition": partition,
                    "rows": int(len(idx)),
                    "source_ip_groups": int(groups.iloc[idx].nunique()),
                    "label_0_rows": int(counts.get(0, 0)),
                    "label_1_rows": int(counts.get(1, 0)),
                }
            )
        oof.loc[held_idx, "fold"] = fold_number
        oof.loc[held_idx, "y_pred"] = pred
        oof.loc[held_idx, "probability_attack"] = prob
        pd.DataFrame(
            fold_result["confusion_matrix"],
            index=[f"actual_{c}" for c in classes],
            columns=[f"predicted_{c}" for c in classes],
        ).to_csv(out_dir / f"confusion_matrix_fold_{fold_number}.csv")

        row = {
            key: fold_result[key]
            for key in (
                "fold", "n", "accuracy", "balanced_accuracy", "macro_precision",
                "macro_recall", "macro_f1", "weighted_f1", "fit_rows",
                "fit_groups", "heldout_rows", "heldout_groups", "group_crossings",
            )
        }
        with (out_dir / "fold_metrics.csv").open("a", encoding="utf-8") as stream:
            stream.write(",".join(str(row[key]) for key in row) + "\n")
        del model

    if (oof["fold"] < 1).any() or oof["y_pred"].lt(0).any():
        raise RuntimeError("Some rows did not receive exactly one out-of-fold prediction.")
    if oof.groupby("source_ip_group_sha256")["fold"].nunique().gt(1).any():
        raise RuntimeError("A hashed source-IP group appears in multiple held-out folds.")

    pooled = metrics(oof["y_true"].astype(int), oof["y_pred"].astype(int).to_numpy(), classes)
    pd.DataFrame(class_rows).to_csv(out_dir / "per_class_metrics_by_fold.csv", index=False)
    pd.DataFrame(group_count_rows).to_csv(out_dir / "fold_class_and_group_counts.csv", index=False)
    oof.to_csv(out_dir / "oof_predictions.csv", index=False)
    pd.DataFrame(
        pooled["confusion_matrix"],
        index=[f"actual_{c}" for c in classes],
        columns=[f"predicted_{c}" for c in classes],
    ).to_csv(out_dir / "confusion_matrix_pooled_oof.csv")

    summary = {
        "experiment": config["experiment"],
        "status": "VERIFIED EXPERIMENT",
        "training_performed": True,
        "training_csv": config["dataset"]["path"],
        "training_csv_sha256": actual_hash,
        "rows": int(len(df)),
        "exact_complete_duplicate_rows_retained": int(df.duplicated().sum()),
        "source_ip_group_count": int(groups.nunique()),
        "label_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "feature_count": int(x.shape[1]),
        "official_test_used": False,
        "splitter": splitter_config,
        "model": config["model"],
        "preprocessing_fitted_inside_each_fold": True,
        "folds": fold_rows,
        "pooled_oof_metrics": pooled,
        "class_distribution_note": (
            "Source-IP group sizes are highly unequal; fold row and class distributions "
            "are reported without reassigning groups based on model results."
        ),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "logical_cpu_count": os.cpu_count(),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "script_sha256": file_sha256(Path(__file__)),
        "limitations": [
            "This is source-IP-disjoint cross-validation on the local ToN-IoT network table, not external validation.",
            "The 51 source-IP groups are highly unequal in size, so fold row counts and class proportions vary.",
            "Exact duplicate complete rows were retained; because src_ip is part of a complete row, identical complete rows remain in one source-IP fold.",
            "Other forms of dependence, such as destination host, campaign, time window, or shared underlying capture, are not blocked by source-IP grouping.",
            "The data are attack-dominated (label 1 is the majority); high accuracy alone is not evidence of strong generalization.",
            "Feature/label provenance and compatibility with UNSW remain separate limitations.",
        ],
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(
        {
            "status": summary["status"],
            "rows": summary["rows"],
            "duplicate_rows_retained": summary["exact_complete_duplicate_rows_retained"],
            "source_ip_groups": summary["source_ip_group_count"],
            "folds": [
                {
                    "fold": f["fold"],
                    "heldout_rows": f["heldout_rows"],
                    "heldout_groups": f["heldout_groups"],
                    "heldout_label_counts": {
                        k: v["support"] for k, v in f["per_class"].items()
                    },
                    "macro_f1": f["macro_f1"],
                    "balanced_accuracy": f["balanced_accuracy"],
                    "group_crossings": f["group_crossings"],
                }
                for f in fold_rows
            ],
            "pooled_oof_metrics": {
                key: pooled[key]
                for key in (
                    "accuracy", "balanced_accuracy", "macro_precision",
                    "macro_recall", "macro_f1", "weighted_f1",
                )
            },
            "elapsed_seconds": summary["elapsed_seconds"],
            "output_directory": str(out_dir.relative_to(ROOT)),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
