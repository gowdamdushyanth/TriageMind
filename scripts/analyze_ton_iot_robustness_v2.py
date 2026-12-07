"""Verify ToN-IoT grouped-CV artifacts and run a fixed allocation sensitivity.

All source rows and duplicate rows are retained. Group identifiers are hashed.
The sensitivity model is the same fixed Random Forest/preprocessing as v1; no
hyperparameter or split changes are selected from model results.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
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
CONFIG_PATH = ROOT / "configs" / "ton_iot_analysis_v2.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def group_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray, classes: list[int]) -> dict:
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


def make_pipeline(x_fit: pd.DataFrame, config: dict) -> Pipeline:
    categorical = x_fit.select_dtypes(include=["object", "str", "category", "bool"]).columns.tolist()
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
                                handle_unknown=prep["one_hot_handle_unknown"],
                                min_frequency=prep["one_hot_min_frequency"],
                            ),
                        ),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )
    model = config["model"]
    estimator = RandomForestClassifier(
        n_estimators=model["n_estimators"],
        min_samples_leaf=model["min_samples_leaf"],
        class_weight=model["class_weight"],
        random_state=model["random_state"],
        n_jobs=model["n_jobs"],
    )
    return Pipeline([("preprocessor", transformer), ("classifier", estimator)])


def main() -> None:
    started = time.perf_counter()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    dataset = config["dataset"]
    data_path = ROOT / dataset["path"]
    existing_dir = ROOT / config["existing_run"]["results_directory"]
    out_dir = ROOT / config["output_directory"]
    if out_dir.exists():
        raise FileExistsError(f"Refusing to use existing output directory: {out_dir}")
    if not existing_dir.is_dir():
        raise FileNotFoundError(f"Existing verified result directory is missing: {existing_dir}")
    actual_hash = sha256_file(data_path)
    if actual_hash != dataset["sha256"]:
        raise ValueError(f"Dataset SHA-256 differs from frozen configuration: {actual_hash}")

    df = pd.read_csv(data_path, low_memory=False)
    if len(df) != dataset["expected_rows"]:
        raise ValueError(f"Expected {dataset['expected_rows']} rows, found {len(df)}")
    label_col, group_col = dataset["label_column"], dataset["group_column"]
    y = df[label_col].astype(int)
    raw_groups = df[group_col].astype(str)
    classes = dataset["classes"]
    if sorted(y.unique().tolist()) != classes:
        raise ValueError(f"Unexpected label values: {sorted(y.unique().tolist())}")

    old = pd.read_csv(existing_dir / "oof_predictions.csv")
    if len(old) != len(df) or not np.array_equal(old["source_row_index"].to_numpy(), np.arange(len(df))):
        raise ValueError("Existing OOF rows do not align one-to-one with the source data row order.")
    if not np.array_equal(old["y_true"].astype(int).to_numpy(), y.to_numpy()):
        raise ValueError("Existing OOF labels differ from source dataset labels.")
    expected_hashes = raw_groups.map(group_hash).to_numpy()
    if not np.array_equal(old["source_ip_group_sha256"].to_numpy(), expected_hashes):
        raise ValueError("Existing hashed group IDs do not match source-IP values.")
    if (old["fold"].lt(1)).any() or old["y_pred"].lt(0).any():
        raise ValueError("Existing OOF predictions contain unassigned rows.")
    old_group_folds = old.groupby("source_ip_group_sha256")["fold"].nunique()
    if old_group_folds.gt(1).any():
        raise ValueError("Existing source-IP groups cross held-out folds.")
    if old["source_row_index"].duplicated().any():
        raise ValueError("Existing OOF prediction row IDs are duplicated.")

    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "config_used.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    # Recalculate and compare the previously saved pooled metrics.
    old_metrics = metric_dict(y.to_numpy(), old["y_pred"].astype(int).to_numpy(), classes)
    saved_metrics = json.loads((existing_dir / "metrics.json").read_text(encoding="utf-8"))["pooled_oof_metrics"]
    metric_keys = ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")
    comparisons = {
        key: {
            "recalculated": old_metrics[key],
            "saved": float(saved_metrics[key]),
            "absolute_difference": abs(old_metrics[key] - float(saved_metrics[key])),
        }
        for key in metric_keys
    }
    if any(item["absolute_difference"] > 1e-12 for item in comparisons.values()):
        raise ValueError("Recalculated existing pooled metrics do not match saved metrics.")
    if old_metrics["confusion_matrix"] != saved_metrics["confusion_matrix"]:
        raise ValueError("Recalculated existing confusion matrix differs from saved metrics.")
    existing_verification = {
        "status": "VERIFIED EXISTING ARTIFACTS; NO RETRAINING",
        "dataset_sha256": actual_hash,
        "rows": int(len(df)),
        "duplicate_rows_retained": int(df.duplicated(keep="first").sum()),
        "source_ip_groups": int(raw_groups.nunique()),
        "source_ip_group_crossings": int(old_group_folds.gt(1).sum()),
        "source_row_label_order_alignment": True,
        "metrics": comparisons,
        "confusion_matrix_recalculated": old_metrics["confusion_matrix"],
        "class_support": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
    }
    (out_dir / "existing_result_verification.json").write_text(
        json.dumps(existing_verification, indent=2) + "\n", encoding="utf-8"
    )

    duplicate_row = df.duplicated(keep="first")
    group_keys = pd.DataFrame(
        {
            "source_ip_group_sha256": expected_hashes,
            "y_true": y.to_numpy(),
            "y_pred": old["y_pred"].astype(int).to_numpy(),
            "fold": old["fold"].astype(int).to_numpy(),
            "duplicate_row": duplicate_row.to_numpy(),
        }
    )
    group_records = []
    for group_id, subset in group_keys.groupby("source_ip_group_sha256", sort=True):
        yt = subset["y_true"].to_numpy()
        yp = subset["y_pred"].to_numpy()
        counts = pd.Series(yt).value_counts().to_dict()
        group_metric = metric_dict(yt, yp, classes)
        supports_present = [int(counts[c]) for c in counts]
        per = group_metric["per_class"]
        group_records.append(
            {
                "source_ip_group_sha256": group_id,
                "fold": int(subset["fold"].iloc[0]),
                "rows": int(len(subset)),
                "normal_rows": int(counts.get(0, 0)),
                "attack_rows": int(counts.get(1, 0)),
                "duplicate_rows_beyond_first": int(subset["duplicate_row"].sum()),
                "accuracy": group_metric["accuracy"],
                "macro_precision": group_metric["macro_precision"],
                "macro_f1": group_metric["macro_f1"],
                "normal_precision": per["0"]["precision"],
                "normal_recall": per["0"]["recall"] if counts.get(0, 0) else np.nan,
                "normal_f1": per["0"]["f1"],
                "attack_precision": per["1"]["precision"],
                "attack_recall": per["1"]["recall"] if counts.get(1, 0) else np.nan,
                "attack_f1": per["1"]["f1"],
                "true_negative": group_metric["confusion_matrix"][0][0],
                "false_positive": group_metric["confusion_matrix"][0][1],
                "false_negative": group_metric["confusion_matrix"][1][0],
                "true_positive": group_metric["confusion_matrix"][1][1],
                "present_class_minimum_support": min(supports_present),
                "minimum_support_20_stability_flag": bool(min(supports_present) >= config["per_group_stability_flag"]["minimum_support_per_present_class"]),
            }
        )
    group_metrics = pd.DataFrame(group_records)
    group_metrics.to_csv(out_dir / "source_group_metrics.csv", index=False)
    group_metrics.sort_values("rows", ascending=False).to_csv(
        out_dir / "source_group_distribution.csv", index=False
    )

    fold_rows = []
    for fold, subset in old.groupby("fold", sort=True):
        actual = subset["y_true"].astype(int)
        predicted = subset["y_pred"].astype(int)
        group_mask = group_keys["fold"].eq(fold)
        hold_groups = group_keys.loc[group_mask, "source_ip_group_sha256"].nunique()
        conf = confusion_matrix(actual, predicted, labels=classes)
        fold_rows.append(
            {
                "fold": int(fold), "rows": int(len(subset)), "source_ip_groups": int(hold_groups),
                "normal_rows": int((actual == 0).sum()), "attack_rows": int((actual == 1).sum()),
                "normal_share": float((actual == 0).mean()), "attack_share": float((actual == 1).mean()),
                "duplicate_rows": int(group_keys.loc[group_mask, "duplicate_row"].sum()),
                "accuracy": float(accuracy_score(actual, predicted)),
                "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
                "macro_f1": float(f1_score(actual, predicted, labels=classes, average="macro", zero_division=0)),
                "normal_recall": float(recall_score(actual, predicted, labels=classes, average=None, zero_division=0)[0]),
                "attack_recall": float(recall_score(actual, predicted, labels=classes, average=None, zero_division=0)[1]),
                "true_negative": int(conf[0, 0]), "false_positive": int(conf[0, 1]),
                "false_negative": int(conf[1, 0]), "true_positive": int(conf[1, 1]),
            }
        )
    pd.DataFrame(fold_rows).to_csv(out_dir / "fold_diagnostics.csv", index=False)
    group_metrics[["source_ip_group_sha256", "fold", "rows", "false_positive", "false_negative", "duplicate_rows_beyond_first"]].assign(
        errors=lambda t: t["false_positive"] + t["false_negative"]
    ).sort_values(["errors", "rows"], ascending=False).to_csv(out_dir / "error_analysis.csv", index=False)

    # Freeze and check the alternate assignment before fitting any model.
    split_cfg = config["sensitivity_run"]
    splitter = StratifiedGroupKFold(
        n_splits=split_cfg["folds"], shuffle=split_cfg["shuffle"], random_state=split_cfg["seed"]
    )
    excluded = set(config["excluded_columns"])
    x = df.drop(columns=list(excluded), errors="ignore")
    if x.empty:
        raise ValueError("No predictors remain after the frozen exclusions.")
    splits = list(splitter.split(x, y, groups=raw_groups))
    alt_group_fold: dict[str, int] = {}
    split_preflight = []
    for fold, (fit_idx, held_idx) in enumerate(splits, 1):
        fit_labels = sorted(y.iloc[fit_idx].unique().tolist())
        held_labels = sorted(y.iloc[held_idx].unique().tolist())
        if fit_labels != classes or held_labels != classes:
            raise ValueError(f"Sensitivity fold {fold} lacks a required class; fit={fit_labels}, held={held_labels}")
        fit_groups = set(raw_groups.iloc[fit_idx])
        held_groups = set(raw_groups.iloc[held_idx])
        crossings = len(fit_groups & held_groups)
        if crossings:
            raise ValueError(f"Sensitivity fold {fold} has {crossings} source-IP crossings.")
        for value in held_groups:
            alt_group_fold[value] = fold
        split_preflight.append(
            {
                "fold": fold,
                "heldout_rows": int(len(held_idx)),
                "heldout_groups": int(len(held_groups)),
                "normal_rows": int((y.iloc[held_idx] == 0).sum()),
                "attack_rows": int((y.iloc[held_idx] == 1).sum()),
                "crossings": crossings,
            }
        )
    old_assignment = dict(zip(raw_groups, old["fold"].astype(int), strict=True))
    changed_groups = sorted(
        value for value, fold in alt_group_fold.items() if old_assignment[value] != fold
    )
    (out_dir / "split_preflight.json").write_text(
        json.dumps(
            {
                "sensitivity_seed": split_cfg["seed"],
                "group_count": int(raw_groups.nunique()),
                "groups_with_changed_fold_vs_primary": len(changed_groups),
                "changed_group_sha256": [group_hash(g) for g in changed_groups],
                "folds": split_preflight,
                "preflight_passed": True,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # One sensitivity training run with fixed model/preprocessing, no tuning.
    sens_oof = pd.DataFrame(
        {
            "source_row_index": np.arange(len(df), dtype=np.int64),
            "source_ip_group_sha256": expected_hashes,
            "y_true": y.to_numpy(),
            "fold": -1,
            "y_pred": -1,
            "probability_attack": np.nan,
        }
    )
    sens_fold_rows = []
    for fold, (fit_idx, held_idx) in enumerate(splits, 1):
        model = make_pipeline(x.iloc[fit_idx], config)
        x_fit, x_held = x.iloc[fit_idx].copy(), x.iloc[held_idx].copy()
        for column in x_fit.select_dtypes(include=["number"]).columns:
            x_fit[column] = pd.to_numeric(x_fit[column], errors="coerce")
            x_held[column] = pd.to_numeric(x_held[column], errors="coerce")
        fit_started = time.perf_counter()
        model.fit(x_fit, y.iloc[fit_idx])
        fit_seconds = time.perf_counter() - fit_started
        pred = model.predict(x_held).astype(int)
        class_order = [int(c) for c in model.named_steps["classifier"].classes_]
        attack_index = class_order.index(1)
        probability = model.predict_proba(x_held)[:, attack_index]
        score = metric_dict(y.iloc[held_idx].to_numpy(), pred, classes)
        score.update(
            {
                "fold": fold,
                "fit_rows": int(len(fit_idx)),
                "fit_groups": int(raw_groups.iloc[fit_idx].nunique()),
                "heldout_rows": int(len(held_idx)),
                "heldout_groups": int(raw_groups.iloc[held_idx].nunique()),
                "group_crossings": 0,
                "fit_seconds": fit_seconds,
            }
        )
        sens_fold_rows.append(score)
        sens_oof.loc[held_idx, "fold"] = fold
        sens_oof.loc[held_idx, "y_pred"] = pred
        sens_oof.loc[held_idx, "probability_attack"] = probability

    if (sens_oof["fold"] < 1).any() or sens_oof["y_pred"].lt(0).any():
        raise ValueError("Sensitivity run did not assign one prediction to every source row.")
    if sens_oof.groupby("source_ip_group_sha256")["fold"].nunique().gt(1).any():
        raise ValueError("Sensitivity source-IP group crossed held-out folds.")
    pooled = metric_dict(sens_oof["y_true"].to_numpy(), sens_oof["y_pred"].to_numpy(), classes)
    sens_oof.to_csv(out_dir / "sensitivity_oof_predictions.csv", index=False)
    pd.DataFrame(
        [
            {key: row[key] for key in ("fold", "n", "accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "fit_rows", "fit_groups", "heldout_rows", "heldout_groups", "group_crossings", "fit_seconds")}
            for row in sens_fold_rows
        ]
    ).to_csv(out_dir / "sensitivity_metrics.csv", index=False)
    pd.DataFrame(
        pooled["confusion_matrix"], index=["actual_0", "actual_1"], columns=["predicted_0", "predicted_1"]
    ).to_csv(out_dir / "sensitivity_confusion_matrix_pooled.csv")
    sensitivity_summary = {
        "status": "EXPLORATORY SENSITIVITY EXPERIMENT",
        "dataset_sha256": actual_hash,
        "splitter": split_cfg,
        "groups_changed_from_primary": len(changed_groups),
        "total_groups": int(raw_groups.nunique()),
        "pooled_oof": pooled,
        "folds": sens_fold_rows,
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": [
            "Only a small subset of source-IP groups changed fold assignment relative to seed 42; this is a narrow allocation sensitivity, not an independent replication.",
            "The same dataset, labels, predictor definition, estimator, and group key are used.",
            "Group-level metrics with low within-group class support are descriptive and unstable.",
            "Source-IP grouping does not control destination, session, campaign, or time dependence.",
        ],
    }
    (out_dir / "sensitivity_summary.json").write_text(
        json.dumps(sensitivity_summary, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "ton_iot_robustness_report.md").write_text(
        "# ToN-IoT Group Robustness Analysis v2\n\n"
        "Status: existing artifact verification completed; one fixed alternative seed was evaluated as an exploratory allocation sensitivity.\n\n"
        f"- Source data SHA-256: `{actual_hash}`\n"
        f"- Rows retained: {len(df):,}; exact complete duplicate rows retained: {int(duplicate_row.sum()):,}.\n"
        f"- Source-IP groups: {raw_groups.nunique()}; seed 0 changes {len(changed_groups)} group assignments from the primary seed-42 folds.\n"
        f"- Primary pooled OOF macro-F1: {old_metrics['macro_f1']:.6f}; balanced accuracy: {old_metrics['balanced_accuracy']:.6f}.\n"
        f"- Sensitivity pooled OOF macro-F1: {pooled['macro_f1']:.6f}; balanced accuracy: {pooled['balanced_accuracy']:.6f}; accuracy: {pooled['accuracy']:.6f}.\n"
        "- Interpretation: results remain sensitive to source-IP composition; this small allocation perturbation is not an independent external validation.\n"
        "- Group identifiers in outputs are SHA-256 hashes; no raw source IPs are emitted.\n"
        "- A per-group support flag marks groups whose least-supported present class has fewer than 20 rows. This is descriptive, not an inferential guarantee.\n",
        encoding="utf-8",
    )
    print(f"existing_artifact_verification=PASS rows={len(df)} groups={raw_groups.nunique()} duplicate_rows={int(duplicate_row.sum())}")
    print(f"existing_pooled_macro_f1={old_metrics['macro_f1']:.6f} balanced_accuracy={old_metrics['balanced_accuracy']:.6f}")
    print(f"sensitivity_seed={split_cfg['seed']} changed_groups={len(changed_groups)}/{raw_groups.nunique()} pooled_macro_f1={pooled['macro_f1']:.6f} balanced_accuracy={pooled['balanced_accuracy']:.6f} accuracy={pooled['accuracy']:.6f}")
    print(f"sensitivity_elapsed_seconds={sensitivity_summary['elapsed_seconds']:.3f}")
    print(f"output={out_dir}")


if __name__ == "__main__":
    main()
