"""Paired Decision Tree / Random Forest comparison on saved UNSW grouped folds.

The existing Random Forest out-of-fold predictions and row-to-fold assignment
are verified and reused. Only the missing Decision Tree folds are trained.
The official UNSW test file is never opened.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.tree import _tree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_unsw_multiclass import CATEGORICAL_COLUMNS, build_model  # noqa: E402

CONFIG_PATH = ROOT / "configs/unsw_grouped_model_comparison_v1.json"


def selected_config_path() -> Path:
    if "--config" not in sys.argv:
        return CONFIG_PATH
    index = sys.argv.index("--config")
    if index + 1 >= len(sys.argv):
        raise ValueError("--config requires a path")
    path = Path(sys.argv[index + 1])
    return path if path.is_absolute() else ROOT / path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def available_ram_bytes() -> int | None:
    if sys.platform == "win32":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        state = MEMORYSTATUSEX()
        state.dwLength = ctypes.sizeof(state)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            return int(state.ullAvailPhys)
        return None
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return None


def peak_working_set_bytes() -> int | None:
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS_EX()
        counters.cb = ctypes.sizeof(counters)
        try:
            psapi = ctypes.WinDLL("Psapi.dll", use_last_error=True)
            process = ctypes.windll.kernel32.GetCurrentProcess()
            ok = psapi.GetProcessMemoryInfo(
                process, ctypes.byref(counters), counters.cb
            )
            return int(counters.PeakWorkingSetSize) if ok else None
        except (AttributeError, OSError):
            return None
    try:
        import resource

        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    except (ImportError, AttributeError, OSError):
        return None


def matrix_bytes(matrix) -> int:
    if sparse.issparse(matrix):
        return int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)
    return int(matrix.nbytes)


def get_metrics(y_true, y_pred, labels: list[str]) -> dict[str, float | int]:
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
    }


def verify_close(actual: float, expected: float, name: str) -> float:
    difference = abs(float(actual) - float(expected))
    if difference > 1e-12:
        raise ValueError(
            f"Saved Random Forest {name} does not reproduce: "
            f"actual={actual}, saved={expected}, abs_diff={difference}"
        )
    return difference


def write_report(config: dict, result: dict, output_dir: Path, report_path: Path) -> None:
    rf = result["pooled_metrics"]["random_forest"]
    dt = result["pooled_metrics"]["decision_tree"]
    fold_summary = result["fold_summary"]
    per_class = pd.read_csv(output_dir / "per_class_comparison.csv")
    better_dt = per_class.loc[per_class["delta_f1_dt_minus_rf"] > 1e-12, "class"].tolist()
    better_rf = per_class.loc[per_class["delta_f1_dt_minus_rf"] < -1e-12, "class"].tolist()
    tied = per_class.loc[per_class["delta_f1_dt_minus_rf"].abs() <= 1e-12, "class"].tolist()
    peak_working_set = result["resource_preflight"]["peak_process_working_set_bytes"]
    peak_working_set_text = (
        f"{peak_working_set:,} bytes" if peak_working_set is not None
        else "unavailable (process peak-working-set query returned no value)"
    )

    lines = [
        "# UNSW-NB15 Grouped Random Forest vs Decision Tree Comparison",
        "",
        f"**Status:** {result['status_label']}  ",
        f"**Run date (UTC):** {result['run_started_utc']}  ",
        f"**Training rows:** {result['row_count']:,}; **exact feature groups:** {result['group_count']:,}; **folds:** 5",
        "",
        "## Result",
        "",
        "The existing five-fold grouped Random Forest out-of-fold predictions were verified and reused. A grouped Decision Tree was newly evaluated on the exact same row-to-fold assignments. The official test CSV was not opened or used.",
        "",
        "| Model | Pooled macro-F1 (primary) | Pooled balanced accuracy | Accuracy | Macro precision | Macro recall | Weighted-F1 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in (("Random Forest", rf), ("Decision Tree", dt)):
        lines.append(
            f"| {name} | {metrics['f1_macro']:.4f} | {metrics['balanced_accuracy']:.4f} | "
            f"{metrics['accuracy']:.4f} | {metrics['precision_macro']:.4f} | "
            f"{metrics['recall_macro']:.4f} | {metrics['f1_weighted']:.4f} |"
        )
    macro_winner = "Random Forest" if rf["f1_macro"] > dt["f1_macro"] else "Decision Tree"
    ba_winner = "Random Forest" if rf["balanced_accuracy"] > dt["balanced_accuracy"] else "Decision Tree"
    lines += [
        "",
        f"On pooled out-of-fold predictions, **{macro_winner}** has the higher macro-F1 and **{ba_winner}** has the higher balanced accuracy. These are distinct criteria; accuracy is not used alone to select a winner.",
        "",
        "## Fold-wise variation",
        "",
        "Values below are mean and sample standard deviation across the five held-out folds. The pooled OOF scores above are calculated from all 175,341 predictions together and are the primary summary.",
        "",
        "| Model | Macro-F1 mean ± SD | Balanced accuracy mean ± SD | Accuracy mean ± SD |",
        "|---|---:|---:|---:|",
    ]
    for name, stats in fold_summary.items():
        lines.append(
            f"| {name.replace('_', ' ').title()} | {stats['f1_macro_mean']:.4f} ± {stats['f1_macro_sd']:.4f} | "
            f"{stats['balanced_accuracy_mean']:.4f} ± {stats['balanced_accuracy_sd']:.4f} | "
            f"{stats['accuracy_mean']:.4f} ± {stats['accuracy_sd']:.4f} |"
        )
    lines += [
        "",
        "| Fold | RF macro-F1 | DT macro-F1 | DT − RF | RF balanced accuracy | DT balanced accuracy | DT − RF |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    folds = pd.read_csv(output_dir / "paired_fold_comparison.csv")
    for row in folds.itertuples(index=False):
        lines.append(
            f"| {row.fold} | {row.rf_f1_macro:.4f} | {row.dt_f1_macro:.4f} | {row.delta_f1_macro_dt_minus_rf:+.4f} | "
            f"{row.rf_balanced_accuracy:.4f} | {row.dt_balanced_accuracy:.4f} | {row.delta_balanced_accuracy_dt_minus_rf:+.4f} |"
        )
    lines += [
        "",
        "## Per-class comparison",
        "",
        "Positive ΔF1 favors the Decision Tree; negative ΔF1 favors the Random Forest. Full precision, recall, F1, support and both confusion matrices are in the result directory.",
        "",
        "| Class | Support | RF precision / recall / F1 | DT precision / recall / F1 | ΔF1 (DT − RF) |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in per_class.iterrows():
        lines.append(
            f"| {row['class']} | {int(row['support'])} | {row['precision_random_forest']:.3f} / {row['recall_random_forest']:.3f} / {row['f1_random_forest']:.3f} | "
            f"{row['precision_decision_tree']:.3f} / {row['recall_decision_tree']:.3f} / {row['f1_decision_tree']:.3f} | {row['delta_f1_dt_minus_rf']:+.3f} |"
        )
    lines += [
        "",
        f"By class F1, the Decision Tree is higher for: {', '.join(better_dt) if better_dt else 'none'}.",
        f"The Random Forest is higher for: {', '.join(better_rf) if better_rf else 'none'}.",
        f"Exact F1 ties: {', '.join(tied) if tied else 'none'}.",
        "",
        "## Frozen design and verification",
        "",
        f"- Training source: `{config['training_csv']}`; SHA-256 `{result['training_csv_sha256']}`.",
        f"- Target: `{config['target_column']}`. Excluded from predictors: `{', '.join(config['excluded_columns'])}`. Exactly {result['predictor_count']} predictors were used.",
        f"- Exact group: identical 42 predictor values. The saved RF run's row-level fold assignment was reused; fingerprint verification found {result['groups_crossing_folds']} groups crossing folds.",
        "- The saved RF OOF row order, labels, fingerprints, pooled metrics and all five fold metrics were checked against the training file and original result artifacts. Pooled metric differences were zero within 1e-12.",
        "- Both models use the same training rows, held-out rows, target, feature columns, fold IDs and `build_model` preprocessing pipeline: fold-fitted OneHotEncoder (`handle_unknown='ignore'`) for `proto`, `service`, `state`, with numeric predictors passed through.",
        "- Decision Tree hyperparameters follow the previously selected training-only baseline: Gini, best splitter, no depth cap, `min_samples_leaf=1`, and no class weighting. For this paired run, its deterministic per-fold seeds (42–46) were aligned with the saved Random Forest fold seeds; seeds were fixed before fitting and not tuned. Random Forest results use the prior fixed grouped configuration: 200 trees, `min_samples_leaf=2`, and balanced class weights. No grouped held-out fold was used to tune either model.",
        "- The prior settings select class weighting separately for each model based on the earlier training-only development procedure. No model or parameter was selected from these five held-out results.",
        "- Official UNSW test data were not read, trained on, tuned on, or used for model selection.",
        "",
        "## Resource preflight",
        "",
        f"- Available physical RAM before training: {result['resource_preflight']['available_ram_before_training_bytes']:,} bytes ({result['resource_preflight']['available_ram_before_training_bytes'] / 1024**3:.2f} GiB).",
        f"- Available disk before outputs: {result['resource_preflight']['available_disk_before_outputs_bytes']:,} bytes.",
        f"- Training frame deep memory: {result['resource_preflight']['training_frame_deep_bytes']:,} bytes; transformed fold-1 train/held-out matrices: {result['resource_preflight']['fold1_transformed_train_bytes']:,} / {result['resource_preflight']['fold1_transformed_heldout_bytes']:,} bytes ({result['resource_preflight']['transformed_feature_count']} transformed columns).",
        f"- Conservative working-memory estimate including dense-matrix bounds, tree-node bound, source frame, copies, and 1 GiB OS/process reserve: {result['resource_preflight']['conservative_required_bytes']:,} bytes ({result['resource_preflight']['conservative_required_gib']:.2f} GiB). Peak process working set: {peak_working_set_text}.",
        "",
        "## Interpretation and limitations",
        "",
        "- The primary comparison is pooled five-fold grouped macro-F1; balanced accuracy is secondary. Fold means and standard deviations describe this fixed five-fold run only.",
        "- Five folds do not establish statistical significance. No significance test or confidence interval is claimed.",
        "- Exact-vector grouping prevents identical 42-feature vectors crossing folds, but it does not hold out source hosts, sessions, campaigns or time periods. It is not external validation.",
        "- This within-training-file grouped cross-validation is distinct from the official train/test results. The historical official RF macro-F1 0.4765 and DT macro-F1 0.4964 are not directly compared with these grouped OOF metrics.",
        "- The RF configuration was previously evaluated using this dataset and its saved grouped results are verified, not newly retrained. The Decision Tree is a new paired-fold evaluation. This report compares frozen configurations; it does not claim a hyperparameter-optimized model-family contest.",
        "- Rare classes, especially Worms and Shellcode, have small support; their fold/class metrics are noisy.",
        "",
        "## Reproduction and artifacts",
        "",
        f"Run from the project root with: `.{chr(92)}.venv{chr(92)}Scripts{chr(92)}python.exe scripts{chr(92)}evaluate_unsw_grouped_model_comparison_v1.py --config configs{chr(92)}unsw_grouped_model_comparison_v1.json`.",
        "The recorded result directory is intentionally non-overwritable. To reproduce after this run exists, copy the frozen config to a new version and change only its output/report paths, then pass that copy with `--config`. Output files include paired OOF predictions, fold metrics/comparison, per-class metrics, confusion matrices, RF verification, machine-readable metrics and the exact run configuration.",
        "",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if "--render-report" in sys.argv:
        selected_config = json.loads(selected_config_path().read_text(encoding="utf-8"))
        output_snapshot = ROOT / selected_config["output_directory"]
        config_snapshot = output_snapshot / "config_used.json"
        metrics_snapshot = output_snapshot / "metrics.json"
        report_snapshot = ROOT / selected_config["report_path"]
        if report_snapshot.exists() and "--replace-report" not in sys.argv:
            raise FileExistsError(f"Refusing to overwrite report: {report_snapshot}")
        saved_config = json.loads(config_snapshot.read_text(encoding="utf-8"))
        saved_result = json.loads(metrics_snapshot.read_text(encoding="utf-8"))
        write_report(saved_config, saved_result, output_snapshot, report_snapshot)
        status_path = output_snapshot / "run_status.json"
        status = json.loads(status_path.read_text(encoding="utf-8"))
        status.update({
            "status": "completed",
            "report_recovered_from_saved_results": True,
            "report_completed_utc": datetime.now(timezone.utc).isoformat(),
        })
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(f"Report rendered from saved metrics: {report_snapshot}")
        return

    config = json.loads(selected_config_path().read_text(encoding="utf-8"))
    output_dir = ROOT / config["output_directory"]
    report_path = ROOT / config["report_path"]
    train_path = ROOT / config["training_csv"]
    rf_metrics_path = ROOT / config["rf_metrics_json"]
    rf_predictions_path = ROOT / config["rf_oof_predictions_csv"]
    rf_fold_metrics_path = ROOT / config["rf_fold_metrics_csv"]

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output_dir}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite report: {report_path}")
    for path in (train_path, rf_metrics_path, rf_predictions_path, rf_fold_metrics_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    start_utc = datetime.now(timezone.utc).isoformat()
    start_time = time.perf_counter()
    memory_at_start = available_ram_bytes()
    disk_at_start = shutil.disk_usage(ROOT).free
    train_sha = sha256_file(train_path)
    frame = pd.read_csv(train_path)
    frame_deep_bytes = int(frame.memory_usage(deep=True).sum())
    old_metrics = json.loads(rf_metrics_path.read_text(encoding="utf-8"))
    old_folds = pd.read_csv(rf_fold_metrics_path)
    old_oof = pd.read_csv(
        rf_predictions_path,
        dtype={"feature_group_fingerprint_hex": "string"},
    )

    expected_sha = config["expected_training_csv_sha256"]
    if train_sha != expected_sha or train_sha != old_metrics["training_csv_sha256"]:
        raise ValueError("Training CSV hash differs from the frozen verified RF run")
    if config["target_column"] != "attack_cat" or config["excluded_columns"] != [
        "id", "label", "attack_cat"
    ]:
        raise ValueError("Target/excluded fields differ from the frozen design")
    if config["categorical_columns"] != CATEGORICAL_COLUMNS:
        raise ValueError("Categorical preprocessing fields differ from the original pipeline")

    target = config["target_column"]
    excluded = set(config["excluded_columns"])
    required = excluded | set(config["categorical_columns"])
    if required - set(frame.columns):
        raise ValueError(f"Missing required input columns: {sorted(required - set(frame.columns))}")
    if frame[target].isna().any():
        raise ValueError("Target has missing values")
    feature_columns = [column for column in frame.columns if column not in excluded]
    if len(feature_columns) != int(config["expected_predictor_count"]):
        raise ValueError(f"Expected 42 predictors; got {len(feature_columns)}")
    if feature_columns != old_metrics["feature_columns"]:
        raise ValueError("Predictor order differs from the verified RF grouped run")
    if frame[feature_columns].isna().any().any():
        raise ValueError("Predictor missing values prevent exact saved-group verification")
    labels = frame[target].astype(str).str.strip().to_numpy()
    classes = sorted(pd.unique(labels).tolist())
    if classes != old_metrics["classes"]:
        raise ValueError("Target class set differs from the verified RF grouped run")
    if len(frame) != int(old_metrics["rows"]) or len(old_oof) != len(frame):
        raise ValueError("Training rows and saved RF OOF rows are not aligned")
    if not np.array_equal(old_oof["training_row_index"].to_numpy(), np.arange(len(frame))):
        raise ValueError("Saved RF OOF row indices do not match training CSV order")
    if not np.array_equal(old_oof["y_true"].astype(str).to_numpy(), labels):
        raise ValueError("Saved RF OOF labels do not match the training CSV")

    folds = old_oof["fold"].to_numpy(dtype=np.int16)
    if sorted(np.unique(folds).tolist()) != list(range(1, 6)):
        raise ValueError("Saved RF fold assignments are not exactly folds 1–5")
    group_fingerprints = pd.util.hash_pandas_object(
        frame[feature_columns], index=False
    ).to_numpy(dtype="uint64")
    saved_fingerprints = np.fromiter(
        (int(value, 16) for value in old_oof["feature_group_fingerprint_hex"]),
        dtype="uint64",
        count=len(old_oof),
    )
    if not np.array_equal(group_fingerprints, saved_fingerprints):
        raise ValueError("Saved group fingerprints do not match current training rows")
    group_fold_counts = pd.DataFrame(
        {"group": group_fingerprints, "fold": folds}
    ).groupby("group", sort=False)["fold"].nunique()
    crossing_groups = int((group_fold_counts > 1).sum())
    if crossing_groups:
        raise ValueError(f"{crossing_groups} exact-feature groups cross folds")
    if int(group_fold_counts.size) != int(old_metrics["unique_feature_groups"]):
        raise ValueError("Exact feature-group count differs from the verified RF run")

    rf_predictions = old_oof["y_pred"].astype(str).to_numpy()
    rf_pooled = get_metrics(labels, rf_predictions, classes)
    rf_reference = old_metrics["metrics"]
    rf_differences = {
        key: verify_close(rf_pooled[key], rf_reference[key], key)
        for key in rf_pooled
        if key in rf_reference
    }
    rf_fold_rows: dict[int, dict] = {}
    rf_reference_by_fold = old_folds.set_index("fold")
    for fold_number in range(1, 6):
        mask = folds == fold_number
        current = get_metrics(labels[mask], rf_predictions[mask], classes)
        reference = rf_reference_by_fold.loc[fold_number]
        for key, value in current.items():
            if key in reference.index:
                verify_close(value, float(reference[key]), f"fold{fold_number}.{key}")
        rf_fold_rows[fold_number] = current

    # Preflight a fold-fitted transform only; no estimator is fitted here.
    numeric_columns = [column for column in feature_columns if column not in config["categorical_columns"]]
    first_fold = int(config["folds"][0])
    first_valid = np.flatnonzero(folds == first_fold)
    first_fit = np.flatnonzero(folds != first_fold)
    probe = build_model("decision_tree", "default", int(config["estimator_seeds"][0]), numeric_columns)
    preprocessor = probe.named_steps["preprocessor"]
    X_probe_fit = preprocessor.fit_transform(frame.iloc[first_fit][feature_columns])
    X_probe_valid = preprocessor.transform(frame.iloc[first_valid][feature_columns])
    transformed_feature_count = int(X_probe_fit.shape[1])
    fit_matrix_bytes = matrix_bytes(X_probe_fit)
    valid_matrix_bytes = matrix_bytes(X_probe_valid)
    dense_fit_bound = int(len(first_fit) * transformed_feature_count * 8)
    dense_valid_bound = int(len(first_valid) * transformed_feature_count * 8)
    max_tree_nodes = int(2 * len(first_fit) - 1)
    tree_upper_bound = int(
        max_tree_nodes * (_tree.NODE_DTYPE.itemsize + len(classes) * 8)
    )
    working_memory_estimate = int(
        frame_deep_bytes + 2 * (dense_fit_bound + dense_valid_bound + tree_upper_bound)
    )
    os_process_reserve = 1024**3
    conservative_required = working_memory_estimate + os_process_reserve
    memory_before_training = available_ram_bytes()

    del X_probe_fit, X_probe_valid, preprocessor, probe
    if memory_before_training is not None and memory_before_training < conservative_required:
        output_dir.mkdir(parents=True, exist_ok=True)
        blocker = {
            "status": "blocked_before_decision_tree_training",
            "reason": "Available physical memory is below the data-specific conservative estimate plus a 1 GiB OS/process reserve.",
            "available_ram_before_training_bytes": memory_before_training,
            "conservative_required_bytes": conservative_required,
            "estimated_working_memory_bytes": working_memory_estimate,
            "official_test_csv_used": False,
            "training_csv_sha256": train_sha,
        }
        (output_dir / "resource_blocker.json").write_text(json.dumps(blocker, indent=2), encoding="utf-8")
        raise MemoryError(json.dumps(blocker))

    # All preflight checks passed. Only now create this new, isolated result path.
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config_used.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output_dir / "run_status.json").write_text(
        json.dumps({"status": "running", "started_utc": start_utc}, indent=2), encoding="utf-8"
    )

    decision_tree_predictions = np.empty(len(frame), dtype=object)
    decision_tree_predictions[:] = None
    dt_fold_rows: dict[int, dict] = {}
    fold_times: dict[int, float] = {}
    for fold_number, seed in zip(config["folds"], config["estimator_seeds"]):
        fold_number = int(fold_number)
        seed = int(seed)
        valid_indices = np.flatnonzero(folds == fold_number)
        fit_indices = np.flatnonzero(folds != fold_number)
        model = build_model(
            "decision_tree", "default", seed, numeric_columns
        )
        fold_start = time.perf_counter()
        model.fit(
            frame.iloc[fit_indices][feature_columns],
            labels[fit_indices],
        )
        predictions = model.predict(
            frame.iloc[valid_indices][feature_columns]
        ).astype(str)
        fold_times[fold_number] = round(time.perf_counter() - fold_start, 3)
        decision_tree_predictions[valid_indices] = predictions
        dt_fold_rows[fold_number] = get_metrics(labels[valid_indices], predictions, classes)
        del model
        print(
            f"Decision Tree fold {fold_number}/5: fit={len(fit_indices):,}, "
            f"heldout={len(valid_indices):,}, macro_f1={dt_fold_rows[fold_number]['f1_macro']:.6f}",
            flush=True,
        )

    if any(value is None for value in decision_tree_predictions):
        raise RuntimeError("Decision Tree OOF predictions are incomplete")
    decision_tree_predictions = decision_tree_predictions.astype(str)
    dt_pooled = get_metrics(labels, decision_tree_predictions, classes)

    fold_rows = []
    for fold_number in range(1, 6):
        row = {
            "fold": fold_number,
            "fit_rows": int(np.sum(folds != fold_number)),
            "heldout_rows": int(np.sum(folds == fold_number)),
            "estimator_seed": int(config["estimator_seeds"][fold_number - 1]),
            "decision_tree_fit_seconds": fold_times[fold_number],
        }
        for prefix, values in (("rf", rf_fold_rows[fold_number]), ("dt", dt_fold_rows[fold_number])):
            for key, value in values.items():
                if key != "n":
                    row[f"{prefix}_{key}"] = value
        for metric in ("f1_macro", "balanced_accuracy", "accuracy"):
            row[f"delta_{metric}_dt_minus_rf"] = (
                dt_fold_rows[fold_number][metric] - rf_fold_rows[fold_number][metric]
            )
        fold_rows.append(row)

    pooled_oof = pd.DataFrame({
        "training_row_index": np.arange(len(frame), dtype="int64"),
        "fold": folds,
        "feature_group_fingerprint_hex": [f"{int(value):016x}" for value in group_fingerprints],
        "y_true": labels,
        "rf_y_pred": rf_predictions,
        "dt_y_pred": decision_tree_predictions,
    })
    pooled_oof.to_csv(output_dir / "paired_oof_predictions.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(output_dir / "paired_fold_comparison.csv", index=False)

    per_class_rows = []
    for model_name, predictions in (("random_forest", rf_predictions), ("decision_tree", decision_tree_predictions)):
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, predictions, labels=classes, zero_division=0
        )
        for class_name, p, r, f, n in zip(classes, precision, recall, f1, support):
            per_class_rows.append({
                "model": model_name,
                "class": class_name,
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(n),
            })
    long_per_class = pd.DataFrame(per_class_rows)
    wide = long_per_class.pivot(index="class", columns="model", values=["precision", "recall", "f1", "support"])
    wide.columns = [f"{metric}_{model}" for metric, model in wide.columns]
    wide = wide.reset_index()
    wide["delta_f1_dt_minus_rf"] = wide["f1_decision_tree"] - wide["f1_random_forest"]
    wide["delta_precision_dt_minus_rf"] = wide["precision_decision_tree"] - wide["precision_random_forest"]
    wide["delta_recall_dt_minus_rf"] = wide["recall_decision_tree"] - wide["recall_random_forest"]
    wide = wide.rename(columns={"support_random_forest": "support"})
    if "support_decision_tree" in wide and not np.array_equal(wide["support"], wide["support_decision_tree"]):
        raise RuntimeError("Model class supports differ; OOF rows are not paired")
    wide.to_csv(output_dir / "per_class_comparison.csv", index=False)

    for model_name, predictions in (("random_forest", rf_predictions), ("decision_tree", decision_tree_predictions)):
        matrix = confusion_matrix(labels, predictions, labels=classes)
        matrix_df = pd.DataFrame(matrix, index=classes, columns=classes)
        matrix_df.index.name = "actual\\predicted"
        matrix_df.to_csv(output_dir / f"confusion_matrix_{model_name}.csv")
        row_totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(matrix, row_totals, out=np.zeros_like(matrix, dtype=float), where=row_totals != 0)
        normalized_df = pd.DataFrame(normalized, index=classes, columns=classes)
        normalized_df.index.name = "actual\\predicted"
        normalized_df.to_csv(output_dir / f"confusion_matrix_{model_name}_row_normalized.csv")

    paired = pd.DataFrame(fold_rows)
    fold_summary = {}
    for model_name, prefix in (("random_forest", "rf"), ("decision_tree", "dt")):
        fold_summary[model_name] = {}
        for metric in ("f1_macro", "balanced_accuracy", "accuracy"):
            values = paired[f"{prefix}_{metric}"].to_numpy(dtype=float)
            fold_summary[model_name][f"{metric}_mean"] = float(np.mean(values))
            fold_summary[model_name][f"{metric}_sd"] = float(np.std(values, ddof=1))

    available_after = available_ram_bytes()
    disk_after = shutil.disk_usage(ROOT).free
    run_result = {
        "experiment": config["experiment"],
        "status": "completed",
        "status_label": "VERIFIED PAIRED GROUPED COMPARISON",
        "run_started_utc": start_utc,
        "training_csv": config["training_csv"],
        "training_csv_sha256": train_sha,
        "official_test_csv_used": False,
        "target_column": target,
        "excluded_columns": config["excluded_columns"],
        "predictor_count": len(feature_columns),
        "feature_columns": feature_columns,
        "classes": classes,
        "row_count": int(len(frame)),
        "group_count": int(group_fold_counts.size),
        "groups_crossing_folds": crossing_groups,
        "fold_sizes": {str(fold): int(np.sum(folds == fold)) for fold in range(1, 6)},
        "fold_assignment_source": config["rf_oof_predictions_csv"],
        "preprocessing": config["preprocessing"],
        "frozen_models": config["models"],
        "pooled_metrics": {"random_forest": rf_pooled, "decision_tree": dt_pooled},
        "fold_summary": fold_summary,
        "rf_verification": {
            "recomputed_matches_saved_pooled_metrics": True,
            "pooled_metric_absolute_differences": rf_differences,
            "all_five_saved_fold_metrics_match": True,
            "row_order_labels_and_fingerprints_match_source": True,
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "runtime_seconds": round(time.perf_counter() - start_time, 3),
        "resource_preflight": {
            "available_ram_at_process_start_bytes": memory_at_start,
            "available_ram_before_training_bytes": memory_before_training,
            "available_ram_after_run_bytes": available_after,
            "available_disk_before_outputs_bytes": disk_at_start,
            "available_disk_after_outputs_bytes": disk_after,
            "training_frame_deep_bytes": frame_deep_bytes,
            "fold1_transformed_train_bytes": fit_matrix_bytes,
            "fold1_transformed_heldout_bytes": valid_matrix_bytes,
            "transformed_feature_count": transformed_feature_count,
            "dense_fit_matrix_upper_bound_bytes": dense_fit_bound,
            "dense_heldout_matrix_upper_bound_bytes": dense_valid_bound,
            "max_decision_tree_nodes_from_sample_count": max_tree_nodes,
            "decision_tree_node_array_upper_bound_bytes": tree_upper_bound,
            "estimated_working_memory_bytes": working_memory_estimate,
            "os_process_reserve_bytes": os_process_reserve,
            "conservative_required_bytes": conservative_required,
            "conservative_required_gib": conservative_required / 1024**3,
            "peak_process_working_set_bytes": peak_working_set_bytes(),
        },
        "limitations": config["limitations"],
    }
    (output_dir / "random_forest_verification.json").write_text(
        json.dumps(run_result["rf_verification"], indent=2), encoding="utf-8"
    )
    (output_dir / "metrics.json").write_text(json.dumps(run_result, indent=2), encoding="utf-8")
    (output_dir / "run_status.json").write_text(
        json.dumps({"status": "evaluation_complete_report_pending", "evaluation_completed_utc": datetime.now(timezone.utc).isoformat()}, indent=2),
        encoding="utf-8",
    )
    write_report(config, run_result, output_dir, report_path)
    (output_dir / "run_status.json").write_text(
        json.dumps({"status": "completed", "completed_utc": datetime.now(timezone.utc).isoformat()}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "status": run_result["status_label"],
        "pooled_metrics": run_result["pooled_metrics"],
        "fold_summary": fold_summary,
        "per_class_comparison": str(output_dir / "per_class_comparison.csv"),
        "report": str(report_path),
    }, indent=2))


if __name__ == "__main__":
    main()
