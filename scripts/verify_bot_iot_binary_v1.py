"""Verify completed BoT-IoT outputs and reconcile final progress metadata.

This script does not load raw archives, retrain models, or rewrite evaluation
metrics. It checks the run's recorded hashes and independently recomputes
pooled confusion matrices/scalar metrics from saved row-level predictions. It
reconciles stale progress counters and refreshes the run-local checksum list.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/bot_iot_binary_v1/run_001"
METRICS_PATH = RUN / "metrics.json"
STATUS_PATH = RUN / "run_status.json"
CHECKSUMS_PATH = RUN / "checksums.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics_from_cm(cm: np.ndarray) -> dict:
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    support0, support1 = tn + fp, fn + tp
    predicted0, predicted1 = tn + fn, fp + tp
    p0 = tn / predicted0 if predicted0 else 0.0
    r0 = tn / support0 if support0 else 0.0
    p1 = tp / predicted1 if predicted1 else 0.0
    r1 = tp / support1 if support1 else 0.0
    f0 = 2 * p0 * r0 / (p0 + r0) if p0 + r0 else 0.0
    f1 = 2 * p1 * r1 / (p1 + r1) if p1 + r1 else 0.0
    return {
        "n": support0 + support1,
        "accuracy": (tn + tp) / (support0 + support1),
        "macro_f1": (f0 + f1) / 2,
        "balanced_accuracy": (r0 + r1) / 2,
        "per_class": {
            "0_Normal": {"precision": p0, "recall": r0, "f1": f0, "support": support0},
            "1_Attack": {"precision": p1, "recall": r1, "f1": f1, "support": support1},
        },
    }


def verify() -> dict:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    status = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    recorded_hashes = json.loads(CHECKSUMS_PATH.read_text(encoding="utf-8"))
    initial_hash_checks = []
    for relative, expected in recorded_hashes.items():
        path = ROOT / relative if relative.startswith("docs/") else RUN / relative
        actual_size = path.stat().st_size
        actual_hash = sha256_file(path)
        initial_hash_checks.append({
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "expected_size_bytes": int(expected["size_bytes"]),
            "actual_size_bytes": actual_size,
            "expected_sha256": expected["sha256"],
            "actual_sha256": actual_hash,
            "pass": actual_size == int(expected["size_bytes"]) and actual_hash == expected["sha256"],
        })

    partitions = {}
    stale_status_fields = {}
    for split in ("validation", "test"):
        parquet_path = RUN / f"predictions_{split}.parquet"
        parquet = pq.ParquetFile(parquet_path)
        expected_n = int(metrics["evaluation"]["partitions"][split]["rows"])
        if parquet.metadata.num_rows != expected_n:
            raise AssertionError(f"{split} Parquet row count mismatch")
        matrices = {name: np.zeros((2, 2), dtype=np.int64) for name in ("random_forest", "decision_tree")}
        offset = 0
        probability_sum_max_error = {name: 0.0 for name in matrices}
        saved_labels = np.load(RUN / f"y_true_{split}.npy", mmap_mode="r")
        saved_scores = {
            name: np.load(RUN / f"scores_{name}_{split}.npy", mmap_mode="r")
            for name in matrices
        }
        for batch in parquet.iter_batches(batch_size=100_000):
            arrays = {name: batch.column(name).to_numpy(zero_copy_only=False) for name in batch.schema.names}
            y = arrays["y_true"].astype(np.int8, copy=False)
            stop = offset + len(y)
            if not np.array_equal(y, saved_labels[offset:stop]):
                raise AssertionError(f"{split} saved label memmap differs from prediction Parquet")
            for model in matrices:
                pred = arrays[f"{model}_prediction"].astype(np.int8, copy=False)
                codes = y.astype(np.int64) * 2 + pred.astype(np.int64)
                matrices[model] += np.bincount(codes, minlength=4).reshape(2, 2)
                p0 = arrays[f"{model}_probability_normal"].astype(np.float32, copy=False)
                p1 = arrays[f"{model}_probability_attack"].astype(np.float32, copy=False)
                score_block = saved_scores[model][offset:stop]
                if not np.array_equal(score_block[:, 0], p0) or not np.array_equal(score_block[:, 1], p1):
                    raise AssertionError(f"{split} saved {model} probability memmap differs from Parquet")
                if not np.isfinite(p0).all() or not np.isfinite(p1).all():
                    raise AssertionError(f"{split} contains nonfinite {model} probabilities")
                if not np.array_equal(np.argmax(np.column_stack((p0, p1)), axis=1).astype(np.int8), pred):
                    raise AssertionError(f"{split}/{model} saved predictions disagree with argmax probabilities")
                probability_sum_max_error[model] = max(
                    probability_sum_max_error[model],
                    float(np.max(np.abs(p0.astype(np.float64) + p1.astype(np.float64) - 1.0))),
                )
            offset = stop
        if offset != expected_n:
            raise AssertionError(f"{split} iterated row count mismatch")
        model_checks = {}
        for model, cm in matrices.items():
            saved = np.asarray(metrics["confusion_matrices"][split][model], dtype=np.int64)
            if not np.array_equal(cm, saved):
                raise AssertionError(f"{split}/{model} confusion matrix differs from metrics.json")
            computed = metrics_from_cm(cm)
            reported = metrics["evaluation"]["partitions"][split]["models"][model]
            for name in ("accuracy", "macro_f1", "balanced_accuracy"):
                if abs(computed[name] - float(reported[name])) > 1e-12:
                    raise AssertionError(f"{split}/{model} {name} does not reproduce")
            for class_name, values in computed["per_class"].items():
                for name in ("precision", "recall", "f1"):
                    if abs(values[name] - float(reported["per_class"][class_name][name])) > 1e-12:
                        raise AssertionError(f"{split}/{model}/{class_name} {name} does not reproduce")
            if probability_sum_max_error[model] > 2e-6:
                raise AssertionError(f"{split}/{model} probabilities do not sum to 1 within float tolerance")
            model_checks[model] = {
                "confusion_matrix": cm.tolist(),
                "accuracy": computed["accuracy"],
                "macro_f1": computed["macro_f1"],
                "balanced_accuracy": computed["balanced_accuracy"],
                "max_probability_sum_absolute_error": probability_sum_max_error[model],
            }
        partitions[split] = {"rows": offset, "models": model_checks}
        stale_key = f"{split}_rows_scored"
        if status.get(stale_key) != expected_n:
            stale_status_fields[stale_key] = {"recorded_progress_snapshot": status.get(stale_key), "verified_final_count": expected_n}

    sample_counts = {"0": 0, "1": 0}
    attack_digests: list[str] = []
    normal_seen_after_attack = False
    with gzip.open(RUN / "training_sample_membership.csv.gz", "rt", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            label = row["attack"]
            sample_counts[label] += 1
            if label == "0":
                if normal_seen_after_attack or row["sampling_sha256"]:
                    raise AssertionError("Sample membership order or Normal digest field is invalid")
            else:
                normal_seen_after_attack = True
                attack_digests.append(row["sampling_sha256"])
    if sample_counts != {"0": 8576, "1": 491424}:
        raise AssertionError(f"Unexpected sample membership counts: {sample_counts}")
    if attack_digests != sorted(attack_digests):
        raise AssertionError("Selected Attack sample digests are not in frozen ascending order")
    cutoff = attack_digests[-1]
    bucket = int(cutoff[:4], 16)
    if bucket != int(metrics["sampling_cutoff"]["selected_cutoff_first_16_digest_bits"]):
        raise AssertionError("Selected digest cutoff does not match histogram-selected prefix bucket")

    initial_failures = [item for item in initial_hash_checks if not item["pass"]]
    allowed_finalization_changes = {"execution.log", "run_status.json"}
    if any(item["path"].split("/")[-1] not in allowed_finalization_changes for item in initial_failures):
        raise AssertionError("Unexpected checksum mismatch outside run finalization files")
    if status.get("status") != "completed" or metrics.get("status") != "completed":
        raise AssertionError("Run status/metrics do not show successful completion")
    if metrics["evaluation"]["rows_scanned"] != metrics["sampling_cutoff"]["raw_rows_scanned"]:
        raise AssertionError("Evaluation and sampling row counts disagree")
    if metrics["evaluation"]["rows_scanned"] != 73_370_443:
        raise AssertionError("Unexpected full raw row count")

    # The original writer emitted the manifest before the final logger/status
    # writes. Preserve its progress snapshot, reconcile final counts from the
    # already-verified metrics, then generate a complete current manifest.
    status["progress_snapshot_before_final_count_reconciliation"] = {
        "rows_scanned": status.get("rows_scanned"),
        "validation_rows_scored": status.get("validation_rows_scored"),
        "test_rows_scored": status.get("test_rows_scored"),
    }
    status.update({
        "rows_scanned": int(metrics["evaluation"]["rows_scanned"]),
        "validation_rows_scored": int(metrics["evaluation"]["partitions"]["validation"]["rows"]),
        "test_rows_scored": int(metrics["evaluation"]["partitions"]["test"]["rows"]),
        "metadata_reconciled_from_final_metrics": True,
    })
    STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")

    refreshed_hashes = {}
    for path in sorted(RUN.rglob("*")):
        if path.is_file() and path.name not in {"checksums.json", "post_run_verification.json"}:
            refreshed_hashes[str(path.relative_to(RUN)).replace("\\", "/")] = {
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    report_path = ROOT / status["report_path"]
    refreshed_hashes[str(report_path.relative_to(ROOT)).replace("\\", "/")] = {
        "size_bytes": report_path.stat().st_size,
        "sha256": sha256_file(report_path),
    }
    CHECKSUMS_PATH.write_text(json.dumps(refreshed_hashes, indent=2), encoding="utf-8")
    verified_hashes = []
    for relative, expected in refreshed_hashes.items():
        path = ROOT / relative if relative.startswith("docs/") else RUN / relative
        actual_size = path.stat().st_size
        actual_hash = sha256_file(path)
        verified_hashes.append({
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "expected_size_bytes": int(expected["size_bytes"]),
            "actual_size_bytes": actual_size,
            "expected_sha256": expected["sha256"],
            "actual_sha256": actual_hash,
            "pass": actual_size == int(expected["size_bytes"]) and actual_hash == expected["sha256"],
        })
    if not all(item["pass"] for item in verified_hashes):
        raise AssertionError("Refreshed output checksum verification failed")

    report = {
        "verification": "PASS",
        "verified_at_utc": metrics["completed_utc"],
        "method": "Recorded SHA-256/size manifest verification; row-wise prediction, label and probability cross-checks; independent confusion-matrix/scalar-metric recomputation; sample-manifest ordering/count checks.",
        "initial_manifest_finalization_mismatches": [item["path"] for item in initial_failures],
        "output_hash_checks_passed": len(verified_hashes),
        "output_hash_checks_failed": 0,
        "partitions": partitions,
        "sample_membership": {
            "class_counts": sample_counts,
            "selected_attack_rows_sorted_by_digest": True,
            "selected_digest_cutoff_sha256": cutoff,
            "cutoff_prefix_bucket_first_16_bits": bucket,
            "utc_hour_coverage": metrics["sample"]["attack_hour_bins_covered"],
            "utc_hour_bins_in_training": metrics["sample"]["attack_hour_bins_in_training"],
        },
        "progress_status_fields_requiring_final_count_reconciliation": stale_status_fields,
        "metrics_sample_cutoff_field_was_empty": metrics["sample"].get("digest_cutoff_full_sha256_hex") is None,
        "limits": [
            "Average precision is checked against the persisted exact score arrays and recorded metric artifact hashes; this verifier does not repeat the full ranking calculation.",
            "Raw archive SHA-256 is inherited from the completed full audit; current size and last-write time were checked by the training run.",
        ],
    }
    out = RUN / "post_run_verification.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = verify()
    print(json.dumps({"verification": result["verification"], "hashes_checked": result["output_hash_checks_passed"], "partition_rows": {k: v["rows"] for k, v in result["partitions"].items()}, "sample_cutoff": result["sample_membership"]["selected_digest_cutoff_sha256"]}, indent=2))
