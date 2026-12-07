"""Train/evaluate the frozen BoT-IoT binary experiment without extraction.

Raw ZIP members are streamed directly. The Ground Truth archive is never read,
and the frozen temporal split, SHA-256 bottom-k sample, predictors and model
parameters are checked before execution. Outputs are isolated by run directory.
"""

from __future__ import annotations

import ctypes
import csv
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import scipy
import sklearn
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, _tree

ROOT = Path(__file__).resolve().parents[1]
EXEC_CONFIG = ROOT / "configs/bot_iot_binary_training_v1.json"
FROZEN_CONFIG = ROOT / "configs/bot_iot_experiment_v1.json"
SPLIT_SUMMARY = ROOT / "results/bot_iot_experiment_design_v1/run_002/split_feasibility_summary.json"
AUDIT_METADATA = ROOT / "results/bot_iot_full_audit_v1/run_metadata.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


class RunLogger:
    def __init__(self, path: Path):
        self.path = path

    def log(self, message: str) -> None:
        timestamp = datetime.now(timezone.utc).isoformat()
        line = f"[{timestamp}] {message}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def available_ram_bytes() -> int | None:
    if sys.platform == "win32":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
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
                ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]
        try:
            counters = PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(counters)
            psapi = ctypes.WinDLL("Psapi.dll", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return int(counters.PeakWorkingSetSize)
        except (AttributeError, OSError, TypeError):
            return None
        return None
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    except (ImportError, AttributeError, OSError):
        return None


def list_raw_members(archive: zipfile.ZipFile, feature_member: str) -> list[str]:
    candidates: list[tuple[int, str]] = []
    for info in archive.infolist():
        name = info.filename.replace("\\", "/")
        if not name.startswith("Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_") or not name.endswith(".csv"):
            continue
        if name == feature_member or "Feature_Names" in name:
            continue
        try:
            shard_number = int(Path(name).stem.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            continue
        candidates.append((shard_number, name))
    candidates.sort()
    if len(candidates) != 74 or [number for number, _ in candidates] != list(range(1, 75)):
        raise ValueError(f"Expected raw CSV shards 1..74; found {len(candidates)}.")
    return [name for _, name in candidates]


def read_raw_columns(archive: zipfile.ZipFile) -> tuple[str, list[str]]:
    feature_member = next(
        (name for name in archive.namelist() if name.endswith("UNSW_2018_IoT_Botnet_Dataset_Feature_Names.csv")),
        None,
    )
    if feature_member is None:
        raise FileNotFoundError("Feature-name member missing in raw.zip")
    with archive.open(feature_member) as raw_stream:
        text = __import__("io").TextIOWrapper(raw_stream, encoding="utf-8", newline="")
        original = next(csv.reader(text))
    columns = [name.strip() for name in original]
    if len(columns) != 35 or len(set(columns)) != 35:
        raise ValueError(f"Unexpected BoT-IoT raw header: {len(columns)} columns")
    return feature_member, columns


def iter_member_batches(
    archive: zipfile.ZipFile,
    member: str,
    columns: list[str],
    selected_columns: list[str],
    type_map: dict[str, pa.DataType],
    block_size: int,
) -> Iterator[pa.RecordBatch]:
    with archive.open(member, "r") as stream:
        reader = pacsv.open_csv(
            stream,
            read_options=pacsv.ReadOptions(column_names=columns, block_size=block_size),
            parse_options=pacsv.ParseOptions(delimiter=","),
            convert_options=pacsv.ConvertOptions(
                column_types={name: type_map[name] for name in selected_columns},
                include_columns=selected_columns,
                strings_can_be_null=False,
                null_values=[],
            ),
        )
        for batch in reader:
            yield batch


def batch_column(batch: pa.RecordBatch, name: str):
    index = batch.schema.get_field_index(name)
    if index < 0:
        raise KeyError(f"Parsed batch has no column {name!r}")
    return batch.column(index)


def row_epoch_seconds(stime: np.ndarray) -> np.ndarray:
    if not np.isfinite(stime).all():
        raise ValueError("Nonfinite stime found during streaming")
    # Source timestamps have six decimal places; float64 preserves the whole
    # second boundary at this epoch resolution. floor matches the frozen split.
    return np.floor(stime).astype(np.int64)


def make_preprocessor(categorical: list[str], numeric: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numeric", "passthrough", numeric),
        ],
        remainder="drop",
    )


def matrix_nbytes(matrix) -> int:
    if sparse.issparse(matrix):
        return int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)
    return int(matrix.nbytes)


def binary_metrics_from_cm(matrix: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = [int(x) for x in matrix.ravel()]
    support_0, support_1 = tn + fp, fn + tp
    predicted_0, predicted_1 = tn + fn, fp + tp
    p0 = tn / predicted_0 if predicted_0 else 0.0
    r0 = tn / support_0 if support_0 else 0.0
    p1 = tp / predicted_1 if predicted_1 else 0.0
    r1 = tp / support_1 if support_1 else 0.0
    f0 = 2 * p0 * r0 / (p0 + r0) if p0 + r0 else 0.0
    f1 = 2 * p1 * r1 / (p1 + r1) if p1 + r1 else 0.0
    total = tn + fp + fn + tp
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / denominator) if denominator else 0.0
    return {
        "n": total,
        "accuracy": (tn + tp) / total if total else 0.0,
        "macro_f1": (f0 + f1) / 2,
        "balanced_accuracy": (r0 + r1) / 2,
        "mcc": mcc,
        "confusion_matrix_class_order_0_1": [[tn, fp], [fn, tp]],
        "per_class": {
            "0_Normal": {"precision": p0, "recall": r0, "f1": f0, "support": support_0},
            "1_Attack": {"precision": p1, "recall": r1, "f1": f1, "support": support_1},
        },
    }


def byte_count(value: Any) -> int:
    return int(value)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for CSV output {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_frozen_inputs(frozen: dict, execution: dict, split_summary: dict, audit: dict) -> tuple[Path, list[str], list[str]]:
    source = ROOT / frozen["source"]["raw_archive"]
    if not source.is_file():
        raise FileNotFoundError(source)
    stat = source.stat()
    if stat.st_size != frozen["source"]["raw_size_bytes"]:
        raise ValueError("raw.zip size differs from the frozen configuration")
    last_write = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    if last_write != frozen["source"]["raw_last_write_time_local_from_verified_audit"]:
        raise ValueError(f"raw.zip timestamp changed: {last_write}")
    audit_sha = audit["source_files"]["raw.zip"]["actual_sha256"]
    if audit_sha != frozen["source"]["raw_sha256_from_verified_audit"]:
        raise ValueError("Full-audit raw archive SHA-256 differs from frozen config")
    if audit["source_files"]["raw.zip"]["status"] != "PASS":
        raise ValueError("The previous full-audit raw archive integrity check did not pass")

    if frozen["targets"]["primary"]["name"] != "attack":
        raise ValueError("Frozen primary target is no longer attack")
    if frozen["predictors"]["primary_features"] != execution["expected_predictors"]:
        raise ValueError("Execution predictor contract differs from frozen predictors")
    if frozen["temporal_split"]["resolved_cutoffs_exclusive_epoch_seconds"] != execution["cutoffs_epoch_seconds"]:
        raise ValueError("Execution cutoffs differ from frozen temporal boundaries")
    if frozen["training_plan_not_run"]["sampling_hash"] != execution["expected_sampling_hash_description"]:
        raise ValueError("Training sample hash protocol differs from frozen protocol")
    expected_rows = frozen["source"]["expected_raw_rows"]
    if int(split_summary["source"]["parsed_rows"]) != expected_rows:
        raise ValueError("Split-feasibility total row count does not match frozen source rows")
    if split_summary["source"]["sha256"] != audit_sha:
        raise ValueError("Split-feasibility and full-audit source SHA-256 values differ")
    feature_names = execution["expected_predictors"]
    numeric = frozen["predictors"]["primary_numeric"]
    return source, feature_names, numeric


def scan_training_prefixes(
    source: Path,
    config: dict,
    feature_names: list[str],
    logger: RunLogger,
    status: dict,
    status_path: Path,
) -> dict[str, Any]:
    execution = config["execution"]
    cut1, cut2 = [int(v) for v in execution["cutoffs_epoch_seconds"]]
    k = int(execution["sample_attack_rows"])
    needed = ["pkSeqID", "stime", "attack"]
    types = {"pkSeqID": pa.string(), "stime": pa.float64(), "attack": pa.int8()}
    prefix_hist = [0] * (1 << 16)
    train_attack_by_hour: Counter[int] = Counter()
    split_rows = {name: 0 for name in ("train", "validation", "test")}
    split_classes = {name: Counter() for name in ("train", "validation", "test")}
    rows_scanned = 0
    per_member_rows: dict[str, int] = {}
    prefix = execution["sampling_prefix"].encode("utf-8")
    seed_prefix = hashlib.sha256(prefix)
    separator = bytes.fromhex(execution["sampling_separator_hex"])

    with zipfile.ZipFile(source, "r") as archive:
        feature_member = next(
            name for name in archive.namelist()
            if name.endswith("UNSW_2018_IoT_Botnet_Dataset_Feature_Names.csv")
        )
        _, columns = read_raw_columns(archive)
        members = list_raw_members(archive, feature_member)
        status.update({"status": "running", "phase": "sampling_histogram_scan", "rows_scanned": 0})
        write_json(status_path, status)
        for member in members:
            member_rows = 0
            for batch in iter_member_batches(
                archive, member, columns, needed, types,
                int(config["streaming"]["pyarrow_block_size_bytes"]),
            ):
                times = batch_column(batch, "stime").to_numpy(zero_copy_only=False)
                seconds = row_epoch_seconds(np.asarray(times, dtype=np.float64))
                attacks = batch_column(batch, "attack").to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
                ids = batch_column(batch, "pkSeqID").to_pylist()
                if np.any((attacks != 0) & (attacks != 1)):
                    raise ValueError(f"Unexpected binary target value in {member}")
                train_mask = seconds < cut1
                valid_mask = (seconds >= cut1) & (seconds < cut2)
                test_mask = seconds >= cut2
                for name, mask in (("train", train_mask), ("validation", valid_mask), ("test", test_mask)):
                    if mask.any():
                        split_rows[name] += int(mask.sum())
                        values, counts = np.unique(attacks[mask], return_counts=True)
                        for value, count in zip(values, counts):
                            split_classes[name][int(value)] += int(count)

                for index in np.flatnonzero(train_mask):
                    if int(attacks[index]) == 0:
                        continue
                    base = seed_prefix.copy()
                    base.update(separator)
                    base.update(ids[index].encode("utf-8"))
                    digest = base.digest()
                    bucket = int.from_bytes(digest[:2], "big")
                    prefix_hist[bucket] += 1
                    train_attack_by_hour[int(seconds[index]) // 3600] += 1
                count = batch.num_rows
                rows_scanned += count
                member_rows += count
                if rows_scanned // int(config["streaming"]["progress_every_scanned_rows"]) > (rows_scanned - count) // int(config["streaming"]["progress_every_scanned_rows"]):
                    message = f"Sampling scan rows={rows_scanned:,}; train_attack={sum(prefix_hist):,}; available_ram={available_ram_bytes()}"
                    logger.log(message)
                    status.update({"status": "running", "phase": "sampling_histogram_scan", "rows_scanned": rows_scanned, "train_attack_rows_seen": sum(prefix_hist), "last_progress_utc": utc_now()})
                    write_json(status_path, status)
            per_member_rows[member] = member_rows

    expected_total = int(execution["expected_total_rows"])
    if rows_scanned != expected_total:
        raise ValueError(f"Raw row count changed: expected {expected_total:,}; read {rows_scanned:,}")
    expected_counts = execution["expected_partition_counts"]
    for part in ("train", "validation", "test"):
        if split_rows[part] != int(expected_counts[part]["rows"]):
            raise ValueError(f"{part} row count mismatch: expected {expected_counts[part]['rows']:,}; read {split_rows[part]:,}")
        observed = {str(key): int(value) for key, value in split_classes[part].items()}
        if observed != {str(key): int(value) for key, value in expected_counts[part]["attack"].items()}:
            raise ValueError(f"{part} binary class support mismatch: {observed}")

    train_normal = int(split_classes["train"].get(0, 0))
    train_attack = int(sum(prefix_hist))
    if train_normal != int(execution["sample_all_normal_rows"]):
        raise ValueError(f"Expected {execution['sample_all_normal_rows']} train Normal rows; found {train_normal}")
    if train_attack != int(execution["expected_partition_counts"]["train"]["attack"]["1"]):
        raise ValueError("Train attack count does not match the audited temporal partition")
    if train_attack < k:
        raise ValueError("Not enough Attack training rows for the frozen sample")

    cumulative = np.cumsum(np.asarray(prefix_hist, dtype=np.uint64))
    bucket = int(np.searchsorted(cumulative, k, side="left"))
    eligible = int(cumulative[bucket])
    prefix_below = int(cumulative[bucket - 1]) if bucket else 0
    if not (prefix_below < k <= eligible):
        raise RuntimeError("Could not resolve exact bottom-k digest-prefix threshold")

    write_csv(
        ROOT / execution["output_directory"] / "sampling_prefix_histogram.csv",
        [{"first_16_digest_bits": i, "attack_train_rows": count} for i, count in enumerate(prefix_hist) if count],
    )
    result = {
        "raw_rows_scanned": rows_scanned,
        "per_member_rows": per_member_rows,
        "partition_rows": split_rows,
        "partition_attack_support": {name: {str(k): int(v) for k, v in values.items()} for name, values in split_classes.items()},
        "train_attack_rows": train_attack,
        "train_normal_rows": train_normal,
        "attack_training_rows_by_utc_hour": dict(sorted(train_attack_by_hour.items())),
        "digest_prefix_bucket_count": len(prefix_hist),
        "selected_cutoff_first_16_digest_bits": bucket,
        "number_attack_digests_at_or_below_cutoff": eligible,
        "number_attack_digests_strictly_below_cutoff": prefix_below,
        "number_needed_from_cutoff_bucket": k - prefix_below,
        "prefix_histogram": prefix_hist,
    }
    return result


def collect_exact_training_sample(
    source: Path,
    config: dict,
    feature_columns: list[str],
    numeric_columns: list[str],
    logger: RunLogger,
    status: dict,
    status_path: Path,
    scan_result: dict[str, Any],
) -> tuple[pd.DataFrame, dict[int, int]]:
    execution = config["execution"]
    cut1 = int(execution["cutoffs_epoch_seconds"][0])
    k = int(execution["sample_attack_rows"])
    prefix = execution["sampling_prefix"].encode("utf-8")
    seed_prefix = hashlib.sha256(prefix)
    separator = bytes.fromhex(execution["sampling_separator_hex"])
    cutoff_bucket = int(scan_result["selected_cutoff_first_16_digest_bits"])
    selected_columns = ["pkSeqID", "stime", "attack", *feature_columns]
    type_map: dict[str, pa.DataType] = {"pkSeqID": pa.string(), "stime": pa.float64(), "attack": pa.int8()}
    type_map.update({"flgs": pa.string(), "state": pa.string()})
    type_map.update({name: pa.float64() for name in numeric_columns})
    normal_rows: list[tuple] = []
    candidate_attack_rows: list[tuple] = []
    train_rows_seen = 0
    train_normal_seen = 0
    train_attack_candidates = 0
    all_rows_scanned = 0
    status.update({"status": "running", "phase": "sample_collection_scan", "rows_scanned": 0})
    write_json(status_path, status)

    with zipfile.ZipFile(source, "r") as archive:
        feature_member = next(
            name for name in archive.namelist()
            if name.endswith("UNSW_2018_IoT_Botnet_Dataset_Feature_Names.csv")
        )
        _, columns = read_raw_columns(archive)
        members = list_raw_members(archive, feature_member)
        for member in members:
            source_row = 0
            for batch in iter_member_batches(
                archive, member, columns, selected_columns, type_map,
                int(config["streaming"]["pyarrow_block_size_bytes"]),
            ):
                count = batch.num_rows
                seconds = row_epoch_seconds(np.asarray(batch_column(batch, "stime").to_numpy(zero_copy_only=False), dtype=np.float64))
                attacks = batch_column(batch, "attack").to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
                ids = batch_column(batch, "pkSeqID").to_pylist()
                flgs = batch_column(batch, "flgs").to_pylist()
                states = batch_column(batch, "state").to_pylist()
                numeric_arrays = {
                    name: np.asarray(batch_column(batch, name).to_numpy(zero_copy_only=False), dtype=np.float64)
                    for name in numeric_columns
                }
                train_mask = seconds < cut1
                for index in np.flatnonzero(train_mask):
                    train_rows_seen += 1
                    row_id = ids[index]
                    sec = int(seconds[index])
                    numeric = tuple(float(numeric_arrays[name][index]) for name in numeric_columns)
                    if not np.isfinite(numeric).all():
                        raise ValueError(f"Nonfinite primary numeric predictor at {member}:{source_row + index + 1}")
                    if flgs[index] is None or states[index] is None:
                        raise ValueError(f"Missing primary categorical predictor at {member}:{source_row + index + 1}")
                    if int(attacks[index]) == 0:
                        train_normal_seen += 1
                        normal_rows.append((b"", row_id, member, source_row + index + 1, sec, str(flgs[index]), str(states[index]), numeric, 0))
                        continue
                    base = seed_prefix.copy()
                    base.update(separator)
                    base.update(row_id.encode("utf-8"))
                    digest = base.digest()
                    if int.from_bytes(digest[:2], "big") <= cutoff_bucket:
                        train_attack_candidates += 1
                        candidate_attack_rows.append((digest, row_id, member, source_row + index + 1, sec, str(flgs[index]), str(states[index]), numeric, 1))
                source_row += count
                all_rows_scanned += count
                if all_rows_scanned // int(config["streaming"]["progress_every_scanned_rows"]) > (all_rows_scanned - count) // int(config["streaming"]["progress_every_scanned_rows"]):
                    logger.log(f"Sample collection scan rows={all_rows_scanned:,}; candidate_attack_rows={train_attack_candidates:,}; normal_rows={train_normal_seen:,}")
                    status.update({"status": "running", "phase": "sample_collection_scan", "rows_scanned": all_rows_scanned, "normal_rows_collected": train_normal_seen, "attack_candidates_collected": train_attack_candidates, "last_progress_utc": utc_now()})
                    write_json(status_path, status)

    expected_candidates = int(scan_result["number_attack_digests_at_or_below_cutoff"])
    if train_attack_candidates != expected_candidates:
        raise ValueError(f"Digest cutoff candidates mismatch: expected {expected_candidates:,}; collected {train_attack_candidates:,}")
    if train_normal_seen != int(execution["sample_all_normal_rows"]):
        raise ValueError(f"Normal sample mismatch: expected {execution['sample_all_normal_rows']:,}; collected {train_normal_seen:,}")
    if len(candidate_attack_rows) < k:
        raise ValueError(f"Only {len(candidate_attack_rows)} attack candidates for bottom-k {k}")
    candidate_attack_rows.sort(key=lambda row: (row[0], row[1].encode("utf-8")))
    selected_attack = candidate_attack_rows[:k]
    if len(selected_attack) != k:
        raise RuntimeError("Exact Attack bottom-k selection count is wrong")
    digest_boundary = selected_attack[-1][0]
    if any(row[0] > digest_boundary for row in candidate_attack_rows[:k]):
        raise RuntimeError("Bottom-k digest ordering invariant failed")

    rows = normal_rows + selected_attack
    output_columns = [
        "pkSeqID", "source_member", "source_row_number", "sampling_sha256",
        "stime_epoch_second", "attack", *feature_columns,
    ]
    materialized: list[tuple] = []
    for digest, row_id, member, row_number, sec, flg, state, numeric, target in rows:
        materialized.append((
            row_id, member, int(row_number), digest.hex() if digest else "",
            int(sec), int(target), flg, state, *numeric,
        ))
    del rows, normal_rows, candidate_attack_rows, selected_attack
    gc.collect()
    sample = pd.DataFrame.from_records(materialized, columns=output_columns)
    del materialized
    sample["attack"] = sample["attack"].astype(np.int8)
    for name in numeric_columns:
        sample[name] = pd.to_numeric(sample[name], errors="raise").astype(np.float64)
    if len(sample) != int(execution["sample_total_rows"]):
        raise ValueError(f"Final sampled row count mismatch: {len(sample):,}")
    class_counts = sample["attack"].value_counts().to_dict()
    expected_sample_counts = {int(k): int(v) for k, v in execution["sample_class_counts"].items()}
    if {int(k): int(v) for k, v in class_counts.items()} != expected_sample_counts:
        raise ValueError(f"Sample class count mismatch: {class_counts}")
    if sample["pkSeqID"].nunique() != len(sample):
        raise ValueError("Selected training sample contains duplicated pkSeqID values")

    sample_bins = Counter((sample.loc[sample["attack"] == 1, "stime_epoch_second"] // 3600).astype(int).tolist())
    full_bins = {int(key): int(value) for key, value in scan_result["attack_training_rows_by_utc_hour"].items()}
    coverage_rows = []
    for hour in sorted(set(full_bins) | set(sample_bins)):
        full_count, selected_count = full_bins.get(hour, 0), sample_bins.get(hour, 0)
        coverage_rows.append({
            "utc_hour": datetime.fromtimestamp(hour * 3600, tz=timezone.utc).strftime("%Y-%m-%dT%H:00:00Z"),
            "train_attack_rows": full_count,
            "sample_attack_rows": selected_count,
            "train_attack_share": full_count / max(1, sum(full_bins.values())),
            "sample_attack_share": selected_count / max(1, sum(sample_bins.values())),
        })
    write_csv(ROOT / execution["output_directory"] / "training_attack_time_bin_coverage.csv", coverage_rows)

    sample_path = ROOT / execution["output_directory"] / "sampled_training_data.parquet"
    sample.to_parquet(sample_path, index=False, compression="zstd")
    manifest_path = ROOT / execution["output_directory"] / "training_sample_membership.csv.gz"
    sample[["pkSeqID", "source_member", "source_row_number", "attack", "sampling_sha256"]].to_csv(
        manifest_path, index=False, compression="gzip"
    )
    logger.log(
        f"Frozen sample ready: {len(sample):,} rows; Normal={int((sample.attack == 0).sum()):,}; "
        f"Attack={int((sample.attack == 1).sum()):,}; selected_attack_hours={len(sample_bins)}/{len(full_bins)}"
    )
    return sample, dict(sample_bins)


def save_resource_blocker(
    output_dir: Path,
    status: dict,
    status_path: Path,
    available: int | None,
    estimated_required: int,
    stage: str,
    logger: RunLogger,
) -> None:
    blocker = {
        "status": "blocked_before_model_fit",
        "blocker_stage": stage,
        "available_ram_bytes": available,
        "frozen_minimum_available_ram_bytes": 6_000_000_000,
        "conservative_estimated_required_bytes_including_reserve": estimated_required,
        "model_fit_started": False if stage == "before_random_forest_fit" else True,
        "note": "No available-RAM threshold was lowered. Any completed earlier stage artifacts remain preserved.",
    }
    write_json(output_dir / "resource_blocker.json", blocker)
    status.update({"status": "BLOCKED_RESOURCE", "phase": stage, "resource_blocker": blocker, "finished_utc": utc_now()})
    write_json(status_path, status)
    logger.log(f"BLOCKED_RESOURCE: {json.dumps(blocker)}")


def model_configuration(frozen: dict) -> dict[str, Any]:
    return frozen["training_plan_not_run"]["models"]


def evaluate_streaming(
    source: Path,
    columns: list[str],
    feature_columns: list[str],
    numeric_columns: list[str],
    config: dict,
    models: dict[str, Pipeline],
    output_dir: Path,
    logger: RunLogger,
    status: dict,
    status_path: Path,
) -> tuple[dict, dict]:
    execution = config["execution"]
    cut1, cut2 = [int(v) for v in execution["cutoffs_epoch_seconds"]]
    expected = execution["expected_partition_counts"]
    labels_cols = ["pkSeqID", "stime", "attack", *feature_columns]
    types: dict[str, pa.DataType] = {"pkSeqID": pa.string(), "stime": pa.float64(), "attack": pa.int8(), "flgs": pa.string(), "state": pa.string()}
    types.update({name: pa.float64() for name in numeric_columns})
    row_counts = Counter()
    class_counts = {split: Counter() for split in ("validation", "test")}
    confusion = {split: {model: np.zeros((2, 2), dtype=np.int64) for model in models} for split in ("validation", "test")}
    model_seconds = {split: {model: 0.0 for model in models} for split in ("validation", "test")}
    writer_schema = pa.schema([
        ("pkSeqID", pa.string()), ("source_member", pa.string()),
        ("source_row_number", pa.int64()), ("stime", pa.float64()), ("y_true", pa.int8()),
        ("decision_tree_prediction", pa.int8()), ("decision_tree_probability_normal", pa.float32()),
        ("decision_tree_probability_attack", pa.float32()), ("random_forest_prediction", pa.int8()),
        ("random_forest_probability_normal", pa.float32()), ("random_forest_probability_attack", pa.float32()),
    ])
    writers = {
        split: pq.ParquetWriter(output_dir / f"predictions_{split}.parquet", writer_schema, compression="snappy")
        for split in ("validation", "test")
    }
    labels_mem = {
        split: np.lib.format.open_memmap(
            output_dir / f"y_true_{split}.npy", mode="w+", dtype=np.int8,
            shape=(int(expected[split]["rows"]),),
        )
        for split in ("validation", "test")
    }
    scores_mem = {
        (split, model): np.lib.format.open_memmap(
            output_dir / f"scores_{model}_{split}.npy", mode="w+", dtype=np.float32,
            shape=(int(expected[split]["rows"]), 2),
        )
        for split in ("validation", "test") for model in models
    }
    offsets = Counter()
    progress_last = {"validation": 0, "test": 0}
    scan_rows = 0
    start = time.perf_counter()
    status.update({"status": "running", "phase": "validation_test_streaming", "rows_scanned": 0})
    write_json(status_path, status)
    try:
        with zipfile.ZipFile(source, "r") as archive:
            feature_member = next(
                name for name in archive.namelist()
                if name.endswith("UNSW_2018_IoT_Botnet_Dataset_Feature_Names.csv")
            )
            raw_columns = read_raw_columns(archive)[1]
            members = list_raw_members(archive, feature_member)
            for member in members:
                source_row = 0
                for batch in iter_member_batches(
                    archive, member, raw_columns, labels_cols, types,
                    int(config["streaming"]["pyarrow_block_size_bytes"]),
                ):
                    n = batch.num_rows
                    stime = np.asarray(batch_column(batch, "stime").to_numpy(zero_copy_only=False), dtype=np.float64)
                    seconds = row_epoch_seconds(stime)
                    targets = batch_column(batch, "attack").to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
                    ids = batch_column(batch, "pkSeqID").to_pylist()
                    mask_map = {
                        "validation": (seconds >= cut1) & (seconds < cut2),
                        "test": seconds >= cut2,
                    }
                    categorical_arrays = {
                        name: batch_column(batch, name).to_pylist()
                        for name in config["categorical_predictors"]
                    }
                    numeric_arrays = {
                        name: np.asarray(batch_column(batch, name).to_numpy(zero_copy_only=False), dtype=np.float64)
                        for name in numeric_columns
                    }
                    if any(not np.isfinite(values).all() for values in numeric_arrays.values()):
                        raise ValueError(f"Nonfinite primary predictor in {member}")
                    for split, mask in mask_map.items():
                        indices = np.flatnonzero(mask)
                        if indices.size == 0:
                            continue
                        y = targets[indices]
                        if np.any((y != 0) & (y != 1)):
                            raise ValueError(f"Unexpected target value in {split}/{member}")
                        X = pd.DataFrame({
                            name: [categorical_arrays[name][int(i)] for i in indices]
                            if name in categorical_arrays
                            else numeric_arrays[name][indices]
                            for name in feature_columns
                        })
                        if X[config["categorical_predictors"]].isna().any().any():
                            raise ValueError(f"Missing categorical predictor in {split}/{member}")
                        predicted: dict[str, np.ndarray] = {}
                        probabilities: dict[str, np.ndarray] = {}
                        for model_name, model in models.items():
                            model_start = time.perf_counter()
                            proba = model.predict_proba(X)
                            model_seconds[split][model_name] += time.perf_counter() - model_start
                            if list(model.named_steps["classifier"].classes_) != [0, 1]:
                                raise ValueError(f"Unexpected probability class order for {model_name}")
                            probabilities[model_name] = proba.astype(np.float32, copy=False)
                            predicted[model_name] = np.argmax(proba, axis=1).astype(np.int8)
                            codes = y.astype(np.int64) * 2 + predicted[model_name].astype(np.int64)
                            confusion[split][model_name] += np.bincount(codes, minlength=4).reshape(2, 2)
                        begin = offsets[split]
                        end = begin + len(y)
                        if end > len(labels_mem[split]):
                            raise ValueError(f"{split} rows exceeded the frozen expected count")
                        labels_mem[split][begin:end] = y
                        for model_name in models:
                            scores_mem[(split, model_name)][begin:end, :] = probabilities[model_name]
                        ids_selected = [ids[int(i)] for i in indices]
                        source_rows = source_row + indices.astype(np.int64) + 1
                        arrays = [
                            pa.array(ids_selected, type=pa.string()),
                            pa.array([member] * len(y), type=pa.string()),
                            pa.array(source_rows, type=pa.int64()),
                            pa.array(stime[indices], type=pa.float64()),
                            pa.array(y, type=pa.int8()),
                            pa.array(predicted["decision_tree"], type=pa.int8()),
                            pa.array(probabilities["decision_tree"][:, 0], type=pa.float32()),
                            pa.array(probabilities["decision_tree"][:, 1], type=pa.float32()),
                            pa.array(predicted["random_forest"], type=pa.int8()),
                            pa.array(probabilities["random_forest"][:, 0], type=pa.float32()),
                            pa.array(probabilities["random_forest"][:, 1], type=pa.float32()),
                        ]
                        writers[split].write_table(pa.Table.from_arrays(arrays, schema=writer_schema))
                        offsets[split] = end
                        row_counts[split] += len(y)
                        unique, counts = np.unique(y, return_counts=True)
                        for label, count in zip(unique, counts):
                            class_counts[split][int(label)] += int(count)
                    source_row += n
                    scan_rows += n
                    for split in ("validation", "test"):
                        if row_counts[split] - progress_last[split] >= 2_000_000:
                            progress_last[split] = row_counts[split]
                            logger.log(f"Evaluation stream {split} rows={row_counts[split]:,}; scanned={scan_rows:,}")
                            status.update({"status": "running", "phase": "validation_test_streaming", "rows_scanned": scan_rows, "validation_rows_scored": row_counts["validation"], "test_rows_scored": row_counts["test"], "last_progress_utc": utc_now()})
                            write_json(status_path, status)
        for split in ("validation", "test"):
            if row_counts[split] != int(expected[split]["rows"]):
                raise ValueError(f"{split} rows mismatch: expected {expected[split]['rows']:,}; scored {row_counts[split]:,}")
            observed = {str(key): int(value) for key, value in class_counts[split].items()}
            if observed != {str(key): int(value) for key, value in expected[split]["attack"].items()}:
                raise ValueError(f"{split} natural class distribution differs from frozen feasibility summary: {observed}")
    finally:
        for writer in writers.values():
            writer.close()
        for memmap in labels_mem.values():
            memmap.flush()
        for memmap in scores_mem.values():
            memmap.flush()

    elapsed = time.perf_counter() - start
    all_metrics: dict[str, Any] = {"streaming_elapsed_seconds": elapsed, "rows_scanned": scan_rows, "partitions": {}}
    per_class_rows: list[dict[str, Any]] = []
    for split in ("validation", "test"):
        split_metrics: dict[str, Any] = {
            "rows": row_counts[split],
            "class_support": {str(key): int(value) for key, value in class_counts[split].items()},
            "models": {},
            "always_attack_baseline": None,
        }
        for model_name in models:
            basic = binary_metrics_from_cm(confusion[split][model_name])
            truth = np.load(output_dir / f"y_true_{split}.npy", mmap_mode="r")
            scores = np.load(output_dir / f"scores_{model_name}_{split}.npy", mmap_mode="r")
            ap_normal = float(average_precision_score(truth == 0, scores[:, 0]))
            ap_attack = float(average_precision_score(truth == 1, scores[:, 1]))
            basic["average_precision"] = {"0_Normal": ap_normal, "1_Attack": ap_attack}
            basic["threshold"] = 0.5
            basic["model_inference_seconds"] = model_seconds[split][model_name]
            split_metrics["models"][model_name] = basic
            for label, class_name in ((0, "Normal"), (1, "Attack")):
                class_values = basic["per_class"][f"{label}_{class_name}"]
                per_class_rows.append({
                    "split": split, "model": model_name, "class_id": label, "class": class_name,
                    "precision": class_values["precision"], "recall": class_values["recall"],
                    "f1": class_values["f1"], "support": class_values["support"],
                    "average_precision": basic["average_precision"][f"{label}_{class_name}"],
                })
        counts = split_metrics["class_support"]
        baseline_cm = np.array([[0, counts.get("0", 0)], [0, counts.get("1", 0)]], dtype=np.int64)
        split_metrics["always_attack_baseline"] = binary_metrics_from_cm(baseline_cm)
        all_metrics["partitions"][split] = split_metrics
        for model_name in models:
            matrix = pd.DataFrame(
                confusion[split][model_name],
                index=["actual_0_Normal", "actual_1_Attack"],
                columns=["predicted_0_Normal", "predicted_1_Attack"],
            )
            matrix.to_csv(output_dir / f"confusion_matrix_{model_name}_{split}.csv", index=True)
    write_csv(output_dir / "per_class_metrics.csv", per_class_rows)
    return all_metrics, {split: {model: matrix.tolist() for model, matrix in models_by_split.items()} for split, models_by_split in confusion.items()}


def render_report(config: dict, result: dict, report_path: Path) -> None:
    frozen = json.loads((ROOT / config["frozen_source_config"]).read_text(encoding="utf-8"))
    parts = result["evaluation"]["partitions"]
    lines = [
        "# BoT-IoT Binary Attack Classification — Execution Report V2", "",
        f"**Status:** {result['status_label']}  ",
        f"**Run ID:** `{config['execution_id']}`  ",
        f"**Run started (UTC):** {result['started_utc']}  ",
        f"**Input:** existing `raw.zip`; archive was streamed directly, not extracted. `Ground Truth.zip` was not opened or joined.", "",
        "## Frozen experiment", "",
        f"- Target: `attack` (0 Normal, 1 Attack); this is a flow attack label, not incident severity.",
        f"- Train sample: {result['sample']['rows']:,} rows ({result['sample']['normal_rows']:,} Normal + {result['sample']['attack_rows']:,} deterministically sampled Attack).",
        f"- Predictors ({len(result['predictors'])}): `{', '.join(result['predictors'])}`. IDs, endpoints, timestamps, sequence and taxonomy labels were excluded.",
        f"- Temporal cutoffs (exclusive epoch seconds): {frozen['temporal_split']['resolved_cutoffs_exclusive_epoch_seconds']}.",
        "- Preprocessing: training-fitted OneHotEncoder (`handle_unknown='ignore'`) for `flgs`/`state`; strict float64 numeric conversion and passthrough; no scaling or imputation. Validation/test remain at their natural distributions.",
        "- Sampling: exact configured SHA-256 bottom-k over raw UTF-8 `pkSeqID` bytes; the first-16-bit histogram only narrows the candidate set and the final selection is sorted by full digest.",
        "",
        "## Resources and reproducibility", "",
        f"- Available RAM before model fitting: {result['resources']['available_ram_before_first_fit_bytes']:,} bytes; frozen gate: 6,000,000,000 bytes.",
        f"- Conservative estimated requirement including a 1 GiB OS/process reserve: {result['resources']['conservative_required_bytes']:,} bytes ({result['resources']['conservative_required_gib']:.2f} GiB).",
        f"- Training-frame bytes: {result['resources']['sample_dataframe_deep_bytes']:,}; measured preprocessed fit matrix: {result['resources']['preprocessed_training_matrix_bytes']:,} bytes, shape {result['resources']['preprocessed_training_matrix_shape']}.",
        f"- Peak process working set: {result['resources']['peak_process_working_set_bytes'] if result['resources']['peak_process_working_set_bytes'] is not None else 'not available'}.",
        f"- Input archive SHA-256 from the independently verified full audit: `{result['archive']['raw_sha256']}`; current archive size/mtime matched the frozen record.",
        f"- Python {result['environment']['python']}; NumPy {result['environment']['numpy']}; pandas {result['environment']['pandas']}; PyArrow {result['environment']['pyarrow']}; scikit-learn {result['environment']['scikit_learn']}.",
        "",
        "## Model metrics", "",
        "Each partition is evaluated once after fitting; no validation/test rows were used for fitting, sampling, tuning or threshold selection. AP is exact average precision computed from saved per-row probability memmaps.",
        "",
        "| Split | Model | Accuracy | Macro-F1 | Balanced accuracy | Normal P/R/F1 | Attack P/R/F1 | MCC | Normal AP | Attack AP |",
        "|---|---|---:|---:|---:|---|---|---:|---:|---:|",
    ]
    for split in ("validation", "test"):
        for model_name, metrics in parts[split]["models"].items():
            c0, c1 = metrics["per_class"]["0_Normal"], metrics["per_class"]["1_Attack"]
            aps = metrics["average_precision"]
            lines.append(
                f"| {split} | {model_name.replace('_', ' ').title()} | {metrics['accuracy']:.6f} | {metrics['macro_f1']:.6f} | {metrics['balanced_accuracy']:.6f} | "
                f"{c0['precision']:.4f}/{c0['recall']:.4f}/{c0['f1']:.4f} | {c1['precision']:.4f}/{c1['recall']:.4f}/{c1['f1']:.4f} | {metrics['mcc']:.6f} | {aps['0_Normal']:.6f} | {aps['1_Attack']:.6f} |"
            )
        baseline = parts[split]["always_attack_baseline"]
        lines.append(
            f"| {split} | Always Attack baseline | {baseline['accuracy']:.6f} | {baseline['macro_f1']:.6f} | {baseline['balanced_accuracy']:.6f} | "
            f"0/0/0 | 1.0000/{baseline['per_class']['1_Attack']['recall']:.4f}/{baseline['per_class']['1_Attack']['f1']:.4f} | {baseline['mcc']:.6f} | — | — |"
        )
    lines += [
        "", "## Per-class counts and confusion matrices", "",
        f"- Validation support: {parts['validation']['class_support']}; test support: {parts['test']['class_support']}. These counts were checked against the frozen split audit.",
        "- Confusion matrices use rows=true and columns=predicted, class order `[0 Normal, 1 Attack]`. See the four CSV files in the run directory.",
        "- Full per-class metrics and exact AP are in `per_class_metrics.csv` and `metrics.json`.",
        "- Full paired predictions and probabilities are saved in `predictions_validation.parquet` and `predictions_test.parquet`; probability memmaps are retained for reproducible AP.",
        "",
        "## Sampling coverage", "",
        f"Selected Attack rows cover {result['sample']['attack_hour_bins_covered']}/{result['sample']['attack_hour_bins_in_training']} UTC-hour bins represented among all Attack training rows. `training_attack_time_bin_coverage.csv` reports row counts and shares. The sampler was not changed to force time-stratification; short windows may still be underrepresented.",
        "",
        "## Interpretation and limitations", "",
        "- The primary result is binary flow attack-vs-normal classification. The extreme class imbalance makes accuracy insufficient; prioritize Normal recall, macro-F1, balanced accuracy and the confusion matrix.",
        "- The temporal split supports a later-time holdout claim only. No verified source session/run ID exists, and the five-tuple sensitivity is not a session split.",
        "- The uniform hash sample caps training at 500,000 rows; validation and test use every row and preserve their original distributions.",
        "- These labels identify testbed attack flows and do not establish real-world compromise impact or four-band severity.",
        "- No cross-dataset generalization, calibration, or statistical significance claim is made.",
        "",
        "## Reproduction", "",
        r"From the project root: `\.venv\Scripts\python.exe scripts\train_bot_iot_binary_v1.py`. The script refuses an existing run directory; create a new versioned execution config/output path for a repeat.",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def execute() -> None:
    execution_config = json.loads(EXEC_CONFIG.read_text(encoding="utf-8"))
    frozen = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))
    split_summary = json.loads(SPLIT_SUMMARY.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT_METADATA.read_text(encoding="utf-8"))
    run_config = execution_config["execution"]
    source, feature_columns, numeric_columns = verify_frozen_inputs(frozen, run_config, split_summary, audit)
    output_dir = ROOT / run_config["output_directory"]
    report_path = ROOT / run_config["report_path"]
    if output_dir.exists():
        raise FileExistsError(f"Refusing to reuse existing run directory: {output_dir}")
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite report: {report_path}")
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "models").mkdir()
    logger = RunLogger(output_dir / "execution.log")
    status_path = output_dir / "run_status.json"
    status: dict[str, Any] = {
        "status": "running", "phase": "preflight", "execution_id": execution_config["execution_id"],
        "started_utc": utc_now(), "training_started": False, "files_written": [],
    }
    write_json(output_dir / "config_used.json", {
        "execution": execution_config,
        "frozen_experiment": frozen,
        "frozen_experiment_config_sha256": sha256_file(FROZEN_CONFIG),
        "execution_config_sha256": sha256_file(EXEC_CONFIG),
    })
    write_json(status_path, status)
    logger.log("Starting frozen BoT-IoT binary experiment preflight.")

    stat = source.stat()
    disk_free = shutil.disk_usage(ROOT).free
    ram_start = available_ram_bytes()
    if disk_free < int(execution_config["resource_policy"]["free_disk_minimum_bytes"]):
        blocker = {"status": "BLOCKED_RESOURCE", "reason": "Available disk is below the frozen 50 GB minimum.", "available_disk_bytes": disk_free}
        write_json(output_dir / "resource_blocker.json", blocker)
        status.update({"status": "BLOCKED_RESOURCE", "phase": "archive_preflight", "resource_blocker": blocker})
        write_json(status_path, status)
        return
    archive_info = {
        "raw_path": frozen["source"]["raw_archive"],
        "raw_size_bytes": stat.st_size,
        "raw_last_write_time_local": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        "raw_sha256": frozen["source"]["raw_sha256_from_verified_audit"],
        "sha256_basis": "Verified by full audit; archive size and timestamp were rechecked immediately before execution.",
        "ground_truth_opened": False,
    }
    if stat.st_size != int(frozen["source"]["raw_size_bytes"]):
        raise ValueError("raw.zip size differs from the verified archive")
    if archive_info["raw_last_write_time_local"] != frozen["source"]["raw_last_write_time_local_from_verified_audit"]:
        raise ValueError("raw.zip last-write timestamp differs from the verified archive")
    logger.log(f"Preflight RAM={ram_start}; disk_free={disk_free}; raw_archive_bytes={stat.st_size}; no extraction or Ground Truth access.")

    category_predictors = list(frozen["predictors"]["primary_categorical"])
    categorical_values = frozen["predictors"]["categorical_cardinalities_observed_in_feasibility_scan"]
    expected_matrix_columns = len(numeric_columns) + sum(int(categorical_values[name]) for name in category_predictors)
    execution_config["execution"]["expected_transformed_columns_from_frozen_full_scan"] = expected_matrix_columns
    scan_result = scan_training_prefixes(source, execution_config, feature_columns, logger, status, status_path)
    prefix_hist = scan_result.pop("prefix_histogram")
    write_json(output_dir / "sampling_cutoff.json", scan_result)
    sample, sample_bins = collect_exact_training_sample(
        source, execution_config, feature_columns, numeric_columns, logger, status, status_path, scan_result
    )
    sample_deep_bytes = int(sample.memory_usage(deep=True).sum())
    X_train = sample[feature_columns]
    y_train = sample["attack"].to_numpy(dtype=np.int8)
    if not np.array_equal(np.unique(y_train), np.array([0, 1], dtype=np.int8)):
        raise ValueError("Training sample does not contain both classes")
    preprocessing_probe = make_preprocessor(category_predictors, numeric_columns)
    probe_start = time.perf_counter()
    probe_matrix = preprocessing_probe.fit_transform(X_train)
    transformed_columns = int(probe_matrix.shape[1])
    measured_matrix_bytes = matrix_nbytes(probe_matrix)
    matrix_shape = [int(x) for x in probe_matrix.shape]
    category_cardinalities = {
        name: [str(value) for value in values]
        for name, values in zip(category_predictors, preprocessing_probe.named_transformers_["categorical"].categories_)
    }
    del preprocessing_probe, probe_matrix
    gc.collect()
    if transformed_columns != expected_matrix_columns:
        logger.log(f"Observed one-hot column count {transformed_columns} differs from full-scan category upper count {expected_matrix_columns}; train-only sample vocabulary is used and unknown validation/test categories will be ignored.")
    min_leaf = int(frozen["training_plan_not_run"]["models"]["random_forest"]["min_samples_leaf"])
    max_leaves = min(len(sample) // min_leaf, 2 ** int(frozen["training_plan_not_run"]["models"]["random_forest"]["max_depth"]))
    max_nodes = max(1, 2 * max_leaves - 1)
    tree_node_upper = max_nodes * (_tree.NODE_DTYPE.itemsize + 2 * 8)
    rf_tree_upper = tree_node_upper * int(frozen["training_plan_not_run"]["models"]["random_forest"]["n_estimators"])
    dense_fit_bound = len(sample) * transformed_columns * 8
    working_memory_estimate = sample_deep_bytes + 2 * dense_fit_bound + rf_tree_upper
    os_reserve = 1024 ** 3
    conservative_required = working_memory_estimate + os_reserve
    prefit_ram = available_ram_bytes()
    resource_metadata = {
        "available_ram_at_start_bytes": ram_start,
        "available_ram_before_first_fit_bytes": prefit_ram,
        "total_ram_bytes": None,
        "available_disk_before_execution_bytes": disk_free,
        "sample_dataframe_deep_bytes": sample_deep_bytes,
        "preprocessed_training_matrix_shape": matrix_shape,
        "preprocessed_training_matrix_bytes": measured_matrix_bytes,
        "preprocessing_probe_seconds": round(time.perf_counter() - probe_start, 3),
        "transformed_column_count": transformed_columns,
        "one_hot_categories_fit_on_training_sample": category_cardinalities,
        "max_nodes_per_tree_bound": max_nodes,
        "random_forest_tree_array_upper_bound_bytes": rf_tree_upper,
        "dense_training_matrix_upper_bound_bytes": dense_fit_bound,
        "estimated_working_memory_bytes_before_1_gib_os_reserve": working_memory_estimate,
        "os_process_reserve_bytes": os_reserve,
        "conservative_required_bytes": conservative_required,
        "conservative_required_gib": conservative_required / 1024 ** 3,
        "peak_process_working_set_bytes": None,
    }
    write_json(output_dir / "preprocessing_and_resource_preflight.json", resource_metadata)
    logger.log(f"Pre-fit resources available={prefit_ram}; estimated conservative requirement={conservative_required}; sample memory={sample_deep_bytes}; transformed matrix={matrix_shape}/{measured_matrix_bytes} bytes.")
    if prefit_ram is None or prefit_ram < 6_000_000_000 or prefit_ram < conservative_required:
        save_resource_blocker(output_dir, status, status_path, prefit_ram, conservative_required, "before_random_forest_fit", logger)
        return

    model_config = model_configuration(frozen)
    models: dict[str, Pipeline] = {}
    model_train_seconds: dict[str, float] = {}
    model_paths = {
        "random_forest": output_dir / "models/random_forest.joblib",
        "decision_tree": output_dir / "models/decision_tree.joblib",
    }
    for model_name in ("random_forest", "decision_tree"):
        current_ram = available_ram_bytes()
        if current_ram is None or current_ram < 6_000_000_000 or current_ram < conservative_required:
            save_resource_blocker(output_dir, status, status_path, current_ram, conservative_required, f"before_{model_name}_fit", logger)
            # Keep any model already trained; the status accurately identifies partial completion.
            status["models_trained"] = list(model_train_seconds)
            write_json(status_path, status)
            return
        if model_name == "random_forest":
            params = model_config["random_forest"]
            estimator = RandomForestClassifier(
                n_estimators=int(params["n_estimators"]), max_depth=int(params["max_depth"]),
                min_samples_leaf=int(params["min_samples_leaf"]), max_features=params["max_features"],
                class_weight=params["class_weight"], n_jobs=int(params["n_jobs"]),
                random_state=int(params["random_state"]),
            )
        else:
            params = model_config["decision_tree"]
            estimator = DecisionTreeClassifier(
                max_depth=int(params["max_depth"]), min_samples_leaf=int(params["min_samples_leaf"]),
                class_weight=params["class_weight"], random_state=int(params["random_state"]),
            )
        pipeline = Pipeline([
            ("preprocessor", make_preprocessor(category_predictors, numeric_columns)),
            ("classifier", estimator),
        ])
        status.update({"status": "running", "phase": f"{model_name}_fit", "training_started": True, "current_model": model_name, "available_ram_before_model_fit_bytes": current_ram})
        write_json(status_path, status)
        logger.log(f"Starting {model_name} fit on identical {len(sample):,}-row sample; available RAM={current_ram}.")
        fit_start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        model_train_seconds[model_name] = round(time.perf_counter() - fit_start, 3)
        if list(pipeline.named_steps["classifier"].classes_) != [0, 1]:
            raise ValueError(f"Unexpected fitted class order: {pipeline.named_steps['classifier'].classes_}")
        joblib.dump(pipeline, model_paths[model_name], compress=0)
        model_record = {
            "model": model_name,
            "train_seconds": model_train_seconds[model_name],
            "model_path": str(model_paths[model_name].relative_to(ROOT)),
            "model_size_bytes": model_paths[model_name].stat().st_size,
            "model_sha256": sha256_file(model_paths[model_name]),
            "training_rows": len(sample),
            "training_class_support": {"0": int((y_train == 0).sum()), "1": int((y_train == 1).sum())},
            "parameters": params,
            "classes": [int(x) for x in pipeline.named_steps["classifier"].classes_],
        }
        write_json(output_dir / f"model_metadata_{model_name}.json", model_record)
        status.setdefault("models_trained", []).append(model_name)
        status.update({"status": "running", "phase": f"{model_name}_fit_complete", "current_model": None})
        write_json(status_path, status)
        logger.log(f"Finished {model_name}: train_seconds={model_train_seconds[model_name]:.3f}; model_bytes={model_record['model_size_bytes']:,}; sha256={model_record['model_sha256']}")
        del pipeline, estimator
        gc.collect()

    # Reload both frozen models for one paired chronological pass, maintaining
    # equal rows and avoiding a second full archive scan.
    models = {name: joblib.load(path) for name, path in model_paths.items()}
    with zipfile.ZipFile(source, "r") as archive:
        raw_columns = read_raw_columns(archive)[1]
    result_metrics, confusion_summary = evaluate_streaming(
        source, raw_columns, feature_columns, numeric_columns,
        execution_config, models, output_dir, logger, status, status_path,
    )
    del models
    gc.collect()
    sample_class_counts = {str(int(k)): int(v) for k, v in sample["attack"].value_counts().sort_index().items()}
    sample_info = {
        "rows": len(sample),
        "normal_rows": int((sample.attack == 0).sum()),
        "attack_rows": int((sample.attack == 1).sum()),
        "class_counts": sample_class_counts,
        "attack_hour_bins_covered": len(sample_bins),
        "attack_hour_bins_in_training": len(scan_result["attack_training_rows_by_utc_hour"]),
        "digest_cutoff_full_sha256_hex": scan_result.get("digest_cutoff_full_sha256_hex"),
        "row_order": execution_config["sampling_implementation"]["row_order"],
        "sampling_method": execution_config["sampling_implementation"]["method"],
        "sample_data_sha256": sha256_file(output_dir / "sampled_training_data.parquet"),
        "sample_membership_sha256": sha256_file(output_dir / "training_sample_membership.csv.gz"),
    }
    source_archive = {
        **archive_info,
        "data_quality_audit_completed": audit["finished_at"],
        "full_audit_sha256_verified": True,
    }
    peak = peak_working_set_bytes()
    resource_metadata["peak_process_working_set_bytes"] = peak
    resource_metadata["available_ram_after_run_bytes"] = available_ram_bytes()
    write_json(output_dir / "preprocessing_and_resource_preflight.json", resource_metadata)
    result = {
        "experiment_id": execution_config["execution_id"],
        "status": "completed",
        "status_label": "VERIFIED EXECUTED EXPERIMENT",
        "started_utc": status["started_utc"],
        "completed_utc": utc_now(),
        "archive": source_archive,
        "target": {"column": "attack", "values": {"0": "Normal", "1": "Attack"}, "not_severity": True},
        "predictors": feature_columns,
        "excluded_predictors": frozen["predictors"]["excluded"],
        "cutoffs_epoch_seconds": run_config["cutoffs_epoch_seconds"],
        "sample": sample_info,
        "sampling_cutoff": {k: v for k, v in scan_result.items() if k != "attack_training_rows_by_utc_hour"},
        "training": {
            "rows_by_class": sample_class_counts,
            "model_fit_seconds": model_train_seconds,
            "models": {
                name: json.loads((output_dir / f"model_metadata_{name}.json").read_text(encoding="utf-8"))
                for name in ("random_forest", "decision_tree")
            },
            "preprocessing": "OneHotEncoder(handle_unknown='ignore') for flgs/state, numeric passthrough; each pipeline fit preprocessing on the same sampled training rows only.",
            "threshold": 0.5,
        },
        "evaluation": result_metrics,
        "confusion_matrices": confusion_summary,
        "resources": resource_metadata,
        "environment": {
            "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "pyarrow": pa.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
        },
        "reproducibility": {
            "execution_config_sha256": sha256_file(EXEC_CONFIG),
            "frozen_config_sha256": sha256_file(FROZEN_CONFIG),
            "script_sha256": sha256_file(Path(__file__)),
            "training_sample_data_path": "sampled_training_data.parquet",
            "sample_membership_path": "training_sample_membership.csv.gz",
        },
        "limitations": [
            "Temporal holdout supports a later-time claim only; no authoritative run/session mapping was verified.",
            "Uniform deterministic hash sampling is not time-stratified; hourly coverage is described but not forced.",
            "Predictions and labels are for testbed network-flow records, not incident impact or severity.",
            "No external dataset transfer or statistical significance test is performed.",
        ],
    }
    write_json(output_dir / "metrics.json", result)
    pd.DataFrame([{"split": split, **result_metrics["partitions"][split]["models"][model], "model": model} for split in ("validation", "test") for model in ("random_forest", "decision_tree")]).to_json(output_dir / "metrics_compact.json", orient="records", indent=2)
    report_path = ROOT / run_config["report_path"]
    render_report(execution_config, result, report_path)
    status.update({"status": "completed", "phase": "complete", "finished_utc": utc_now(), "training_started": True, "evaluation_completed": True, "validation_rows_scored": result_metrics["partitions"]["validation"]["rows"], "test_rows_scored": result_metrics["partitions"]["test"]["rows"], "rows_scanned": result_metrics["rows_scanned"], "report_path": str(report_path.relative_to(ROOT)), "metrics_path": str((output_dir / 'metrics.json').relative_to(ROOT))})
    write_json(status_path, status)
    logger.log(f"Completed BoT-IoT experiment. Metrics: {output_dir / 'metrics.json'}; report: {report_path}")
    checksums = {}
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name != "checksums.json":
            checksums[str(path.relative_to(output_dir)).replace("\\", "/")] = {
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    checksums[str(report_path.relative_to(ROOT)).replace("\\", "/")] = {"size_bytes": report_path.stat().st_size, "sha256": sha256_file(report_path)}
    write_json(output_dir / "checksums.json", checksums)


def main() -> int:
    execution = json.loads(EXEC_CONFIG.read_text(encoding="utf-8"))["execution"]
    output_dir = ROOT / execution["output_directory"]
    if output_dir.exists():
        print(f"Refusing to overwrite existing run directory: {output_dir}", file=sys.stderr)
        return 2
    try:
        execute()
        return 0
    except Exception as error:  # preserve all partial artifacts and the traceback
        if output_dir.exists():
            status_path = output_dir / "run_status.json"
            try:
                status = json.loads(status_path.read_text(encoding="utf-8"))
                status.update({"status": "failed", "phase": status.get("phase", "unknown"), "error": repr(error), "traceback": traceback.format_exc(), "failed_utc": utc_now()})
                write_json(status_path, status)
            except Exception:
                pass
            try:
                RunLogger(output_dir / "execution.log").log(f"FAILED: {type(error).__name__}: {error}")
            except Exception:
                pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
