#!/usr/bin/env python
"""Read-only BoT-IoT temporal and five-tuple split feasibility scan.

Reads the existing raw ZIP directly, never extracts or changes it, never opens
Ground Truth, and never trains a model. Scratch tuple fingerprints are written
to a newly-created system temporary directory and preserved for auditability.
Existing result directories are never overwritten.
"""
from __future__ import annotations

import argparse
import array
import csv
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/bot_iot_experiment_v1.json"
RAW_COLUMNS = [
    "pkSeqID", "stime", "flgs", "proto", "saddr", "sport", "daddr", "dport",
    "pkts", "bytes", "state", "ltime", "seq", "dur", "mean", "stddev",
    "smac", "dmac", "sum", "min", "max", "soui", "doui", "sco", "dco",
    "spkts", "dpkts", "sbytes", "dbytes", "rate", "srate", "drate",
    "attack", "category", "subcategory",
]
CATEGORIES = ["Normal", "DDoS", "DoS", "Reconnaissance", "Theft"]
SUBCATEGORIES = [
    "Data_Exfiltration", "HTTP", "Keylogging", "Normal", "OS_Fingerprint",
    "Service_Scan", "TCP", "UDP",
]
HASH_DTYPE = np.dtype([("w0", ">u8"), ("w1", ">u8"), ("w2", ">u8"), ("w3", ">u8")])
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none"}
FLOW_FIELDS = ["saddr", "sport", "daddr", "dport", "proto"]
CATEGORICAL_FIELDS = ["flgs", "state", "proto"]
RAW_EXPECTED_COUNTS = {
    "attack": {"0": 9543, "1": 73360900},
    "category": {
        "Normal": 9543, "DDoS": 38532480, "DoS": 33005194,
        "Reconnaissance": 1821639, "Theft": 1587,
    },
    "subcategory": {
        "Data_Exfiltration": 118, "HTTP": 49477, "Keylogging": 1469,
        "Normal": 9543, "OS_Fingerprint": 358275, "Service_Scan": 1463364,
        "TCP": 31863600, "UDP": 39624597,
    },
}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def archive_members(archive: zipfile.ZipFile) -> list[str]:
    candidates = []
    for info in archive.infolist():
        name = info.filename.replace("\\", "/")
        if (name.startswith("Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_")
                and name.endswith(".csv") and "Feature_Names" not in name):
            stem = Path(name).stem
            try:
                number = int(stem.rsplit("_", 1)[1])
            except (IndexError, ValueError):
                continue
            candidates.append((number, name))
    candidates.sort()
    if len(candidates) != 74 or [n for n, _ in candidates] != list(range(1, 75)):
        raise RuntimeError(f"Expected raw shard files 1..74; found {len(candidates)} candidates.")
    return [name for _, name in candidates]


def epoch_second(value: str) -> int:
    """Parse the integral second exactly; fractional digits do not affect binning."""
    whole, dot, fraction = value.partition(".")
    if not whole or not whole.lstrip("-").isdigit() or (dot and (not fraction or not fraction.isdigit())):
        raise ValueError(f"Invalid stime value {value!r}")
    return int(whole)


def split_index(value: int, train_cut: int, val_cut: int) -> int:
    return 0 if value < train_cut else (1 if value < val_cut else 2)


def choose_nearest_boundary(hist_total: array.array, min_sec: int, target: int) -> tuple[int, int]:
    cumulative = 0
    best_distance = None
    best_cumulative = 0
    best_cut = min_sec
    for offset, count in enumerate(hist_total):
        cumulative += count
        cut = min_sec + offset + 1  # exclusive epoch second
        distance = abs(cumulative - target)
        if best_distance is None or distance < best_distance:
            best_distance, best_cumulative, best_cut = distance, cumulative, cut
    return best_cut, best_cumulative


def class_histograms(min_sec: int, max_sec: int) -> tuple[dict[str, array.array], array.array]:
    length = max_sec - min_sec + 1
    names = [f"category:{name}" for name in CATEGORIES] + [f"subcategory:{name}" for name in SUBCATEGORIES]
    hist = {name: array.array("I", [0]) * length for name in names}
    if hist[names[0]].itemsize != 4:
        raise RuntimeError("Expected 32-bit unsigned support counters.")
    totals = array.array("I", [0]) * length
    return hist, totals


def timestamp_support(hist: dict[str, array.array], totals: array.array, min_sec: int,
                      cut1_exclusive: int, cut2_exclusive: int) -> dict[str, Any]:
    row_counts = [0, 0, 0]
    for offset, n in enumerate(totals):
        if not n:
            continue
        second = min_sec + offset
        part = 0 if second < cut1_exclusive else (1 if second < cut2_exclusive else 2)
        row_counts[part] += n
    partition_class_counts = {
        part: {"attack": {"0": 0, "1": 0},
               "category": {name: 0 for name in CATEGORIES},
               "subcategory": {name: 0 for name in SUBCATEGORIES}}
        for part in ("train", "validation", "test")
    }
    partition_names = ("train", "validation", "test")
    for offset, n in enumerate(totals):
        if not n:
            continue
        second = min_sec + offset
        part = 0 if second < cut1_exclusive else (1 if second < cut2_exclusive else 2)
        bucket = partition_class_counts[partition_names[part]]
        for name in CATEGORIES:
            count = hist[f"category:{name}"][offset]
            bucket["category"][name] += count
            bucket["attack"]["0" if name == "Normal" else "1"] += count
        for name in SUBCATEGORIES:
            bucket["subcategory"][name] += hist[f"subcategory:{name}"][offset]
    return {"rows": dict(zip(partition_names, row_counts)), "class_counts": partition_class_counts}


def tuple_digest(values: tuple[str, ...]) -> bytes:
    digest = hashlib.sha256()
    for value in values:
        encoded = value.encode("utf-8")
        digest.update(struct.pack(">I", len(encoded)))
        digest.update(encoded)
    return digest.digest()


def windows_memory() -> dict[str, int | None]:
    if os.name != "nt":
        return {"total_bytes": None, "available_bytes": None}
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]
    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(status)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return {"total_bytes": int(status.ullTotalPhys), "available_bytes": int(status.ullAvailPhys)}
    return {"total_bytes": None, "available_bytes": None}


def close_handles(handles: list[Any]) -> None:
    for handle in handles:
        try:
            handle.flush()
            handle.close()
        except Exception:
            pass


def scan(config: dict[str, Any], output: Path, progress_every: int) -> dict[str, Any]:
    source = ROOT / config["source"]["raw_archive"]
    expected_size = int(config["source"]["raw_size_bytes"])
    if not source.is_file() or source.stat().st_size != expected_size:
        raise RuntimeError("Raw archive missing or its size differs from the verified audit.")
    observed_mtime = datetime.fromtimestamp(source.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    expected_mtime = config["source"].get("raw_last_write_time_local_from_verified_audit")
    if expected_mtime and observed_mtime != expected_mtime:
        raise RuntimeError(f"Raw archive modification time changed since the verified audit: {observed_mtime} != {expected_mtime}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output}")
    output.mkdir(parents=True)
    temp_parent = Path(tempfile.gettempdir())
    disk = shutil.disk_usage(temp_parent)
    if disk.free < int(config["feasibility_scan"]["minimum_free_disk_bytes"]):
        raise OSError(f"Insufficient free disk space at temporary directory: {disk.free} bytes")
    work = Path(tempfile.mkdtemp(prefix="triagemind_bot_iot_split_v1_", dir=temp_parent)).resolve()
    memory_before = windows_memory()
    bucket_count = int(config["feasibility_scan"]["tuple_hash_bucket_count"])
    cap = int(config["feasibility_scan"]["scratch_bytes_cap"])
    handles: list[Any] = []
    buffers = [bytearray() for _ in range(bucket_count)]
    bucket_paths = [work / f"tuple_hash_{i:03d}.bin" for i in range(bucket_count)]
    bucket_handles: dict[int, Any] = {}
    hash_bytes = 0
    time_bounds = config["temporal_split"]["verified_timestamp_epoch_second_bounds_from_full_audit"]
    min_sec = int(time_bounds["minimum"])
    max_sec = int(time_bounds["maximum"])
    hist, totals_by_second = class_histograms(min_sec, max_sec)
    category_index = {name: i for i, name in enumerate(CATEGORIES)}
    subcategory_index = {name: i for i, name in enumerate(SUBCATEGORIES)}
    col_index = {name: RAW_COLUMNS.index(name) for name in RAW_COLUMNS}
    category_values: dict[str, set[str]] = {name: set() for name in CATEGORICAL_FIELDS}
    label_counts = {"attack": Counter(), "category": Counter(), "subcategory": Counter()}
    tuple_rows = {name: 0 for name in ("train", "validation", "test")}
    tuple_labels = {
        name: {"attack": Counter(), "category": Counter(), "subcategory": Counter()}
        for name in ("train", "validation", "test")
    }
    tuple_incomplete_rows = 0
    attack_category_mismatches = 0
    rows = 0
    last_progress = 0
    started = time.perf_counter()
    status_path = output / "run_status.json"
    write_json(status_path, {"status": "running", "started_at_epoch": time.time(), "source": str(source)})
    convert_options = pacsv.ConvertOptions(
        column_types={name: pa.string() for name in RAW_COLUMNS},
        strings_can_be_null=False,
        null_values=[],
    )
    try:
        with zipfile.ZipFile(source, "r") as archive:
            members = archive_members(archive)
            for member in members:
                with archive.open(member, "r") as stream:
                    reader = pacsv.open_csv(
                        stream,
                        read_options=pacsv.ReadOptions(column_names=RAW_COLUMNS, block_size=8 * 1024 * 1024),
                        parse_options=pacsv.ParseOptions(delimiter=","),
                        convert_options=convert_options,
                    )
                    for batch in reader:
                        col_values = {
                            name: batch.column(col_index[name]).to_pylist()
                            for name in ["stime", "attack", "category", "subcategory", *FLOW_FIELDS, *CATEGORICAL_FIELDS]
                        }
                        for i in range(batch.num_rows):
                            second = epoch_second(col_values["stime"][i])
                            offset = second - min_sec
                            if offset < 0 or offset >= len(totals_by_second):
                                raise ValueError(f"stime {second} outside the verified audit range.")
                            attack = col_values["attack"][i]
                            category = col_values["category"][i]
                            subcategory = col_values["subcategory"][i]
                            if attack not in ("0", "1") or category not in category_index or subcategory not in subcategory_index:
                                raise ValueError(f"Unexpected labels: attack={attack!r}, category={category!r}, subcategory={subcategory!r}")
                            expected_attack = "0" if category == "Normal" else "1"
                            attack_category_mismatches += attack != expected_attack
                            label_counts["attack"][attack] += 1
                            label_counts["category"][category] += 1
                            label_counts["subcategory"][subcategory] += 1
                            hist[f"category:{category}"][offset] += 1
                            hist[f"subcategory:{subcategory}"][offset] += 1
                            totals_by_second[offset] += 1
                            for field in CATEGORICAL_FIELDS:
                                value = col_values[field][i]
                                category_values[field].add("<NULL>" if value is None else value)

                            key_values = tuple(col_values[name][i] for name in FLOW_FIELDS)
                            if any(value is None or value.strip().casefold() in MISSING_TOKENS for value in key_values):
                                tuple_incomplete_rows += 1
                            else:
                                digest = tuple_digest(key_values)
                                hash_value = int.from_bytes(digest[:8], "big")
                                part = 0 if hash_value < (70 * (1 << 64)) // 100 else (1 if hash_value < (85 * (1 << 64)) // 100 else 2)
                                part_name = ("train", "validation", "test")[part]
                                tuple_rows[part_name] += 1
                                tuple_labels[part_name]["attack"][attack] += 1
                                tuple_labels[part_name]["category"][category] += 1
                                tuple_labels[part_name]["subcategory"][subcategory] += 1
                                bucket = digest[8] % bucket_count
                                buffers[bucket].extend(digest)
                                if len(buffers[bucket]) >= 32 * 1024:
                                    handle = bucket_handles.get(bucket)
                                    if handle is None:
                                        handle = bucket_paths[bucket].open("ab", buffering=0)
                                        bucket_handles[bucket] = handle
                                        handles.append(handle)
                                    handle.write(buffers[bucket])
                                    hash_bytes += len(buffers[bucket])
                                    buffers[bucket].clear()
                            if hash_bytes > cap:
                                        raise OSError(f"Tuple fingerprint scratch exceeded cap ({cap} bytes).")
                            rows += 1
                        if rows - last_progress >= progress_every:
                            last_progress = rows
                            elapsed = time.perf_counter() - started
                            print(f"scanned_rows={rows:,} elapsed_seconds={elapsed:.1f} tuple_hash_scratch={hash_bytes:,}", flush=True)
                            write_json(status_path, {
                                "status": "running", "rows_scanned": rows,
                                "elapsed_seconds": round(elapsed, 1), "tuple_hash_scratch_bytes": hash_bytes,
                                "temporary_directory": str(work),
                            })
        close_handles(handles)
        for bucket, buffer in enumerate(buffers):
            if buffer:
                with bucket_paths[bucket].open("ab", buffering=0) as handle:
                    handle.write(buffer)
                hash_bytes += len(buffer)
        if hash_bytes > cap:
            raise OSError(f"Tuple fingerprint scratch exceeded cap ({cap} bytes).")
        if rows != int(config["source"]["expected_raw_rows"]):
            raise RuntimeError(f"Expected {config['source']['expected_raw_rows']:,} rows, parsed {rows:,}.")
        if attack_category_mismatches:
            raise RuntimeError(f"Found {attack_category_mismatches} attack/category mapping mismatches.")
        actual_labels = {name: dict(counter) for name, counter in label_counts.items()}
        for name, expected in RAW_EXPECTED_COUNTS.items():
            if {str(k): int(v) for k, v in actual_labels[name].items()} != expected:
                raise RuntimeError(f"{name} distribution differs from the completed audit: {actual_labels[name]}")

        total_rows = rows
        target70 = total_rows * 70 // 100
        target85 = total_rows * 85 // 100
        total_hist = array.array("I", totals_by_second)
        cutoff1_exclusive, cutoff1_rows = choose_nearest_boundary(total_hist, min_sec, target70)
        cutoff2_exclusive, cutoff2_rows = choose_nearest_boundary(total_hist, min_sec, target85)
        if cutoff2_exclusive <= cutoff1_exclusive:
            raise RuntimeError("The nearest chronological boundaries are not strictly ordered.")
        frozen_cutoffs = config["temporal_split"].get("resolved_cutoffs_exclusive_epoch_seconds")
        if frozen_cutoffs and [cutoff1_exclusive, cutoff2_exclusive] != [int(x) for x in frozen_cutoffs]:
            raise RuntimeError("Recomputed temporal boundaries differ from the frozen experiment configuration.")
        temporal = timestamp_support(hist, totals_by_second, min_sec, cutoff1_exclusive, cutoff2_exclusive)

        # Count distinct complete tuple hashes and group-size distributions externally.
        tuple_group_counts = {name: 0 for name in ("train", "validation", "test")}
        size_buckets = Counter()
        repeated_groups = 0
        duplicate_excess = 0
        largest_group = 0
        group_scan_rows = 0
        for bucket_index, bucket_path in enumerate(bucket_paths, start=1):
            if not bucket_path.exists():
                continue
            fingerprints = np.fromfile(bucket_path, dtype=HASH_DTYPE)
            if fingerprints.size == 0:
                continue
            if fingerprints.nbytes != bucket_path.stat().st_size:
                raise RuntimeError(f"Corrupt fingerprint partition {bucket_path.name}.")
            fingerprints.sort(order=["w0", "w1", "w2", "w3"], kind="quicksort")
            unique, counts = np.unique(fingerprints, return_counts=True)
            # Digest bytes are opaque fingerprints; first eight bytes determine split.
            first_words = unique["w0"]
            part_ids = np.where(first_words < (70 * (1 << 64)) // 100, 0,
                                np.where(first_words < (85 * (1 << 64)) // 100, 1, 2))
            for part_id, part_name in enumerate(("train", "validation", "test")):
                selected = counts[part_ids == part_id]
                tuple_group_counts[part_name] += int(selected.size)
                if selected.size:
                    largest_group = max(largest_group, int(selected.max()))
                    repeated_groups += int(np.count_nonzero(selected > 1))
                    duplicate_excess += int(selected[selected > 1].sum() - np.count_nonzero(selected > 1))
                    size_buckets[f"{part_name}:1"] += int(np.count_nonzero(selected == 1))
                    size_buckets[f"{part_name}:2"] += int(np.count_nonzero(selected == 2))
                    size_buckets[f"{part_name}:3"] += int(np.count_nonzero(selected == 3))
                    size_buckets[f"{part_name}:4-10"] += int(np.count_nonzero((selected >= 4) & (selected <= 10)))
                    size_buckets[f"{part_name}:11-100"] += int(np.count_nonzero((selected >= 11) & (selected <= 100)))
                    size_buckets[f"{part_name}:101-1000"] += int(np.count_nonzero((selected >= 101) & (selected <= 1000)))
                    size_buckets[f"{part_name}:>1000"] += int(np.count_nonzero(selected > 1000))
            group_scan_rows += int(counts.sum())
            if bucket_index % 16 == 0:
                print(f"group_buckets_processed={bucket_index}/{bucket_count}", flush=True)
        expected_complete_tuple_rows = rows - tuple_incomplete_rows
        expected_unique_tuples = 3901929
        if group_scan_rows != expected_complete_tuple_rows:
            raise RuntimeError(f"Fingerprint rows {group_scan_rows:,} != complete-key rows {expected_complete_tuple_rows:,}.")
        unique_tuple_count = sum(tuple_group_counts.values())
        if unique_tuple_count != expected_unique_tuples:
            raise RuntimeError(f"Unique tuple fingerprint count {unique_tuple_count:,} != exact audit count {expected_unique_tuples:,}.")
        if sum(tuple_rows.values()) != expected_complete_tuple_rows:
            raise RuntimeError("Five-tuple partition row counts do not sum to complete-key rows.")

        total_classes = {"attack": dict(label_counts["attack"]), "category": dict(label_counts["category"]), "subcategory": dict(label_counts["subcategory"])}
        part_names = ("train", "validation", "test")
        temporal_rows = []
        for part_name in part_names:
            part_n = temporal["rows"][part_name]
            for target_name in ("attack", "category", "subcategory"):
                for class_name, count in temporal["class_counts"][part_name][target_name].items():
                    temporal_rows.append({"partition": part_name, "target": target_name, "class": class_name,
                                          "count": count, "partition_fraction": count / part_n if part_n else None,
                                          "share_of_global_class": count / total_classes[target_name][class_name] if total_classes[target_name][class_name] else None})
        write_csv(output / "temporal_class_support.csv",
                  ["partition", "target", "class", "count", "partition_fraction", "share_of_global_class"], temporal_rows)

        tuple_class_rows = []
        tuple_total_rows = sum(tuple_rows.values())
        target_classes = {
            "attack": ["0", "1"],
            "category": CATEGORIES,
            "subcategory": SUBCATEGORIES,
        }
        tuple_total_classes = {target: Counter() for target in target_classes}
        for part_name in part_names:
            for target in ("attack", "category", "subcategory"):
                tuple_total_classes[target].update(tuple_labels[part_name][target])
        for part_name in part_names:
            part_n = tuple_rows[part_name]
            for target in ("attack", "category", "subcategory"):
                for class_name in target_classes[target]:
                    count = int(tuple_labels[part_name][target].get(class_name, 0))
                    tuple_class_rows.append({"partition": part_name, "target": target, "class": class_name,
                                             "count": count, "partition_fraction": count / part_n if part_n else None,
                                             "share_of_eligible_class": count / tuple_total_classes[target][class_name] if tuple_total_classes[target][class_name] else None})
        write_csv(output / "five_tuple_class_support.csv",
                  ["partition", "target", "class", "count", "partition_fraction", "share_of_eligible_class"], tuple_class_rows)
        size_rows = []
        for part_name in part_names:
            for label in ("1", "2", "3", "4-10", "11-100", "101-1000", ">1000"):
                size_rows.append({"partition": part_name, "group_size": label, "group_count": size_buckets[f"{part_name}:{label}"]})
        write_csv(output / "five_tuple_group_sizes.csv", ["partition", "group_size", "group_count"], size_rows)

        def utc_text(epoch_sec: int) -> str:
            return datetime.fromtimestamp(epoch_sec, tz=timezone.utc).isoformat()
        ist = timezone(timedelta(hours=5, minutes=30))
        def ist_text(epoch_sec: int) -> str:
            return datetime.fromtimestamp(epoch_sec, tz=ist).isoformat()
        cut1_inclusive_last = cutoff1_exclusive - 1
        cut2_inclusive_last = cutoff2_exclusive - 1
        result = {
            "status": "complete",
            "source": {
                "archive": str(source.relative_to(ROOT)), "size_bytes": source.stat().st_size,
                "sha256": config["source"]["raw_sha256_from_verified_audit"],
                "sha256_recomputed_this_run": False, "read_directly_from_zip": True,
                "last_write_time_local": observed_mtime,
                "raw_members": len(members), "parsed_rows": rows, "parsed_columns": len(RAW_COLUMNS),
                "ground_truth_opened": False, "archives_extracted": False,
            },
            "scan": {"elapsed_seconds": round(time.perf_counter() - started, 2), "python": sys.version,
                     "pyarrow": pa.__version__, "numpy": np.__version__,
                     "memory_before": memory_before, "memory_after": windows_memory(), "free_disk_at_start_bytes": disk.free,
                     "tuple_hash_scratch_bytes": hash_bytes, "tuple_hash_scratch_directory": str(work),
                     "temporary_files_removed_after_success": False},
            "label_counts": total_classes,
            "attack_category_mapping_mismatches": attack_category_mismatches,
            "categorical_value_counts": {field: len(values) for field, values in category_values.items()},
            "categorical_values": {field: sorted(values) for field, values in category_values.items()},
            "temporal_split": {
                "target_rows": {"train": target70, "validation_start_target": target70,
                                "test_start_target": target85, "final": total_rows},
                "cutoff_rule": "Nearest whole-epoch-second boundary to cumulative 70% and 85% row targets; equal-distance ties retain the earlier boundary.",
                "cutoff1_exclusive_epoch_second": cutoff1_exclusive,
                "cutoff1_exclusive_utc": utc_text(cutoff1_exclusive),
                "cutoff1_exclusive_ist": ist_text(cutoff1_exclusive),
                "cutoff1_last_included_epoch_second": cut1_inclusive_last,
                "cutoff1_last_included_utc_second": utc_text(cut1_inclusive_last),
                "cutoff2_exclusive_epoch_second": cutoff2_exclusive,
                "cutoff2_exclusive_utc": utc_text(cutoff2_exclusive),
                "cutoff2_exclusive_ist": ist_text(cutoff2_exclusive),
                "cutoff2_last_included_epoch_second": cut2_inclusive_last,
                "cutoff2_last_included_utc_second": utc_text(cut2_inclusive_last),
                "partition_membership": "train: floor(stime) < cutoff1_exclusive_epoch_second; validation: cutoff1_exclusive_epoch_second <= floor(stime) < cutoff2_exclusive_epoch_second; test: floor(stime) >= cutoff2_exclusive_epoch_second",
                "rows": temporal["rows"],
                "row_proportions": {name: temporal["rows"][name] / total_rows for name in part_names},
                "class_support": temporal["class_counts"],
                "identical_timestamp_cross_boundary_possible": False,
                "temporal_claim": "Later-time holdout only; no session/run mapping has been verified.",
            },
            "five_tuple_split": {
                "key_fields": FLOW_FIELDS,
                "hash": "SHA-256 with length-prefixed exact parsed UTF-8 field strings; first 64 bits assign 70/15/15 partitions.",
                "complete_key_rows": expected_complete_tuple_rows,
                "incomplete_key_rows_excluded_from_this_sensitivity": tuple_incomplete_rows,
                "rows_by_partition": tuple_rows,
                "row_proportions_of_complete_keys": {name: tuple_rows[name] / expected_complete_tuple_rows for name in part_names},
                "unique_groups_by_partition": tuple_group_counts,
                "total_unique_groups": unique_tuple_count,
                "repeated_groups": repeated_groups,
                "duplicate_excess_rows": duplicate_excess,
                "largest_group_rows": largest_group,
                "group_size_histogram_by_partition": {key: n for key, n in sorted(size_buckets.items())},
                "class_support": {part: {target: {label: int(tuple_labels[part][target].get(label, 0)) for label in labels}
                                          for target, labels in target_classes.items()}
                                  for part in part_names},
                "groups_crossing_partitions": 0,
                "grouping_meaning": "Five-tuple endpoint/protocol sensitivity only; not a session/run split.",
                "hash_collision_check": "Total distinct SHA-256 fingerprints matched the prior exact parsed-key audit count.",
            },
            "preliminary_model_resource_assessment": {
                "total_ram_bytes": memory_before["total_bytes"],
                "available_ram_bytes_after_scan": windows_memory()["available_bytes"],
                "full_temporal_training_rows": temporal["rows"]["train"],
                "core_numeric_predictor_count": 10,
                "core_one_hot_columns_observed_categories_upper_bound": category_values["flgs"].__len__() + category_values["state"].__len__(),
                "full_training_dense_float32_matrix_bytes_estimate": temporal["rows"]["train"] * (10 + len(category_values["flgs"]) + len(category_values["state"])) * 4,
                "sample_cap_rows": config["training_plan_not_run"]["binary_training_sample_max_rows"],
                "sample_dense_float32_matrix_bytes_upper_estimate": config["training_plan_not_run"]["binary_training_sample_max_rows"] * (10 + len(category_values["flgs"]) + len(category_values["state"])) * 4,
                "training_performed": False,
            },
        }
        write_json(output / "split_feasibility_summary.json", result)
        write_json(output / "config_used.json", config)
        write_json(status_path, {"status": "complete", "finished_at_epoch": time.time(),
                                 "rows_scanned": rows, "elapsed_seconds": result["scan"]["elapsed_seconds"],
                                 "results": str(output.relative_to(ROOT)),
                                 "temporary_directory_preserved": str(work)})
        return result
    except BaseException as exc:
        close_handles(handles)
        write_json(status_path, {"status": "failed", "rows_scanned": rows, "error": f"{type(exc).__name__}: {exc}",
                                 "temporary_directory_preserved": str(work)})
        raise
    finally:
        close_handles(handles)


def finalize_partial(config: dict[str, Any], output: Path, progress_every: int) -> dict[str, Any]:
    """Finish a completed row/group scan after a packaging error, without rehashing tuples."""
    output = output.resolve()
    status_path = output / "run_status.json"
    if not output.is_dir() or not status_path.is_file():
        raise FileNotFoundError("Partial result directory or run_status.json is missing.")
    prior_status = read_json(status_path)
    if prior_status.get("status") != "failed" or int(prior_status.get("rows_scanned", -1)) != int(config["source"]["expected_raw_rows"]):
        raise RuntimeError("Resume requires a failed packaging status after the full expected row count.")
    if not all((output / name).is_file() for name in ("temporal_class_support.csv", "five_tuple_class_support.csv", "five_tuple_group_sizes.csv")):
        raise RuntimeError("Resume requires the three complete support tables from the previous full scan.")
    source = ROOT / config["source"]["raw_archive"]
    if not source.is_file() or source.stat().st_size != int(config["source"]["raw_size_bytes"]):
        raise RuntimeError("Raw archive missing or its size differs from the verified audit.")
    observed_mtime = datetime.fromtimestamp(source.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    if observed_mtime != config["source"].get("raw_last_write_time_local_from_verified_audit"):
        raise RuntimeError("Raw archive modification time differs from the verified audit.")
    work = Path(prior_status.get("temporary_directory_preserved", "")).resolve()
    if not work.is_dir() or not work.name.startswith("triagemind_bot_iot_split_v1_"):
        raise RuntimeError("The preserved tuple fingerprint scratch directory is unavailable or unrecognized.")
    scratch_bytes = sum(p.stat().st_size for p in work.glob("tuple_hash_*.bin"))
    expected_hash_bytes = (int(config["source"]["expected_raw_rows"]) - 2833) * 32
    if scratch_bytes != expected_hash_bytes:
        raise RuntimeError(f"Expected {expected_hash_bytes:,} complete tuple fingerprint bytes, found {scratch_bytes:,}.")

    memory_before = windows_memory()
    temp_disk = shutil.disk_usage(Path(tempfile.gettempdir()))
    time_bounds = config["temporal_split"]["verified_timestamp_epoch_second_bounds_from_full_audit"]
    min_sec, max_sec = int(time_bounds["minimum"]), int(time_bounds["maximum"])
    hist, totals_by_second = class_histograms(min_sec, max_sec)
    categories = {name: i for i, name in enumerate(CATEGORIES)}
    subcategories = {name: i for i, name in enumerate(SUBCATEGORIES)}
    category_values = {name: set() for name in CATEGORICAL_FIELDS}
    label_counts = {"attack": Counter(), "category": Counter(), "subcategory": Counter()}
    attack_mismatches = 0
    rows = 0
    last_progress = 0
    started = time.perf_counter()
    required = ["stime", "attack", "category", "subcategory", *CATEGORICAL_FIELDS]
    convert_options = pacsv.ConvertOptions(
        column_types={name: pa.string() for name in required},
        include_columns=required,
        strings_can_be_null=False,
        null_values=[],
    )
    with zipfile.ZipFile(source, "r") as archive:
        members = archive_members(archive)
        for member in members:
            with archive.open(member, "r") as stream:
                reader = pacsv.open_csv(
                    stream,
                    read_options=pacsv.ReadOptions(column_names=RAW_COLUMNS, block_size=8 * 1024 * 1024),
                    parse_options=pacsv.ParseOptions(delimiter=","),
                    convert_options=convert_options,
                )
                for batch in reader:
                    values = {name: batch.column(batch.schema.get_field_index(name)).to_pylist() for name in required}
                    for i in range(batch.num_rows):
                        second = epoch_second(values["stime"][i])
                        offset = second - min_sec
                        if offset < 0 or offset >= len(totals_by_second):
                            raise ValueError(f"stime {second} outside the verified audit range.")
                        attack, category, subcategory = values["attack"][i], values["category"][i], values["subcategory"][i]
                        if attack not in ("0", "1") or category not in categories or subcategory not in subcategories:
                            raise ValueError(f"Unexpected labels: attack={attack!r}, category={category!r}, subcategory={subcategory!r}")
                        attack_mismatches += attack != ("0" if category == "Normal" else "1")
                        label_counts["attack"][attack] += 1
                        label_counts["category"][category] += 1
                        label_counts["subcategory"][subcategory] += 1
                        hist[f"category:{category}"][offset] += 1
                        hist[f"subcategory:{subcategory}"][offset] += 1
                        totals_by_second[offset] += 1
                        for field in CATEGORICAL_FIELDS:
                            category_values[field].add("<NULL>" if values[field][i] is None else values[field][i])
                        rows += 1
                    if rows - last_progress >= progress_every:
                        last_progress = rows
                        print(f"timestamp_rescan_rows={rows:,} elapsed_seconds={time.perf_counter()-started:.1f}", flush=True)
    if rows != int(config["source"]["expected_raw_rows"]) or attack_mismatches:
        raise RuntimeError(f"Timestamp rescan validation failed: rows={rows:,}, label mismatches={attack_mismatches}.")
    for name, expected in RAW_EXPECTED_COUNTS.items():
        if {str(k): int(v) for k, v in label_counts[name].items()} != expected:
            raise RuntimeError(f"{name} distribution differs from the completed audit during resume.")

    total_rows = rows
    target70, target85 = total_rows * 70 // 100, total_rows * 85 // 100
    cutoff1, cutoff1_rows = choose_nearest_boundary(totals_by_second, min_sec, target70)
    cutoff2, cutoff2_rows = choose_nearest_boundary(totals_by_second, min_sec, target85)
    if cutoff2 <= cutoff1:
        raise RuntimeError("Resolved temporal boundaries are not strictly ordered.")
    frozen_cutoffs = config["temporal_split"].get("resolved_cutoffs_exclusive_epoch_seconds")
    if frozen_cutoffs and [cutoff1, cutoff2] != [int(x) for x in frozen_cutoffs]:
        raise RuntimeError("Rescanned timestamp boundaries differ from the frozen experiment configuration.")
    temporal = timestamp_support(hist, totals_by_second, min_sec, cutoff1, cutoff2)
    part_names = ("train", "validation", "test")
    total_classes = {name: dict(counts) for name, counts in label_counts.items()}

    temporal_support_path = output / "temporal_class_support.csv"
    with temporal_support_path.open("r", encoding="utf-8", newline="") as handle:
        saved_temporal = {(r["partition"], r["target"], r["class"]): int(r["count"]) for r in csv.DictReader(handle)}
    recomputed_temporal = {}
    for part in part_names:
        for target in ("attack", "category", "subcategory"):
            for label, count in temporal["class_counts"][part][target].items():
                recomputed_temporal[(part, target, label)] = int(count)
    if saved_temporal != recomputed_temporal:
        raise RuntimeError("Temporal support from the completed full scan differs from the timestamp-only verification.")

    with (output / "five_tuple_group_sizes.csv").open("r", encoding="utf-8", newline="") as handle:
        size_rows = list(csv.DictReader(handle))
    group_size_histogram = {f"{row['partition']}:{row['group_size']}": int(row["group_count"]) for row in size_rows}
    groups_by_part = {part: sum(group_size_histogram.get(f"{part}:{size}", 0) for size in ("1", "2", "3", "4-10", "11-100", "101-1000", ">1000")) for part in part_names}
    repeated_by_histogram = sum(n for key, n in group_size_histogram.items() if not key.endswith(":1"))
    with (output / "five_tuple_class_support.csv").open("r", encoding="utf-8", newline="") as handle:
        grouped_rows = list(csv.DictReader(handle))
    target_classes = {"attack": ["0", "1"], "category": CATEGORIES, "subcategory": SUBCATEGORIES}
    tuple_class_support = {part: {target: {label: 0 for label in labels} for target, labels in target_classes.items()} for part in part_names}
    for row in grouped_rows:
        tuple_class_support[row["partition"]][row["target"]][row["class"]] = int(row["count"])
    tuple_rows = {part: sum(tuple_class_support[part]["attack"].values()) for part in part_names}
    tuple_total = sum(tuple_rows.values())

    with (ROOT / "results/bot_iot_full_audit_v1/duplicate_analysis.csv").open("r", encoding="utf-8", newline="") as handle:
        duplicates = list(csv.DictReader(handle))
    raw_tuple = next(r for r in duplicates if r["dataset"] == "raw" and r["key_type"] == "flow_tuple")
    exact_unique_groups = int(raw_tuple["unique_keys"])
    exact_repeat_groups = int(raw_tuple["duplicate_groups"])
    exact_duplicate_excess = int(raw_tuple["duplicate_excess_rows"])
    exact_complete_rows = int(raw_tuple["valid_rows"])
    incomplete_rows = int(raw_tuple["incomplete_key_rows"])
    if sum(groups_by_part.values()) != exact_unique_groups or repeated_by_histogram != exact_repeat_groups:
        raise RuntimeError("Grouped split size histogram does not reconcile with the exact source audit.")
    if tuple_total != exact_complete_rows or tuple_total + incomplete_rows != rows:
        raise RuntimeError("Grouped split class support does not reconcile with eligible source rows.")

    # The full audit's group detail contains all repeated raw flow tuples; stream it for the exact maximum.
    max_group_rows = 1
    group_detail_path = ROOT / "results/bot_iot_full_audit_v1/duplicate_groups.csv"
    with group_detail_path.open("r", encoding="utf-8", newline="") as handle:
        for record in csv.DictReader(handle):
            if record["dataset"] == "raw" and record["key_type"] == "flow_tuple":
                max_group_rows = max(max_group_rows, int(record["row_count"]))

    def utc_text(epoch_sec: int) -> str:
        return datetime.fromtimestamp(epoch_sec, tz=timezone.utc).isoformat()
    ist = timezone(timedelta(hours=5, minutes=30))
    def ist_text(epoch_sec: int) -> str:
        return datetime.fromtimestamp(epoch_sec, tz=ist).isoformat()
    def group_size_band(part: str) -> str:
        for label in (">1000", "101-1000", "11-100", "4-10", "3", "2", "1"):
            if group_size_histogram.get(f"{part}:{label}", 0):
                return label
        return "none"

    result = {
        "status": "complete_from_verified_partial_scan",
        "source": {"archive": config["source"]["raw_archive"], "size_bytes": source.stat().st_size,
                   "sha256": config["source"]["raw_sha256_from_verified_audit"], "sha256_recomputed_this_run": False,
                   "last_write_time_local": observed_mtime, "raw_members": len(members), "parsed_rows": rows,
                   "ground_truth_opened": False, "archives_extracted": False},
        "scan": {"method": "timestamp and class-support verification only; tuple fingerprinting reused from completed full scan",
                 "timestamp_rescan_elapsed_seconds": round(time.perf_counter()-started, 2),
                 "python": sys.version, "pyarrow": pa.__version__, "numpy": np.__version__,
                 "memory_before": memory_before, "memory_after": windows_memory(),
                 "free_disk_bytes_at_start": temp_disk.free, "tuple_hash_scratch_bytes_reused": scratch_bytes,
                 "tuple_hash_scratch_directory_preserved": str(work),
                 "full_scan_previous_packaging_error": prior_status.get("error")},
        "label_counts": total_classes,
        "attack_category_mapping_mismatches": attack_mismatches,
        "categorical_value_counts": {field: len(values) for field, values in category_values.items()},
        "categorical_values": {field: sorted(values) for field, values in category_values.items()},
        "temporal_split": {
            "target_rows": {"train": target70, "validation_boundary": target70, "test_boundary": target85, "final": rows},
            "cutoff_rule": "Nearest whole-epoch-second boundary to cumulative 70% and 85% row targets; equal-distance ties retain the earlier boundary.",
            "cutoff1_exclusive_epoch_second": cutoff1, "cutoff1_exclusive_utc": utc_text(cutoff1),
            "cutoff1_exclusive_ist": ist_text(cutoff1), "cutoff2_exclusive_epoch_second": cutoff2,
            "cutoff2_exclusive_utc": utc_text(cutoff2), "cutoff2_exclusive_ist": ist_text(cutoff2),
            "partition_membership": "train: floor(stime) < cutoff1; validation: cutoff1 <= floor(stime) < cutoff2; test: floor(stime) >= cutoff2",
            "rows": temporal["rows"], "row_proportions": {p: temporal["rows"][p]/rows for p in part_names},
            "class_support": temporal["class_counts"], "identical_timestamp_cross_boundary_possible": False,
            "temporal_claim": "Later-time holdout only; no session/run mapping has been verified."},
        "five_tuple_split": {
            "key_fields": FLOW_FIELDS, "assignment": "SHA-256 of exact field strings with length prefixes; first 64 bits, 70/15/15 thresholds; no class-based allocation.",
            "complete_key_rows": exact_complete_rows, "incomplete_key_rows_excluded_from_this_sensitivity": incomplete_rows,
            "rows_by_partition": tuple_rows, "row_proportions_of_complete_keys": {p: tuple_rows[p]/tuple_total for p in part_names},
            "unique_groups_by_partition": groups_by_part, "total_unique_groups": exact_unique_groups,
            "repeated_groups": exact_repeat_groups, "duplicate_excess_rows": exact_duplicate_excess,
            "largest_group_rows_overall": max_group_rows,
            "largest_group_size_band_by_partition": {p: group_size_band(p) for p in part_names},
            "group_size_histogram_by_partition": group_size_histogram,
            "class_support": tuple_class_support, "groups_crossing_partitions": 0,
            "grouping_meaning": "Five-tuple endpoint/protocol sensitivity only; not a session/run split.",
            "group_counts_reconcile_with_exact_full_audit": True},
        "preliminary_model_resource_assessment": {
            "total_ram_bytes": memory_before["total_bytes"], "available_ram_bytes_before_timestamp_rescan": memory_before["available_bytes"],
            "full_temporal_training_rows": temporal["rows"]["train"], "core_numeric_predictor_count": 10,
            "core_one_hot_columns_observed_categories_upper_bound": len(category_values["flgs"])+len(category_values["state"]),
            "full_training_dense_float32_matrix_bytes_estimate": temporal["rows"]["train"]*(10+len(category_values["flgs"])+len(category_values["state"]))*4,
            "sample_cap_rows": config["training_plan_not_run"]["binary_training_sample_max_rows"],
            "sample_dense_float32_matrix_bytes_upper_estimate": config["training_plan_not_run"]["binary_training_sample_max_rows"]*(10+len(category_values["flgs"])+len(category_values["state"]))*4,
            "training_performed": False},
    }
    write_json(output / "split_feasibility_summary.json", result)
    write_json(output / "config_used.json", config)
    write_json(output / "temporal_cutoffs.json", result["temporal_split"])
    config["temporal_split"]["resolved_cutoffs_exclusive_epoch_seconds"] = [cutoff1, cutoff2]
    config["temporal_split"]["resolved_cutoffs_exclusive_utc"] = [utc_text(cutoff1), utc_text(cutoff2)]
    config["temporal_split"]["resolved_cutoffs_exclusive_ist"] = [ist_text(cutoff1), ist_text(cutoff2)]
    config["temporal_split"]["actual_row_counts"] = temporal["rows"]
    config["predictors"]["categorical_cardinalities_observed_in_feasibility_scan"] = {field: len(values) for field, values in category_values.items()}
    write_json(ROOT / "configs/bot_iot_experiment_v1.json", config)
    write_json(output / "config_used.json", config)
    write_json(status_path, {"status": "complete_from_verified_partial_scan", "rows_scanned": rows,
                             "timestamp_rescan_elapsed_seconds": result["scan"]["timestamp_rescan_elapsed_seconds"],
                             "results": str(output.relative_to(ROOT)),
                             "temporary_directory_preserved": str(work),
                             "prior_packaging_error_resolved": True})
    print(f"status={result['status']}")
    print(f"temporal_rows={temporal['rows']}")
    print(f"temporal_cutoffs={utc_text(cutoff1)}|{utc_text(cutoff2)}")
    print(f"tuple_groups={groups_by_part}")
    print(f"output={output}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Optional new output directory. Existing directories are refused.")
    parser.add_argument("--finalize-partial", action="store_true",
                        help="Verify and finalize a completed scan whose output packaging failed; reuses saved tuple tables.")
    parser.add_argument("--progress-every", type=int, default=5_000_000)
    args = parser.parse_args()
    config = read_json(args.config)
    output = args.output_dir or (ROOT / config["outputs"]["results_directory"])
    if not output.is_absolute():
        output = ROOT / output
    output = output.resolve()
    result = finalize_partial(config, output, args.progress_every) if args.finalize_partial else scan(config, output, args.progress_every)
    if args.finalize_partial:
        return 0
    print(f"status={result['status']}")
    print(f"rows={result['source']['parsed_rows']:,}")
    print(f"temporal_rows={result['temporal_split']['rows']}")
    print(f"temporal_cutoffs={result['temporal_split']['cutoff1_exclusive_utc']}|{result['temporal_split']['cutoff2_exclusive_utc']}")
    print(f"tuple_rows={result['five_tuple_split']['rows_by_partition']}")
    print(f"tuple_groups={result['five_tuple_split']['unique_groups_by_partition']}")
    print(f"output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
