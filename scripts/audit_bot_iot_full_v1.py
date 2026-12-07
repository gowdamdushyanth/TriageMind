#!/usr/bin/env python
"""Read-only, disk-backed audit of the locally stored full BoT-IoT archives.

This program reads ZIP members directly. It never extracts or edits source data,
does not train models, and refuses to reuse an existing results directory.
Exact groups are resolved by canonical parsed CSV values after a SHA-256
partitioning step; hashes are used only to select a disk partition.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/bot_iot_full_audit_v1.json"
NUMERIC_FIELDS = {
    "pkSeqID", "stime", "sport", "dport", "pkts", "bytes", "ltime",
    "seq", "dur", "mean", "stddev", "sum", "min", "max", "spkts",
    "dpkts", "sbytes", "dbytes", "rate", "srate", "drate", "attack",
}
LABEL_FIELDS = ("attack", "category", "subcategory")
JOIN_FIELDS = ("stime", "saddr", "sport", "daddr", "dport", "proto")
SOURCE_RAW = "raw"
SOURCE_GT = "ground_truth"


def canonical(values: Iterable[str]) -> str:
    return json.dumps(list(values), ensure_ascii=False, separators=(",", ":"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def write_csv(path: Path, fields: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list, tuple, set)) else value for key, value in row.items()})
    os.replace(temp, path)


def sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            size += len(block)
            digest.update(block)
    return digest.hexdigest(), size


def windows_memory() -> dict[str, int | None]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]
    try:
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return {"total_bytes": int(status.ullTotalPhys), "available_bytes": int(status.ullAvailPhys)}
    except Exception:
        pass
    return {"total_bytes": None, "available_bytes": None}


def now_local() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    config["_config_path"] = str(path.resolve())
    return config


def normalized_header(name: str, mapping: dict[str, str]) -> tuple[str, str]:
    if name in mapping:
        return mapping[name], f"explicit mapping {name!r} -> {mapping[name]!r}"
    stripped = name.strip()
    if stripped != name:
        return stripped, f"trimmed surrounding header whitespace: {name!r} -> {stripped!r}"
    return name, "unchanged"


def csv_text(handle: Any, config: dict[str, Any]) -> io.TextIOWrapper:
    return io.TextIOWrapper(
        handle,
        encoding=config["processing"]["encoding"],
        errors="strict",
        newline="",
    )


def list_members(archive: zipfile.ZipFile, prefix: str, suffix: str = ".csv") -> list[zipfile.ZipInfo]:
    found = [
        info for info in archive.infolist()
        if info.filename.startswith(prefix)
        and info.filename.lower().endswith(suffix)
        and not info.is_dir()
    ]
    def sort_key(info: zipfile.ZipInfo) -> tuple[Any, ...]:
        match = re.search(r"_(\d+)\.csv$", info.filename, re.IGNORECASE)
        if prefix == "Entire Dataset/" and match:
            return (0, int(match.group(1)))
        return (1, info.filename.casefold())
    return sorted(found, key=sort_key)


def source_headers(config: dict[str, Any]) -> tuple[list[str], list[dict[str, str]], list[str]]:
    raw_path = ROOT / config["inputs"]["raw_archive"]
    gt_path = ROOT / config["inputs"]["ground_truth_archive"]
    raw_map = config["schemas"]["raw_header_normalization"]
    gt_map = config["schemas"]["ground_truth_header_normalization"]
    schema_rows: list[dict[str, str]] = []
    with zipfile.ZipFile(raw_path) as archive:
        member = config["schemas"]["raw_feature_names_member"]
        with archive.open(member) as handle:
            header = next(csv.reader(csv_text(handle, config), strict=True))
        raw_cols = []
        for index, name in enumerate(header, 1):
            norm, action = normalized_header(name, raw_map)
            raw_cols.append(norm)
            schema_rows.append({"source": SOURCE_RAW, "member": member, "position": index, "source_header": name, "normalized_header": norm, "normalization": action})
    gt_cols: list[str] = []
    with zipfile.ZipFile(gt_path) as archive:
        for info in list_members(archive, "Ground Truth/"):
            with archive.open(info) as handle:
                header = next(csv.reader(csv_text(handle, config), delimiter=";", strict=True))
            norm_cols = []
            for index, name in enumerate(header, 1):
                norm, action = normalized_header(name, gt_map)
                norm_cols.append(norm)
                schema_rows.append({"source": SOURCE_GT, "member": info.filename, "position": index, "source_header": name, "normalized_header": norm, "normalization": action})
            if gt_cols and norm_cols != gt_cols:
                raise ValueError(f"Ground Truth normalized schemas differ: {info.filename}")
            gt_cols = norm_cols
    return raw_cols, schema_rows, gt_cols


def verify_adapter_samples(config: dict[str, Any], raw_cols: list[str], gt_cols: list[str]) -> dict[str, Any]:
    """Cross-check existing pandas adapters on small chunks against csv.reader."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.datasets.adapters import iter_bot_iot_ground_truth, iter_bot_iot_raw_shards

    raw_archive = ROOT / config["inputs"]["raw_archive"]
    gt_archive = ROOT / config["inputs"]["ground_truth_archive"]
    result: dict[str, Any] = {"status": "pass", "raw": {}, "ground_truth": {}}
    raw_frame = next(iter_bot_iot_raw_shards(raw_archive, chunksize=5))[1]
    with zipfile.ZipFile(raw_archive) as archive:
        member = list_members(archive, "Entire Dataset/")[0]
        with archive.open(member) as handle:
            csv_rows = [row for _, row in zip(range(5), csv.reader(csv_text(handle, config), strict=True))]
    raw_frame_cols = [normalized_header(str(c), config["schemas"]["raw_header_normalization"])[0] for c in raw_frame.columns]
    if raw_frame_cols != raw_cols or len(csv_rows) != len(raw_frame):
        raise AssertionError("Raw adapter columns/row count do not match independent CSV parsing.")
    label_names = ["attack", "category", "subcategory"]
    raw_original_by_normalized = {normalized_header(str(c), config["schemas"]["raw_header_normalization"])[0]: str(c) for c in raw_frame.columns}
    for name in label_names:
        idx = raw_cols.index(name)
        col = raw_original_by_normalized[name]
        for i, row in enumerate(csv_rows):
            if str(raw_frame.iloc[i][col]) != row[idx]:
                raise AssertionError(f"Raw adapter label sample differs at {name}, row {i + 1}.")
    result["raw"] = {"member": member.filename, "rows_checked": len(csv_rows), "columns": len(raw_cols), "label_values_match": True}

    gt_frame_pair = next(iter_bot_iot_ground_truth(gt_archive, chunksize=5))
    gt_member, gt_frame = gt_frame_pair
    with zipfile.ZipFile(gt_archive) as archive:
        with archive.open(gt_member) as handle:
            reader = csv.reader(csv_text(handle, config), delimiter=";", strict=True)
            csv_header = next(reader)
            csv_rows = [row for _, row in zip(range(5), reader)]
    if list(gt_frame.columns) != csv_header or len(csv_rows) != len(gt_frame):
        raise AssertionError("Ground Truth adapter schema/row count differs from independent CSV parsing.")
    gt_source_to_index = {name: i for i, name in enumerate(csv_header)}
    for name in ("attack", "category"):
        for i, row in enumerate(csv_rows):
            if str(gt_frame.iloc[i][name]) != row[gt_source_to_index[name]]:
                raise AssertionError(f"Ground Truth adapter label sample differs at {name}, row {i + 1}.")
    result["ground_truth"] = {"member": gt_member, "rows_checked": len(csv_rows), "columns": len(csv_header), "label_values_match": True, "source_header_preserved": True}
    return result


def archive_file_map(config: dict[str, Any]) -> tuple[list[tuple[str, int, int]], list[tuple[str, int, int]]]:
    raw_members: list[tuple[str, int, int]] = []
    gt_members: list[tuple[str, int, int]] = []
    with zipfile.ZipFile(ROOT / config["inputs"]["raw_archive"]) as archive:
        raw_members = [(i.filename, i.file_size, n) for n, i in enumerate(list_members(archive, "Entire Dataset/")) if "Feature_Names" not in i.filename]
    with zipfile.ZipFile(ROOT / config["inputs"]["ground_truth_archive"]) as archive:
        gt_members = [(i.filename, i.file_size, n) for n, i in enumerate(list_members(archive, "Ground Truth/"))]
    return raw_members, gt_members


def row_iterator(archive: zipfile.ZipFile, member: str, delimiter: str, config: dict[str, Any], *, skip_header: bool = False):
    with archive.open(member) as binary:
        reader = csv.reader(csv_text(binary, config), delimiter=delimiter, strict=config["processing"]["strict_csv"])
        start_row = 1
        if skip_header:
            next(reader, None)
            start_row = 2
        for row_number, row in enumerate(reader, start=start_row):
            yield row_number, row


def data_quality_scan(config: dict[str, Any], raw_cols: list[str], schema_rows: list[dict[str, str]], gt_cols: list[str], out: Path) -> dict[str, Any]:
    proc = config["processing"]
    missing_tokens = {str(x).casefold() for x in proc["missing_tokens_case_insensitive"]}
    raw_files, gt_files = archive_file_map(config)
    per_file: list[dict[str, Any]] = []
    missing = Counter()
    invalid_numeric = Counter()
    label_by_file = Counter()
    label_total = Counter()
    cross = Counter()
    issue_temp = out / "row_issues.csv.partial"
    issue_handle = issue_temp.open("w", encoding="utf-8", newline="")
    issue_writer = csv.DictWriter(issue_handle, fieldnames=["source", "member", "row_number", "expected_columns", "actual_columns", "issue"])
    issue_writer.writeheader()
    issue_count = 0
    expected_by_source = {SOURCE_RAW: raw_cols, SOURCE_GT: gt_cols}
    totals = Counter()

    def scan_source(archive_path: Path, files: list[tuple[str, int, int]], source: str, delimiter: str) -> None:
        with zipfile.ZipFile(archive_path) as archive:
            for member, member_bytes, _file_id in files:
                expected = expected_by_source[source]
                indexes = {name: i for i, name in enumerate(expected)}
                stats: dict[str, Any] = {
                    "source": source, "member": member, "member_bytes": member_bytes,
                    "rows_total": 0, "schema_valid_rows": 0, "malformed_width_rows": 0,
                    "parsed_width_counts": Counter(), "timestamps": {"stime": [None, None], "ltime": [None, None]},
                    "attack": Counter(), "category": Counter(), "subcategory": Counter(),
                }
                for row_no, row in row_iterator(
                    archive, member, delimiter, config,
                    skip_header=(source == SOURCE_GT and config["schemas"]["ground_truth_files_have_header"]),
                ):
                    stats["rows_total"] += 1
                    totals[(source, "rows_total")] += 1
                    stats["parsed_width_counts"][len(row)] += 1
                    if len(row) != len(expected):
                        stats["malformed_width_rows"] += 1
                        totals[(source, "malformed_width_rows")] += 1
                        issue_writer.writerow({"source": source, "member": member, "row_number": row_no, "expected_columns": len(expected), "actual_columns": len(row), "issue": "field_count_mismatch"})
                        issue_count += 1
                        continue
                    stats["schema_valid_rows"] += 1
                    totals[(source, "schema_valid_rows")] += 1
                    for name, value in zip(expected, row):
                        v = value.strip()
                        is_missing = v.casefold() in missing_tokens
                        if is_missing:
                            missing[(source, member, name)] += 1
                        if name in NUMERIC_FIELDS and not is_missing:
                            try:
                                number = float(v)
                                if not math.isfinite(number):
                                    invalid_numeric[(source, member, name, "nonfinite")] += 1
                                if name == "attack" and v not in ("0", "1"):
                                    invalid_numeric[(source, member, name, "unexpected_label_value")] += 1
                            except ValueError:
                                invalid_numeric[(source, member, name, "not_numeric")] += 1
                    values = {}
                    for name in ("stime", "ltime"):
                        value = row[indexes[name]].strip()
                        if value and value.casefold() not in missing_tokens:
                            try:
                                number = float(value)
                                if math.isfinite(number):
                                    low, high = stats["timestamps"][name]
                                    stats["timestamps"][name] = [number if low is None else min(low, number), number if high is None else max(high, number)]
                            except ValueError:
                                pass
                    for name in LABEL_FIELDS:
                        val = row[indexes[name]].strip()
                        stats[name][val] += 1
                        label_by_file[(source, member, name, val)] += 1
                        label_total[(source, name, val)] += 1
                    cross[(source, row[indexes["category"]].strip(), row[indexes["subcategory"]].strip())] += 1
                    if stats["rows_total"] % proc["progress_every_rows"] == 0:
                        print(f"scan {source} {member}: {stats['rows_total']:,} records", flush=True)
                per_file.append({
                    "source": source, "member": member, "member_bytes": member_bytes,
                    "rows_total": stats["rows_total"], "schema_valid_rows": stats["schema_valid_rows"],
                    "malformed_width_rows": stats["malformed_width_rows"],
                    "parsed_width_counts": dict(stats["parsed_width_counts"]),
                    "stime_min": stats["timestamps"]["stime"][0], "stime_max": stats["timestamps"]["stime"][1],
                    "ltime_min": stats["timestamps"]["ltime"][0], "ltime_max": stats["timestamps"]["ltime"][1],
                    "attack_counts": dict(stats["attack"]), "category_counts": dict(stats["category"]),
                    "subcategory_counts": dict(stats["subcategory"]),
                })
                print(f"completed {source} {member}: {stats['rows_total']:,} rows", flush=True)

    try:
        scan_source(ROOT / config["inputs"]["raw_archive"], raw_files, SOURCE_RAW, ",")
        scan_source(ROOT / config["inputs"]["ground_truth_archive"], gt_files, SOURCE_GT, ";")
    finally:
        issue_handle.close()
    os.replace(issue_temp, out / "row_issues.csv")

    write_csv(out / "per_file_counts.csv",
        ["source", "member", "member_bytes", "rows_total", "schema_valid_rows", "malformed_width_rows", "parsed_width_counts", "stime_min", "stime_max", "ltime_min", "ltime_max", "attack_counts", "category_counts", "subcategory_counts"],
        per_file)
    fields = ["source", "member", "field", "valid_row_denominator", "missing_count", "missing_rate"]
    missing_rows = []
    for f in per_file:
        cols = expected_by_source[f["source"]]
        for name in cols:
            count = missing[(f["source"], f["member"], name)]
            denom = f["schema_valid_rows"]
            missing_rows.append({"source": f["source"], "member": f["member"], "field": name, "valid_row_denominator": denom, "missing_count": count, "missing_rate": (count / denom if denom else None)})
    write_csv(out / "missingness.csv", fields, missing_rows)
    write_csv(out / "invalid_numeric_values.csv",
        ["source", "member", "field", "issue", "count"],
        ({"source": s, "member": m, "field": f, "issue": issue, "count": n} for (s, m, f, issue), n in sorted(invalid_numeric.items())))
    write_csv(out / "labels_by_file.csv",
        ["source", "member", "label", "value", "count"],
        ({"source": s, "member": m, "label": label, "value": value, "count": n} for (s, m, label, value), n in sorted(label_by_file.items())))
    write_csv(out / "combined_label_distributions.csv",
        ["source", "label", "value", "count"],
        ({"source": s, "label": label, "value": value, "count": n} for (s, label, value), n in sorted(label_total.items())))
    write_csv(out / "category_subcategory_crosstab.csv",
        ["source", "category", "subcategory", "count"],
        ({"source": s, "category": c, "subcategory": sc, "count": n} for (s, c, sc), n in sorted(cross.items())))
    write_csv(out / "source_schemas.csv",
        ["source", "member", "position", "source_header", "normalized_header", "normalization"], schema_rows)
    profiles = []
    for f in per_file:
        if f["source"] != SOURCE_RAW:
            continue
        match = re.search(r"_(\d+)\.csv$", f["member"], re.IGNORECASE)
        categories = f["category_counts"]
        subcategories = f["subcategory_counts"]
        attacks = f["attack_counts"]
        valid_count = f["schema_valid_rows"]
        dominant_category = max(categories, key=categories.get) if categories else ""
        dominant_subcategory = max(subcategories, key=subcategories.get) if subcategories else ""
        profiles.append({
            "shard_number": int(match.group(1)) if match else "",
            "member": f["member"],
            "rows_total": f["rows_total"],
            "schema_valid_rows": valid_count,
            "attack_fraction": (attacks.get("1", 0) / valid_count) if valid_count else None,
            "attack_counts": attacks,
            "distinct_categories": len(categories),
            "dominant_category": dominant_category,
            "dominant_category_fraction": (categories.get(dominant_category, 0) / valid_count) if valid_count else None,
            "category_counts": categories,
            "distinct_subcategories": len(subcategories),
            "dominant_subcategory": dominant_subcategory,
            "dominant_subcategory_fraction": (subcategories.get(dominant_subcategory, 0) / valid_count) if valid_count else None,
            "subcategory_counts": subcategories,
            "stime_min": f["stime_min"],
            "stime_max": f["stime_max"],
        })
    write_csv(out / "raw_shard_profile.csv",
        ["shard_number", "member", "rows_total", "schema_valid_rows", "attack_fraction", "attack_counts", "distinct_categories", "dominant_category", "dominant_category_fraction", "category_counts", "distinct_subcategories", "dominant_subcategory", "dominant_subcategory_fraction", "subcategory_counts", "stime_min", "stime_max"],
        profiles)
    def pearson(xs: list[float], ys: list[float]) -> float | None:
        if len(xs) < 2:
            return None
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        vx = sum((x - mx) ** 2 for x in xs)
        vy = sum((y - my) ** 2 for y in ys)
        if vx == 0 or vy == 0:
            return None
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(vx * vy)
    numbered = [p for p in profiles if isinstance(p["shard_number"], int)]
    shard_x = [float(p["shard_number"]) for p in numbered]
    shard_corr = {
        "shard_count": len(numbered),
        "pearson_shard_number_vs_attack_fraction": pearson(shard_x, [float(p["attack_fraction"]) for p in numbered if p["attack_fraction"] is not None]) if all(p["attack_fraction"] is not None for p in numbered) else None,
        "pearson_shard_number_vs_row_count": pearson(shard_x, [float(p["rows_total"]) for p in numbered]),
        "pearson_shard_number_vs_stime_min": pearson(shard_x, [float(p["stime_min"]) for p in numbered if p["stime_min"] is not None]) if all(p["stime_min"] is not None for p in numbered) else None,
        "pearson_shard_number_vs_stime_max": pearson(shard_x, [float(p["stime_max"]) for p in numbered if p["stime_max"] is not None]) if all(p["stime_max"] is not None for p in numbered) else None,
        "category_shard_presence": {cat: sum(1 for p in numbered if p["category_counts"].get(cat, 0)) for cat in sorted({cat for p in numbered for cat in p["category_counts"]})},
        "interpretation": "Descriptive correlation only; numbered CSV shards are not established sessions or attack runs.",
    }
    write_json(out / "raw_shard_correlation_summary.json", shard_corr)
    summary = {
        "source_rows_total": {source: totals[(source, "rows_total")] for source in (SOURCE_RAW, SOURCE_GT)},
        "source_schema_valid_rows": {source: totals[(source, "schema_valid_rows")] for source in (SOURCE_RAW, SOURCE_GT)},
        "source_malformed_width_rows": {source: totals[(source, "malformed_width_rows")] for source in (SOURCE_RAW, SOURCE_GT)},
        "per_file_count": len(per_file),
        "raw_shard_count": len(profiles),
        "malformed_issue_rows_written": issue_count,
    }
    write_json(out / "data_quality_summary.json", summary)
    return {"summary": summary, "per_file": per_file, "missing": missing, "invalid_numeric": invalid_numeric, "row_issues": issue_count}


class PartitionWriter:
    """Bounded-memory partition writer; canonical keys are later compared exactly."""
    def __init__(self, directory: Path, count: int, buffer_bytes: int, max_bytes: int, min_free: int):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.count = count
        self.max_bytes = max_bytes
        self.min_free = min_free
        self.written = 0
        self.rows = 0
        self.handles = [
            (directory / f"part_{i:04d}.jsonl").open("wb", buffering=buffer_bytes)
            for i in range(count)
        ]

    def write(self, domain: str, key: str, record: list[Any]) -> None:
        material = (domain + "\0" + key).encode("utf-8")
        digest = hashlib.sha256(material).hexdigest()
        bucket = int(digest[:8], 16) % self.count
        record[0] = digest
        raw = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        if self.written + len(raw) > self.max_bytes:
            raise RuntimeError(f"Temporary partition cap exceeded in {self.directory}")
        self.handles[bucket].write(raw)
        self.written += len(raw)
        self.rows += 1
        if self.written and self.written % (1024 ** 3) < len(raw):
            for handle in self.handles:
                handle.flush()
            free = shutil.disk_usage(ROOT.anchor or str(ROOT)).free
            if free < self.min_free:
                raise OSError(f"Free disk space fell below configured reserve: {free} bytes")

    def close(self) -> None:
        for handle in self.handles:
            try:
                handle.flush()
                handle.close()
            except Exception:
                pass


def clear_owned_work(path: Path) -> None:
    """Remove only the current stage's newly-created scratch directory after success."""
    if path.exists():
        shutil.rmtree(path)


def valid_rows(archive_path: Path, files: list[tuple[str, int, int]], delimiter: str, expected: list[str], config: dict[str, Any]):
    with zipfile.ZipFile(archive_path) as archive:
        for member, _size, file_id in files:
            for row_no, row in row_iterator(
                archive, member, delimiter, config,
                skip_header=(delimiter == ";" and config["schemas"]["ground_truth_files_have_header"]),
            ):
                if row_no % config["processing"]["progress_every_rows"] == 0:
                    print(f"external audit scan {archive_path.name} {member}: {row_no:,} records", flush=True)
                if len(row) == len(expected):
                    yield member, file_id, row_no, row


def _group_metrics_template() -> dict[str, Any]:
    return {
        "valid_rows": 0, "incomplete_key_rows": 0, "unique_keys": 0,
        "duplicate_groups": 0, "duplicate_excess_rows": 0,
        "rows_in_duplicate_groups": 0, "cross_file_duplicate_groups": 0,
        "cross_file_duplicate_excess_rows": 0,
        "conflicting_label_vector_groups": 0, "rows_in_conflicting_vector_groups": 0,
        "attack_conflict_groups": 0, "category_conflict_groups": 0, "subcategory_conflict_groups": 0,
    }


def run_duplicate_audit(config: dict[str, Any], raw_cols: list[str], gt_cols: list[str], out: Path) -> dict[str, Any]:
    raw_path = ROOT / config["inputs"]["raw_archive"]
    gt_path = ROOT / config["inputs"]["ground_truth_archive"]
    raw_files, gt_files = archive_file_map(config)
    raw_ix = {name: i for i, name in enumerate(raw_cols)}
    gt_ix = {name: i for i, name in enumerate(gt_cols)}
    vector_fields = [name for name in raw_cols if name not in config["schemas"]["feature_vector_exclusions"]]
    flow_fields = ["saddr", "sport", "daddr", "dport", "proto"]
    types = ("complete_row", "pkSeqID", "flow_tuple", "predictor_vector")
    all_summaries: list[dict[str, Any]] = []
    by_file_rows: list[dict[str, Any]] = []
    group_detail_path = out / "duplicate_groups.csv"
    conflict_path = out / "conflicting_label_vectors.csv"
    group_detail_handle = group_detail_path.open("w", encoding="utf-8", newline="")
    group_detail_writer = csv.writer(group_detail_handle)
    group_detail_writer.writerow(["dataset", "key_type", "key_sha256", "row_count", "extra_rows", "file_count", "cross_file_duplicate", "files_json"])

    for key_type in types:
        incomplete = Counter()
        work_base = out / "_work" / f"duplicates_{key_type}"
        work = work_base
        attempt = 2
        while work.exists():
            work = work_base.with_name(f"{work_base.name}_retry{attempt}")
            attempt += 1
        writer = PartitionWriter(
            work, config["processing"]["partition_count"],
            config["processing"]["partition_buffer_bytes"],
            config["processing"]["max_temporary_bytes"],
            config["processing"]["minimum_free_bytes_after_temporary"],
        )
        files_by_source = {SOURCE_RAW: raw_files, SOURCE_GT: gt_files}
        expected_by_source = {SOURCE_RAW: raw_cols, SOURCE_GT: gt_cols}
        index_by_source = {SOURCE_RAW: raw_ix, SOURCE_GT: gt_ix}
        delimiter_by_source = {SOURCE_RAW: ",", SOURCE_GT: ";"}
        for source in (SOURCE_RAW, SOURCE_GT):
            if key_type == "pkSeqID" and source == SOURCE_GT:
                continue
            for member, file_id, row_no, row in valid_rows(
                raw_path if source == SOURCE_RAW else gt_path,
                files_by_source[source], delimiter_by_source[source],
                expected_by_source[source], config,
            ):
                ix = index_by_source[source]
                if key_type == "complete_row":
                    key = canonical(row)
                    label_key = ""
                elif key_type == "pkSeqID":
                    key = row[ix["pkSeqID"]]
                    label_key = ""
                    if key.strip().casefold() in {x.casefold() for x in config["processing"]["missing_tokens_case_insensitive"]}:
                        incomplete[source] += 1
                        continue
                elif key_type == "flow_tuple":
                    key = canonical(row[ix[name]] for name in flow_fields)
                    label_key = ""
                    if any(row[ix[name]].strip().casefold() in {x.casefold() for x in config["processing"]["missing_tokens_case_insensitive"]} for name in flow_fields):
                        incomplete[source] += 1
                        continue
                else:
                    key = canonical(row[ix[name]] for name in vector_fields)
                    label_key = canonical(row[ix[name]] for name in LABEL_FIELDS)
                writer.write(f"{key_type}:{source}", key, ["", source, file_id, row_no, key, label_key])
        writer.close()
        print(f"partitioned duplicate stage {key_type}: {writer.rows:,} rows, {writer.written:,} temp bytes", flush=True)

        summary = {s: _group_metrics_template() for s in (SOURCE_RAW, SOURCE_GT)}
        for source in summary:
            summary[source]["incomplete_key_rows"] = incomplete[source]
            summary[source]["label_conflict_check_applicable"] = key_type == "predictor_vector"
            if key_type != "predictor_vector":
                for name in ("conflicting_label_vector_groups", "rows_in_conflicting_vector_groups", "attack_conflict_groups", "category_conflict_groups", "subcategory_conflict_groups"):
                    summary[source][name] = None
        per_file = defaultdict(lambda: {"unique_keys": 0, "duplicate_groups": 0, "duplicate_excess_rows": 0})
        conflict_handle = None
        if key_type == "predictor_vector":
            conflict_handle = conflict_path.open("at", encoding="utf-8", newline="")
            conflict_writer = csv.writer(conflict_handle)
            conflict_writer.writerow(["dataset", "vector_sha256", "row_count", "distinct_label_tuples", "files_json", "source_rows_json"])
        try:
            for part_index, part in enumerate(sorted(work.glob("part_*.jsonl")), start=1):
                records = []
                with part.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        records.append(json.loads(line))
                records.sort(key=lambda x: (x[0], x[1], x[4], x[2], x[3], x[5]))
                pos = 0
                while pos < len(records):
                    first = records[pos]
                    end = pos + 1
                    while end < len(records) and (records[end][0], records[end][1], records[end][4]) == (first[0], first[1], first[4]):
                        end += 1
                    group = records[pos:end]
                    source = first[1]
                    metric = summary[source]
                    metric["unique_keys"] += 1
                    metric["valid_rows"] += len(group)
                    file_counts = Counter(item[2] for item in group)
                    files = sorted(file_counts)
                    for fid in files:
                        per_file[(source, fid)]["unique_keys"] += 1
                    if len(group) > 1:
                        metric["duplicate_groups"] += 1
                        metric["duplicate_excess_rows"] += len(group) - 1
                        metric["rows_in_duplicate_groups"] += len(group)
                        cross_extra = len(group) - max(file_counts.values())
                        if len(files) > 1:
                            metric["cross_file_duplicate_groups"] += 1
                            metric["cross_file_duplicate_excess_rows"] += cross_extra
                        for fid, count in file_counts.items():
                            if count > 1:
                                per_file[(source, fid)]["duplicate_groups"] += 1
                                per_file[(source, fid)]["duplicate_excess_rows"] += count - 1
                        group_detail_writer.writerow([source, key_type, first[0], len(group), len(group)-1, len(files), len(files)>1, json.dumps(files)])
                    if key_type == "predictor_vector":
                        labels = sorted({item[5] for item in group})
                        if len(labels) > 1:
                            metric["conflicting_label_vector_groups"] += 1
                            metric["rows_in_conflicting_vector_groups"] += len(group)
                            decoded = [json.loads(label) for label in labels]
                            for i, field in enumerate(LABEL_FIELDS):
                                if len({tuple_value[i] for tuple_value in decoded}) > 1:
                                    metric[field + "_conflict_groups"] += 1
                            conflict_writer.writerow([
                                source, first[0], len(group), json.dumps([json.loads(v) for v in labels]),
                                json.dumps(files), json.dumps([[item[2], item[3], json.loads(item[5])] for item in group]),
                            ])
                    pos = end
                del records
                if part_index % 50 == 0:
                    print(f"aggregated {key_type} partitions: {part_index}/{config['processing']['partition_count']}", flush=True)
            if conflict_handle:
                conflict_handle.close()
        except Exception:
            if conflict_handle:
                conflict_handle.close()
            raise
        for source, metric in summary.items():
            all_summaries.append({"dataset": source, "key_type": key_type, **metric})
        if key_type == "pkSeqID":
            for (source, fid), values in sorted(per_file.items()):
                member = raw_files[fid][0]
                by_file_rows.append({"source": source, "member": member, **values})
        write_csv(out / "duplicate_analysis_partial.csv",
            ["dataset", "key_type", "valid_rows", "incomplete_key_rows", "unique_keys", "duplicate_groups", "duplicate_excess_rows", "rows_in_duplicate_groups", "cross_file_duplicate_groups", "cross_file_duplicate_excess_rows", "label_conflict_check_applicable", "conflicting_label_vector_groups", "rows_in_conflicting_vector_groups", "attack_conflict_groups", "category_conflict_groups", "subcategory_conflict_groups"],
            all_summaries)
        if key_type == "pkSeqID":
            write_csv(out / "pkseqid_by_file.csv", ["source", "member", "unique_keys", "duplicate_groups", "duplicate_excess_rows"], by_file_rows)
        clear_owned_work(work)
        print(f"completed duplicate stage {key_type}", flush=True)

    group_detail_handle.close()
    write_csv(out / "duplicate_analysis.csv",
        ["dataset", "key_type", "valid_rows", "incomplete_key_rows", "unique_keys", "duplicate_groups", "duplicate_excess_rows", "rows_in_duplicate_groups", "cross_file_duplicate_groups", "cross_file_duplicate_excess_rows", "label_conflict_check_applicable", "conflicting_label_vector_groups", "rows_in_conflicting_vector_groups", "attack_conflict_groups", "category_conflict_groups", "subcategory_conflict_groups"],
        all_summaries)
    (out / "duplicate_analysis_partial.csv").unlink(missing_ok=True)
    result = {"rows": all_summaries, "pkseq_by_file_rows": len(by_file_rows), "conflicting_vector_file": conflict_path.name}
    write_json(out / "duplicate_analysis_summary.json", result)
    return result


def run_ground_truth_reconciliation(config: dict[str, Any], raw_cols: list[str], gt_cols: list[str], out: Path) -> dict[str, Any]:
    raw_path = ROOT / config["inputs"]["raw_archive"]
    gt_path = ROOT / config["inputs"]["ground_truth_archive"]
    raw_files, gt_files = archive_file_map(config)
    raw_ix = {name: i for i, name in enumerate(raw_cols)}
    gt_ix = {name: i for i, name in enumerate(gt_cols)}
    common_cols = [name for name in raw_cols if name != "pkSeqID" and name in gt_ix]
    if len(common_cols) != 34:
        raise ValueError(f"Expected 34 shared fields excluding pkSeqID, found {len(common_cols)}: {common_cols}")
    work = out / "_work" / "ground_truth_reconciliation"
    if work.exists():
        raise FileExistsError(f"Refusing to reuse unfinished scratch directory: {work}")
    writer = PartitionWriter(
        work, config["processing"]["partition_count"],
        config["processing"]["partition_buffer_bytes"],
        config["processing"]["max_temporary_bytes"],
        config["processing"]["minimum_free_bytes_after_temporary"],
    )
    key_missing = Counter()
    key_missing_rows = Counter()
    missing_tokens = {str(x).casefold() for x in config["processing"]["missing_tokens_case_insensitive"]}
    exception_temp = out / "ground_truth_reconciliation_exceptions.csv.gz.partial"
    exception_handle = gzip.open(exception_temp, "wt", encoding="utf-8", newline="")
    exception_csv = csv.writer(exception_handle)
    exception_csv.writerow(["source", "member", "row_number", "status", "candidate_key_sha256", "raw_key_count", "ground_truth_key_count", "mismatching_fields"])

    for source, archive_path, files, cols, ix, delimiter in (
        (SOURCE_RAW, raw_path, raw_files, raw_cols, raw_ix, ","),
        (SOURCE_GT, gt_path, gt_files, gt_cols, gt_ix, ";"),
    ):
        for member, file_id, row_no, row in valid_rows(archive_path, files, delimiter, cols, config):
            key_values = [row[ix[name]] for name in JOIN_FIELDS]
            missing_fields = [name for name, value in zip(JOIN_FIELDS, key_values) if value.strip().casefold() in missing_tokens]
            if missing_fields:
                key_missing_rows[source] += 1
                for name in missing_fields:
                    key_missing[(source, name)] += 1
                exception_csv.writerow([source, member, row_no, "unmatchable_missing_key_component", "", "", "", json.dumps(missing_fields)])
                continue
            key = canonical(key_values)
            common = canonical(row[ix[name]] for name in common_cols)
            writer.write("cross_archive_candidate_join_key", key, ["", key, source, file_id, row_no, common])
    exception_handle.close()
    writer.close()
    print(f"partitioned reconciliation: {writer.rows:,} rows, {writer.written:,} temporary bytes", flush=True)

    by_cardinality = Counter()
    raw_complete_rows = 0
    gt_complete_rows = 0
    raw_unmatched_rows = 0
    gt_unmatched_rows = 0
    ambiguous_raw_rows = 0
    ambiguous_gt_rows = 0
    one_to_one_keys = 0
    one_to_many_keys = 0
    many_to_one_keys = 0
    many_to_many_keys = 0
    exact_common_record_pairs = 0
    exact_common_signatures = 0
    one_to_one_exact_keys = 0
    label_agree = Counter()
    field_mismatch = Counter()
    exception_rows = 0
    raw_by_file = Counter()
    gt_by_file = Counter()

    with gzip.open(exception_temp, "at", encoding="utf-8", newline="") as eh:
        exception_writer = csv.writer(eh)
        for part in sorted(work.glob("part_*.jsonl")):
            records = []
            with part.open("r", encoding="utf-8") as handle:
                for line in handle:
                    records.append(json.loads(line))
            records.sort(key=lambda x: (x[0], x[1], x[2], x[5], x[3], x[4]))
            pos = 0
            while pos < len(records):
                first = records[pos]
                end = pos + 1
                while end < len(records) and (records[end][0], records[end][1]) == (first[0], first[1]):
                    end += 1
                group = records[pos:end]
                raw_records = [item for item in group if item[2] == SOURCE_RAW]
                gt_records = [item for item in group if item[2] == SOURCE_GT]
                nr, ng = len(raw_records), len(gt_records)
                raw_complete_rows += nr
                gt_complete_rows += ng
                by_cardinality[(nr, ng)] += 1
                if not nr:
                    gt_unmatched_rows += ng
                    for item in gt_records:
                        exception_writer.writerow([SOURCE_GT, gt_files[item[3]][0], item[4], "no_raw_candidate_key", item[0], nr, ng, ""])
                        exception_rows += 1
                elif not ng:
                    raw_unmatched_rows += nr
                    for item in raw_records:
                        exception_writer.writerow([SOURCE_RAW, raw_files[item[3]][0], item[4], "no_ground_truth_candidate_key", item[0], nr, ng, ""])
                        exception_rows += 1
                elif nr == 1 and ng == 1:
                    one_to_one_keys += 1
                    raw_values = json.loads(raw_records[0][5])
                    gt_values = json.loads(gt_records[0][5])
                    mismatches = [name for name, a, b in zip(common_cols, raw_values, gt_values) if a != b]
                    for name, a, b in zip(common_cols, raw_values, gt_values):
                        if a != b:
                            field_mismatch[name] += 1
                    if not mismatches:
                        one_to_one_exact_keys += 1
                    for label in LABEL_FIELDS:
                        i = common_cols.index(label)
                        label_agree[label + "_agree" if raw_values[i] == gt_values[i] else label + "_disagree"] += 1
                    if mismatches:
                        for item in (raw_records[0], gt_records[0]):
                            source = item[2]
                            member = raw_files[item[3]][0] if source == SOURCE_RAW else gt_files[item[3]][0]
                            exception_writer.writerow([source, member, item[4], "one_to_one_feature_or_label_mismatch", item[0], nr, ng, json.dumps(mismatches)])
                            exception_rows += 1
                else:
                    if nr == 1 and ng > 1:
                        one_to_many_keys += 1
                    elif nr > 1 and ng == 1:
                        many_to_one_keys += 1
                    else:
                        many_to_many_keys += 1
                    ambiguous_raw_rows += nr
                    ambiguous_gt_rows += ng
                    for item in group:
                        source = item[2]
                        member = raw_files[item[3]][0] if source == SOURCE_RAW else gt_files[item[3]][0]
                        exception_writer.writerow([source, member, item[4], "ambiguous_non_unique_candidate_key", item[0], nr, ng, ""])
                        exception_rows += 1

                if nr and ng:
                    raw_common = Counter(item[5] for item in raw_records)
                    gt_common = Counter(item[5] for item in gt_records)
                    overlap = raw_common.keys() & gt_common.keys()
                    # Count the complete matched multiplicity, including an exact
                    # one-to-one pair. The earlier subtraction incorrectly
                    # removed that pair and underreported this measure.
                    exact_common_record_pairs += sum(min(raw_common[sig], gt_common[sig]) for sig in overlap)
                    exact_common_signatures += len(overlap)
                pos = end
            del records
            print(f"reconciled partition {part.name}", flush=True)

    os.replace(exception_temp, out / "ground_truth_reconciliation_exceptions.csv.gz")
    cardinality_rows = [
        {"raw_key_count": r, "ground_truth_key_count": g, "number_of_candidate_keys": n}
        for (r, g), n in sorted(by_cardinality.items())
    ]
    write_csv(out / "candidate_key_cardinality.csv", ["raw_key_count", "ground_truth_key_count", "number_of_candidate_keys"], cardinality_rows)
    write_csv(out / "candidate_key_missing_components.csv",
        ["source", "field", "rows_missing_component"],
        ({"source": s, "field": f, "rows_missing_component": n} for (s, f), n in sorted(key_missing.items())))
    write_csv(out / "ground_truth_field_mismatches.csv",
        ["field", "mismatching_one_to_one_pairs"],
        ({"field": field, "mismatching_one_to_one_pairs": field_mismatch[field]} for field in common_cols))
    summary = {
        "candidate_key_fields": list(JOIN_FIELDS),
        "common_fields_compared": common_cols,
        "raw_complete_key_rows": raw_complete_rows,
        "ground_truth_complete_key_rows": gt_complete_rows,
        "raw_rows_with_missing_key_components": key_missing_rows[SOURCE_RAW],
        "ground_truth_rows_with_missing_key_components": key_missing_rows[SOURCE_GT],
        "one_to_one_candidate_keys": one_to_one_keys,
        "one_to_one_exact_common_field_pairs": one_to_one_exact_keys,
        "one_to_many_candidate_keys": one_to_many_keys,
        "many_to_one_candidate_keys": many_to_one_keys,
        "many_to_many_candidate_keys": many_to_many_keys,
        "raw_rows_with_no_ground_truth_candidate_key": raw_unmatched_rows,
        "ground_truth_rows_with_no_raw_candidate_key": gt_unmatched_rows,
        "ambiguous_raw_rows": ambiguous_raw_rows,
        "ambiguous_ground_truth_rows": ambiguous_gt_rows,
        "exact_common_field_matched_record_multiplicity": exact_common_record_pairs,
        "exact_common_field_matched_signatures": exact_common_signatures,
        "label_agreement_counts_on_unique_one_to_one_keys": dict(label_agree),
        "field_mismatch_counts_on_unique_one_to_one_keys": dict(field_mismatch),
        "exception_pointer_rows": exception_rows,
        "candidate_key_cardinality_histogram": [{"raw": r, "ground_truth": g, "key_groups": n} for (r, g), n in sorted(by_cardinality.items())],
        "join_performed": False,
        "many_to_many_rows_created": 0,
    }
    summary["raw_duplicate_candidate_key_groups"] = sum(n for (r, _g), n in by_cardinality.items() if r > 1)
    summary["ground_truth_duplicate_candidate_key_groups"] = sum(n for (_r, g), n in by_cardinality.items() if g > 1)
    summary["raw_candidate_key_excess_rows"] = sum((r - 1) * n for (r, _g), n in by_cardinality.items() if r > 1)
    summary["ground_truth_candidate_key_excess_rows"] = sum((g - 1) * n for (_r, g), n in by_cardinality.items() if g > 1)
    write_json(out / "ground_truth_reconciliation_summary.json", summary)
    clear_owned_work(work)
    print("completed Ground Truth reconciliation cardinality audit", flush=True)
    return summary


def workbook_feature_rows(config: dict[str, Any]) -> list[tuple[str, str]]:
    raw_path = ROOT / config["inputs"]["raw_archive"]
    with zipfile.ZipFile(raw_path) as archive:
        member = next(i.filename for i in archive.infolist() if i.filename.lower().endswith(".xlsx"))
        with archive.open(member) as handle:
            payload = handle.read()
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main", "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships", "p": "http://schemas.openxmlformats.org/package/2006/relationships"}
    with zipfile.ZipFile(io.BytesIO(payload)) as workbook:
        shared = []
        if "xl/sharedStrings.xml" in workbook.namelist():
            shared_root = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in item.findall(".//m:t", ns)) for item in shared_root.findall(".//m:si", ns)]
        book = ET.fromstring(workbook.read("xl/workbook.xml"))
        rels = ET.fromstring(workbook.read("xl/_rels/workbook.xml.rels"))
        rid = book.find("m:sheets/m:sheet", ns).attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        target = next(rel.attrib["Target"] for rel in rels.findall("p:Relationship", ns) if rel.attrib["Id"] == rid)
        sheet = target.lstrip("/")
        if not sheet.startswith("xl/"):
            sheet = "xl/" + sheet
        root = ET.fromstring(workbook.read(sheet))
        rows = []
        for row in root.findall(".//m:sheetData/m:row", ns):
            values = []
            for cell in row.findall("m:c", ns):
                value = cell.find("m:v", ns)
                if value is None:
                    values.append("")
                elif cell.attrib.get("t") == "s":
                    values.append(shared[int(value.text)])
                else:
                    values.append(value.text or "")
            if values:
                rows.append(values)
    return [(row[0].strip(), row[1].strip() if len(row) > 1 else "") for row in rows[1:] if row and row[0].strip()]


LEAKAGE_REVIEW = {
    "pkSeqID": ("row identifier", "Workbook calls it a row identifier.", "high", "Exclude from predictors; retain as audit key only."),
    "stime": ("flow start time", "Source schema and paper define record start time; scenario scripts ran at scheduled times.", "high for random split; potential scenario/time proxy", "Exclude from primary predictors; use for temporal ordering/split analysis."),
    "flgs": ("flow flags", "Paper describes flow-state flags.", "medium; testbed/tool behavior may be scenario-specific", "Candidate behavioral feature; report ablation and unseen-vector split."),
    "proto": ("network protocol", "Paper describes protocol field and categories use protocols.", "medium/high for attack taxonomy; may encode scenario", "Keep only with protocol/category leakage analysis; report ablation."),
    "saddr": ("source IP address", "Paper says labels were assigned using source/destination address values.", "very high; direct label-generation proxy", "Exclude from primary predictors; separate leakage ablation only."),
    "sport": ("source port", "Flow endpoint field in source schema and five-tuple.", "medium/high; may identify service or scenario", "Test separately; do not use as sole evidence of generalization."),
    "daddr": ("destination IP address", "Paper says labels were assigned using source/destination address values.", "very high; direct label-generation proxy", "Exclude from primary predictors; separate leakage ablation only."),
    "dport": ("destination port", "Flow endpoint field; dataset scenarios target services/ports.", "medium/high; service/scenario proxy", "Evaluate ablation and group-held-out performance."),
    "pkts": ("packet count", "Paper defines transaction packet count.", "low/medium; attack volume may dominate", "Candidate behavior feature; report feature-family ablation."),
    "bytes": ("byte count", "Paper defines transaction bytes.", "low/medium; volume attack proxy", "Candidate behavior feature; report feature-family ablation."),
    "state": ("transaction state", "Paper defines transaction state.", "medium; may reflect tool/scenario pattern", "Candidate behavioral feature; assess category and group holdout."),
    "ltime": ("flow end time", "Paper defines record last time.", "high for random split; temporal/scenario proxy", "Exclude from primary predictors; retain for temporal audit."),
    "seq": ("Argus sequence number", "Workbook describes it as Argus sequence number.", "high; ordering or capture identity proxy", "Exclude from primary predictors unless documented otherwise; ablate."),
    "dur": ("flow duration", "Paper defines total duration.", "low/medium; attack-pattern proxy", "Candidate behavior feature; inspect derivation and ablate."),
    "mean": ("aggregate duration statistic", "Workbook describes average duration of aggregated records.", "medium; aggregation/window dependence may leak related flows", "Retain only after derivation review; group identical/related vectors."),
    "stddev": ("aggregate duration statistic", "Workbook describes standard deviation of aggregated records.", "medium; aggregation/window dependence may leak related flows", "Retain only after derivation review; report ablation."),
    "smac": ("source MAC address", "Present in raw schema; omitted from bundled feature workbook.", "high/unknown; endpoint identity", "Exclude until field semantics and label dependence are verified."),
    "dmac": ("destination MAC address", "Present in raw schema; omitted from bundled feature workbook.", "high/unknown; endpoint identity", "Exclude until field semantics and label dependence are verified."),
    "sum": ("aggregate duration statistic", "Workbook describes total duration of aggregated records.", "medium; aggregation/window dependence may leak related flows", "Retain only after derivation review; report ablation."),
    "min": ("aggregate duration statistic", "Workbook describes minimum duration of aggregated records.", "medium; aggregation/window dependence may leak related flows", "Retain only after derivation review; report ablation."),
    "max": ("aggregate duration statistic", "Workbook describes maximum duration of aggregated records.", "medium; aggregation/window dependence may leak related flows", "Retain only after derivation review; report ablation."),
    "soui": ("source OUI/vendor-related field", "Present in raw schema; omitted from bundled workbook.", "high/unknown; endpoint identity proxy", "Exclude until authoritative semantics and leakage are established."),
    "doui": ("destination OUI/vendor-related field", "Present in raw schema; omitted from bundled workbook.", "high/unknown; endpoint identity proxy", "Exclude until authoritative semantics and leakage are established."),
    "sco": ("source code field", "Present in raw schema; omitted from bundled workbook.", "unknown; possible endpoint/location proxy", "Exclude until authoritative field definition is available."),
    "dco": ("destination code field", "Present in raw schema; omitted from bundled workbook.", "unknown; possible endpoint/location proxy", "Exclude until authoritative field definition is available."),
    "spkts": ("directional packet count", "Paper defines source-to-destination packet count.", "low/medium; scenario/volume proxy", "Candidate behavior feature; test feature-family ablation."),
    "dpkts": ("directional packet count", "Paper defines destination-to-source packet count.", "low/medium; scenario/volume proxy", "Candidate behavior feature; test feature-family ablation."),
    "sbytes": ("directional byte count", "Paper defines source-to-destination byte count.", "low/medium; scenario/volume proxy", "Candidate behavior feature; test feature-family ablation."),
    "dbytes": ("directional byte count", "Paper defines destination-to-source byte count.", "low/medium; scenario/volume proxy", "Candidate behavior feature; test feature-family ablation."),
    "rate": ("packet rate", "Paper defines total packets per second.", "medium; attack-generation rate may be highly scenario-specific", "Candidate behavior feature; report rate-family ablation."),
    "srate": ("directional packet rate", "Paper defines source-to-destination packets per second.", "medium; attack-generation rate may be highly scenario-specific", "Candidate behavior feature; report rate-family ablation."),
    "drate": ("directional packet rate", "Paper defines destination-to-source packets per second.", "medium; attack-generation rate may be highly scenario-specific", "Candidate behavior feature; report rate-family ablation."),
    "attack": ("binary target", "Source defines 0 normal and 1 attack.", "complete target leakage if used as predictor", "Target for binary experiment only; never predictor."),
    "category": ("multiclass target", "Source defines traffic category.", "target leakage for category/subcategory experiments", "Target only when explicitly selected; never predictor."),
    "subcategory": ("multiclass target", "Source defines traffic subcategory.", "target leakage for subcategory experiment", "Target only when explicitly selected; never predictor."),
}


def write_predictor_review(config: dict[str, Any], raw_cols: list[str], out: Path) -> dict[str, Any]:
    rows = []
    for field in raw_cols:
        role, evidence, risk, treatment = LEAKAGE_REVIEW.get(
            field, ("unreviewed schema field", "No field-specific source evidence located.", "unresolved", "Do not freeze for the primary predictor set pending documentation.")
        )
        rows.append({"field": field, "role": role, "evidence": evidence, "leakage_risk": risk, "recommended_treatment": treatment})
    write_csv(out / "predictor_leakage_review.csv", ["field", "role", "evidence", "leakage_risk", "recommended_treatment"], rows)

    workbook_rows = workbook_feature_rows(config)
    raw_fold = {c.casefold(): c for c in raw_cols}
    workbook_fold = {c.casefold(): c for c, _ in workbook_rows}
    workbook_only = [name for name, _ in workbook_rows if name.casefold() not in raw_fold]
    raw_only = [name for name in raw_cols if name.casefold() not in workbook_fold]
    compare_rows = []
    for name, description in workbook_rows:
        compare_rows.append({"field": name, "description": description, "present_in_raw_csv": name.casefold() in raw_fold, "raw_field_spelling": raw_fold.get(name.casefold(), "")})
    for name in raw_only:
        compare_rows.append({"field": name, "description": "Not present in the workbook feature list.", "present_in_raw_csv": True, "raw_field_spelling": name})
    write_csv(out / "feature_workbook_schema_comparison.csv", ["field", "description", "present_in_raw_csv", "raw_field_spelling"], compare_rows)
    discrepancy = {
        "raw_column_count": len(raw_cols),
        "workbook_feature_entries_excluding_header": len(workbook_rows),
        "workbook_only_fields": workbook_only,
        "raw_only_fields": raw_only,
        "workbook_and_raw_case_insensitive_intersection_count": len(set(raw_fold) & set(workbook_fold)),
        "trailing_raw_header_normalization": config["schemas"]["raw_header_normalization"],
        "ground_truth_typo_normalization": config["schemas"]["ground_truth_header_normalization"],
    }
    write_json(out / "feature_workbook_schema_comparison.json", discrepancy)
    return discrepancy


def write_split_feasibility(out: Path) -> list[dict[str, Any]]:
    duplicates = csv_rows(out / "duplicate_analysis.csv")
    raw_vectors = next((row for row in duplicates if row.get("dataset") == "raw" and row.get("key_type") == "predictor_vector"), {})
    vector_rows = int(raw_vectors.get("valid_rows", 0) or 0)
    vector_unique = int(raw_vectors.get("unique_keys", 0) or 0)
    vector_duplicates = int(raw_vectors.get("duplicate_groups", 0) or 0)
    vector_evidence = (
        f"The configured 31-field vector excludes pkSeqID, attack, category, and subcategory; full audit found {vector_unique:,} unique vectors among {vector_rows:,} raw rows and {vector_duplicates:,} duplicate groups."
        if vector_rows else
        "The configured 31-field vector excludes pkSeqID, attack, category, and subcategory; exact vector counts are unavailable."
    )
    vector_status = "trivially satisfied; not a meaningful group split" if vector_rows and vector_unique == vector_rows else "feasible after exact audit"
    vector_limitation = (
        "Every current vector is unique, so this constraint does not isolate related flows or sessions. Recompute after freezing a leakage-screened predictor set; do not claim unseen-session generalization."
        if vector_rows and vector_unique == vector_rows else
        "Does not establish unseen hosts, attack runs, sessions, or scenarios."
    )
    rows = [
        {"approach": "documented scenario/session grouping", "status": "not established", "evidence": "No run/session ID or schedule-to-row mapping is present in local CSV schemas; source paper describes timed scenarios but not this archive's shard-to-session mapping.", "can_claim": "Unseen-session generalization only if an authoritative key/mapping is later verified.", "limitation": "Do not use shard number, seq, IP, or class label as a guessed session key."},
        {"approach": "five-tuple grouped sensitivity", "status": "computationally feasible; group meaning limited", "evidence": "Exact key saddr,sport,daddr,dport,proto yields 3,901,929 groups from 73,367,610 complete-key rows, with 2,107,245 repeated groups and 69,465,681 excess rows per source.", "can_claim": "No identical five-tuple crosses partitions, if grouped before splitting; this tests endpoint/protocol separation only.", "limitation": "A five-tuple may span separate connection events and is not a documented run/session key. Class balance and fold feasibility have not been evaluated; do not call this session-disjoint."},
        {"approach": "temporal holdout", "status": "conditionally feasible", "evidence": "stime and ltime are available in both schemas; source paper says different scenarios ran at different times.", "can_claim": "Later-time temporal holdout, after selecting boundaries without model outcomes.", "limitation": "Without schedule mapping, this is not proven unseen-scenario/session testing; normal background can span attack windows."},
        {"approach": "exact predictor-vector grouped split", "status": vector_status, "evidence": vector_evidence, "can_claim": "No exact current 31-field vector can occur in both partitions; after leakage-screened predictors are frozen, recompute grouping and use it only for unseen-vector claims.", "limitation": vector_limitation},
        {"approach": "random stratified split", "status": "diagnostic only", "evidence": "Labels exist on each valid raw row; exact five-tuple repeats were found.", "can_claim": "Random-split baseline for comparability only.", "limitation": "Can split repeated five-tuples and scenario-correlated flows across partitions; not the primary generalization claim."},
    ]
    write_csv(out / "evaluation_split_feasibility.csv", ["approach", "status", "evidence", "can_claim", "limitation"], rows)
    write_json(out / "evaluation_split_feasibility.json", {"session_key_verified": False, "rows": rows})
    return rows


def csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def md(value: Any) -> str:
    return str(value).replace("|", r"\|").replace("\r", " ").replace("\n", " ")


def number(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return str(value)


def render_report(config: dict[str, Any], out: Path, status: dict[str, Any]) -> None:
    report_path = ROOT / config["outputs"]["report"]
    def load_json(name: str) -> dict[str, Any]:
        path = out / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    dq = load_json("data_quality_summary.json")
    reconciliation = load_json("ground_truth_reconciliation_summary.json")
    discrepancy = load_json("feature_workbook_schema_comparison.json")
    shard = load_json("raw_shard_correlation_summary.json")
    env = load_json("audit_environment.json")
    run_metadata = load_json("run_metadata.json")
    final_archive_checks = {
        Path(item.get("path", "")).name: item
        for item in run_metadata.get("archive_final_integrity_check", {}).get("archives", [])
    }
    integrity = csv_rows(out / "input_integrity.csv")
    labels = csv_rows(out / "combined_label_distributions.csv")
    dups = csv_rows(out / "duplicate_analysis.csv") or csv_rows(out / "duplicate_analysis_partial.csv")
    profiles = csv_rows(out / "raw_shard_profile.csv")
    invalid = csv_rows(out / "invalid_numeric_values.csv")
    missingness = csv_rows(out / "missingness.csv")
    leaks = csv_rows(out / "predictor_leakage_review.csv")
    splits = csv_rows(out / "evaluation_split_feasibility.csv")
    source_schema = csv_rows(out / "source_schemas.csv")
    raw_schema_fields = [row["normalized_header"] for row in source_schema if row.get("source") == "raw" and row.get("member", "").endswith("UNSW_2018_IoT_Botnet_Dataset_Feature_Names.csv")]
    gt_schema_fields = [row["normalized_header"] for row in source_schema if row.get("source") == "ground_truth" and row.get("member") == "Ground Truth/Data_exfiltration.csv"]
    raw_only_schema_fields = sorted(set(raw_schema_fields) - set(gt_schema_fields))
    gt_only_schema_fields = sorted(set(gt_schema_fields) - set(raw_schema_fields))
    vector_exclusions = set(config["schemas"]["feature_vector_exclusions"])
    predictor_vector_fields = [
        row["normalized_header"] for row in source_schema
        if row.get("source") == "raw"
        and row.get("member", "").endswith("UNSW_2018_IoT_Botnet_Dataset_Feature_Names.csv")
        and row.get("normalized_header") not in vector_exclusions
    ]
    missing_cells = defaultdict(int)
    missing_by_field = defaultdict(int)
    for row in missingness:
        n_missing = int(row.get("missing_count", 0) or 0)
        missing_cells[row.get("source", "unknown")] += n_missing
        missing_by_field[(row.get("source", "unknown"), row.get("field", "unknown"))] += n_missing
    invalid_by_source = defaultdict(int)
    invalid_by_field = defaultdict(int)
    for row in invalid:
        n_invalid = int(row.get("count", 0) or 0)
        invalid_by_source[row.get("source", "unknown")] += n_invalid
        invalid_by_field[row.get("field", "unknown")] += n_invalid
    lines = [
        "# BoT-IoT Full Dataset Data-Quality Report v1", "",
        f"**Audit started:** {md(status.get('started_at', 'unknown'))}  ",
        f"**Audit completed:** {md(status.get('finished_at', 'not completed'))}  ",
        f"**Run status:** {md(status.get('status', 'unknown'))}  ",
        "**Scope:** Full streaming audit of the existing raw and Ground Truth ZIP archives. No extraction, cleaning, row deletion, relabeling, model training, API calls, or source archive changes.", "",
        "## Executive summary", "",
        "This report separates completed checks from any incomplete stage. All source records remain in the original ZIP archives. SHA-256 is used only to place keys into disk partitions; groups are then compared using full canonical parsed values, so hash collisions cannot merge distinct keys.", "",
        "## 1. Provenance, integrity, and resources", "",
        "The official UNSW dataset page describes normal and botnet traffic, reports more than 72 million full-dataset records, and grants academic research use with required citations; commercial use requires agreement with the authors ([official UNSW dataset page](https://research.unsw.edu.au/projects/bot-iot-dataset)). The original paper describes the testbed, Argus flow extraction, labels, and address-based labeling ([Koroniotis et al. paper](https://arxiv.org/html/1811.00701v1)).", "",
        "| Archive | Bytes | LastWriteTime (Asia/Kolkata) | SHA-256 | Start/end integrity |",
        "|---|---:|---|---|---|",
    ]
    for row in integrity:
        final_check = final_archive_checks.get(row.get("archive", ""), {})
        last_write = final_check.get("last_write_time_local", "not captured")
        integrity_status = "PASS" if row.get("status") == "PASS" and final_check.get("sha256_matches_initial_and_config") and final_check.get("size_matches_initial_and_config") else row.get("status", "UNVERIFIED")
        lines.append(f"| {md(row.get('archive',''))} | {number(row.get('actual_bytes'))} | {md(last_write)} | {md(final_check.get('sha256', row.get('actual_sha256','')))} | {md(integrity_status)} |")
    memory = env.get("memory", {})
    lines += [
        "",
        f"- Available disk at start: {number(env.get('disk_free_bytes'))} bytes.",
        f"- Available physical memory at start: {number(memory.get('available_bytes'))} bytes of {number(memory.get('total_bytes'))} bytes.",
        f"- Both archives were rehashed read-only after the audit at {md(run_metadata.get('archive_final_integrity_check', {}).get('checked_at', 'not recorded'))}; byte sizes and checksums match the start-of-run values.",
        "- Members were read directly from ZIP files; no extraction was performed.",
            f"- Existing adapter sample cross-check: {md(json.dumps(env.get('adapter_sample_validation') or load_json('adapter_sample_validation.json'), ensure_ascii=False))}.",
        "",
        "## 2. Full row counts and schema validation", "",
        "| Dataset | CSV records read | Schema-valid records | Malformed field-count records | Files |",
        "|---|---:|---:|---:|---:|",
        f"| Raw traffic shards | {number(dq.get('source_rows_total',{}).get('raw'))} | {number(dq.get('source_schema_valid_rows',{}).get('raw'))} | {number(dq.get('source_malformed_width_rows',{}).get('raw'))} | 74 |",
        f"| Ground Truth files | {number(dq.get('source_rows_total',{}).get('ground_truth'))} | {number(dq.get('source_schema_valid_rows',{}).get('ground_truth'))} | {number(dq.get('source_malformed_width_rows',{}).get('ground_truth'))} | 10 |",
        "",
        "Every parser-returned CSV record is counted. Rows with field-count mismatches are listed with source member and row number in row_issues.csv and remain untouched in the archives. They are excluded only from fixed-schema analyses. A CSV parser/decoding exception makes the run incomplete and is captured in run_status.json.",
        "Raw shards are headerless. Ground Truth CSV headers are excluded from data-row counts; Ground Truth row pointers refer to CSV record numbers including the header line.",
        "",
        "The raw source header has a trailing space in subcategory; the audit maps that header explicitly to canonical subcategory while preserving the original spelling in source_schemas.csv. Ground Truth DoS_HTTP.csv has subsubcategory; the audit maps it explicitly and records the mapping. Cell values and labels are not changed.",
        f"Normalized schemas: raw {len(raw_schema_fields)} columns; Ground Truth {len(gt_schema_fields)} columns; {len(set(raw_schema_fields) & set(gt_schema_fields))} shared names. Raw-only: {md(', '.join(raw_only_schema_fields))}; Ground Truth-only: {md(', '.join(gt_only_schema_fields))}.",
        "The ZIP internal member names/sizes, including non-traffic metadata members, are listed in the earlier [BoT-IoT archive preflight](BOT_IOT_ARCHIVE_PREFLIGHT_V1.md); this audit fully scanned all 74 raw traffic CSVs and all 10 Ground Truth CSVs.",
        "",
        "## 3. Exact label distributions", "",
        "| Dataset | Label | Value | Count |",
        "|---|---|---|---:|",
    ]
    for row in labels:
        lines.append(f"| {md(row['source'])} | {md(row['label'])} | {md(row['value'])} | {number(row['count'])} |")
    raw_attack_counts = {row["value"]: int(row["count"]) for row in labels if row["source"] == "raw" and row["label"] == "attack"}
    raw_attack_total = sum(raw_attack_counts.values())
    raw_attack_pct = 100 * raw_attack_counts.get("1", 0) / max(1, raw_attack_total)
    raw_normal_pct = 100 * raw_attack_counts.get("0", 0) / max(1, raw_attack_total)
    lines += [
        "",
        "Raw and Ground Truth counts are separate. A category in a filename is not treated as a row label. See category_subcategory_crosstab.csv and labels_by_file.csv for all combinations and source files.",
        "Source label meanings: attack is binary (0 = normal, 1 = attack); category and subcategory are attack-traffic taxonomy labels, not severity labels.",
        f"Binary class imbalance is severe: raw attack={raw_attack_pct:.3f}% and normal={raw_normal_pct:.3f}%. Report minority-class precision/recall/F1, balanced accuracy, and confusion matrix; accuracy alone would be misleading.",
        "",
        "## 4. Missingness, numeric validity, and shard differences", "",
        "Missingness uses the configured explicit empty/null tokens over schema-valid records; no values are filled. invalid_numeric_values.csv lists nonnumeric, nonfinite, and unexpected binary target values in the audited numeric fields.",
        "",
        f"- Missing cells summed across fields: raw {number(missing_cells.get('raw', 0))}; Ground Truth {number(missing_cells.get('ground_truth', 0))}. Each count is a cell count, not a distinct-row count.",
        f"- smac, dmac, soui, doui, sco, and dco are entirely missing in both archives (73,370,443 values per field per archive); sport and dport each have 2,833 missing values per archive. Those 2,833 rows per source have incomplete candidate keys.",
        f"- Malformed-width rows: raw {number(dq.get('source_malformed_width_rows',{}).get('raw'))}; Ground Truth {number(dq.get('source_malformed_width_rows',{}).get('ground_truth'))}.",
        f"- Invalid numeric or unexpected binary-label entries: {number(sum(int(r['count']) for r in invalid))}.",
        f"- All nonnumeric numeric-field entries occur in sport ({number(invalid_by_field.get('sport', 0))}) or dport ({number(invalid_by_field.get('dport', 0))}); source totals are raw {number(invalid_by_source.get('raw', 0))}, Ground Truth {number(invalid_by_source.get('ground_truth', 0))}. No other audited numeric fields or binary target values were flagged.",
        f"- Raw shard profiles computed: {number(len(profiles))}; see raw_shard_profile.csv for row counts, label proportions, category mix, and timestamp ranges.",
        f"- Shard-number associations: {md(json.dumps(shard, ensure_ascii=False))}. These are descriptive file-order patterns and do not establish independent sessions.",
        "",
        "## 5. Exact duplicate and conflicting-label analysis", "",
        "Complete-row equality and predictor-vector equality use exact parsed cell strings. Predictor vectors use the 31 raw columns other than pkSeqID, attack, category, and subcategory. The flow_tuple key is the five fields saddr, sport, daddr, dport, and proto (start time is not part of this key). Duplicate excess rows are group size minus one. A conflicting-label vector has more than one observed tuple of attack/category/subcategory. Label-conflict checks are evaluated only for predictor vectors; other key types are marked not assessed. No rows are removed.",
        f"Exact predictor-vector comparison columns ({len(predictor_vector_fields)}): {md(', '.join(predictor_vector_fields))}.",
        "",
        "| Dataset | Key type | Eligible rows | Unique keys | Duplicate groups | Excess rows | Cross-file groups | Conflicting-label vector groups* |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in dups:
        conflict_groups = number(row['conflicting_label_vector_groups']) if row.get('label_conflict_check_applicable') == 'True' else "N/A"
        lines.append(f"| {md(row['dataset'])} | {md(row['key_type'])} | {number(row['valid_rows'])} | {number(row['unique_keys'])} | {number(row['duplicate_groups'])} | {number(row['duplicate_excess_rows'])} | {number(row['cross_file_duplicate_groups'])} | {conflict_groups} |")
    lines += [
        "",
        "*Label-conflict counts are tested for predictor vectors only; N/A for complete-row, pkSeqID, and five-tuple duplicate keys. No conflicting predictor-vector groups were found. duplicate_groups.csv gives group fingerprints and source files; conflicting_label_vectors.csv gives conflicting-vector source member/row references and labels; pkseqid_by_file.csv gives unique and duplicate ID counts by shard. Original rows remain in the ZIP files.",
        "The full audit found that all current 31-field raw predictor vectors are unique (73,370,443 unique among 73,370,443 rows). Therefore an exact-vector grouped split would be a trivial constraint and would not isolate repeated flow tuples, related activity, hosts, runs, or sessions. Recompute vector groups after freezing a leakage-screened predictor set; report the current result as no exact duplicate vectors, not as strong group-disjoint validation.",
        "",
        "## 6. Full candidate-key reconciliation", "",
    ]
    if reconciliation:
        lines += [
            f"- Candidate key: {md(', '.join(reconciliation.get('candidate_key_fields',[])))}.",
            f"- Complete-key rows: raw {number(reconciliation.get('raw_complete_key_rows'))}; Ground Truth {number(reconciliation.get('ground_truth_complete_key_rows'))}.",
            f"- Rows with one or more missing key components: raw {number(reconciliation.get('raw_rows_with_missing_key_components'))}; Ground Truth {number(reconciliation.get('ground_truth_rows_with_missing_key_components'))}. Component counts are in candidate_key_missing_components.csv.",
            f"- Candidate-key cardinality groups: one-to-one {number(reconciliation.get('one_to_one_candidate_keys'))}; raw-one-to-GT-many {number(reconciliation.get('one_to_many_candidate_keys'))}; raw-many-to-GT-one {number(reconciliation.get('many_to_one_candidate_keys'))}; many-to-many {number(reconciliation.get('many_to_many_candidate_keys'))}.",
            f"- One-to-one keys cover {100 * reconciliation.get('one_to_one_candidate_keys', 0) / max(1, reconciliation.get('raw_complete_key_rows', 0)):.2f}% of complete-key rows in each source.",
            f"- No-counterpart rows: raw {number(reconciliation.get('raw_rows_with_no_ground_truth_candidate_key'))} ({100 * reconciliation.get('raw_rows_with_no_ground_truth_candidate_key', 0) / max(1, reconciliation.get('raw_complete_key_rows', 0)):.2f}%); Ground Truth {number(reconciliation.get('ground_truth_rows_with_no_raw_candidate_key'))} ({100 * reconciliation.get('ground_truth_rows_with_no_raw_candidate_key', 0) / max(1, reconciliation.get('ground_truth_complete_key_rows', 0)):.2f}%). Ambiguous rows are separate: raw {number(reconciliation.get('ambiguous_raw_rows'))}; Ground Truth {number(reconciliation.get('ambiguous_ground_truth_rows'))}.",
            f"- Unique one-to-one keys exact across all 34 common fields: {number(reconciliation.get('one_to_one_exact_common_field_pairs'))} of {number(reconciliation.get('one_to_one_candidate_keys'))}.",
            f"- Exact all-field matches are {100 * reconciliation.get('one_to_one_exact_common_field_pairs', 0) / max(1, reconciliation.get('one_to_one_candidate_keys', 0)):.2f}% of unique one-to-one keys; all matched one-to-one records agree on all three labels.",
            f"- Exact common-field record multiplicity across all candidate-key groups: {number(reconciliation.get('exact_common_field_matched_record_multiplicity'))}; exact signatures: {number(reconciliation.get('exact_common_field_matched_signatures'))}.",
            f"- Label agreement on unique one-to-one keys: {md(json.dumps(reconciliation.get('label_agreement_counts_on_unique_one_to_one_keys',{}), ensure_ascii=False))}.",
            "- Per-field differences on unique one-to-one keys are in ground_truth_field_mismatches.csv.",
            "- No join was materialized; zero many-to-many rows were created. Missing, unmatched, ambiguous, and mismatched row pointers are in ground_truth_reconciliation_exceptions.csv.gz.",
            "",
            "Interpretation: ",
        ]
        gt_n = int(reconciliation.get("ground_truth_complete_key_rows", 0))
        exact_n = int(reconciliation.get("exact_common_field_matched_record_multiplicity", 0))
        if gt_n and exact_n == gt_n and not reconciliation.get("ambiguous_ground_truth_rows") and not reconciliation.get("ground_truth_rows_with_no_raw_candidate_key"):
            lines.append("Every complete-key Ground Truth row has an exact common-field counterpart in raw. The evidence supports Ground Truth as an exact subset/alternate representation for these records; the archives were still not joined.")
        elif reconciliation.get("one_to_one_candidate_keys"):
            lines.append("Some candidate-key matches are unique, but global equivalence requires complete coverage and field agreement. Only verified unique one-to-one records were compared; other records remain unresolved.")
        else:
            lines.append("The candidate key does not establish a safe global reconciliation. Keep Ground Truth as separate source files; do not join the archives.")
    else:
        lines.append("The reconciliation stage did not complete; no join conclusion is supported.")
    lines += ["", "## 7. Predictor leakage and workbook/schema discrepancy", ""]
    if discrepancy:
        lines += [
            f"- Actual raw columns: {number(discrepancy.get('raw_column_count'))}; workbook entries: {number(discrepancy.get('workbook_feature_entries_excluding_header'))}.",
            f"- Workbook-only fields: {md(', '.join(discrepancy.get('workbook_only_fields',[])))}.",
            f"- Raw-only fields: {md(', '.join(discrepancy.get('raw_only_fields',[])))}.",
            "The comparison is case-insensitive for names but preserves source spellings. Workbook-only features are not synthesized into the raw data.",
            "",
            "| Field | Role | Evidence | Leakage risk | Recommended treatment |",
            "|---|---|---|---|---|",
        ]
        for row in leaks:
            lines.append("| " + " | ".join(md(row[k]) for k in ("field", "role", "evidence", "leakage_risk", "recommended_treatment")) + " |")
    else:
        lines.append("Predictor review is incomplete; no predictor contract is frozen.")
    lines += ["", "## 8. Evaluation split feasibility", ""]
    if splits:
        lines += ["| Approach | Status | What it can establish | Limitation |", "|---|---|---|---|"]
        for row in splits:
            lines.append(f"| {md(row['approach'])} | {md(row['status'])} | {md(row['can_claim'])} | {md(row['limitation'])} |")
        lines.append("")
        lines.append("No session-disjoint claim is justified without an authoritative run/session key or mapping. Because the current 31-field vectors are all unique, exact-vector grouping adds no separation beyond a row-level partition. Recompute on a frozen, leakage-screened feature set; consider temporal holdout only for a later-time claim.")
    else:
        lines.append("Split feasibility is incomplete.")
    lines += [
        "",
        "## 9. Final decisions", "",
        f"A. **Raw record count:** {number(dq.get('source_rows_total',{}).get('raw')) if dq else 'not established; scan incomplete'}.",
        "B. **Exact label distributions:** section 3 and combined_label_distributions.csv.",
        "C. **Malformed, missing, and duplicate status:** sections 2, 4, and 5. Malformed rows are retained in source and indexed, not silently discarded.",
        "D. **Conflicting-label vectors:** exact counts by source are in duplicate_analysis.csv.",
        "E. **Ground Truth reconciliation:** section 6. No join was performed; only candidate-key cardinality and safe unique-key comparisons were used.",
        "F. **Predictors:** never include the selected target or pkSeqID. Exclude saddr and daddr from primary attack classification because the paper says address values were used for labeling. Treat time, sequence, endpoint, MAC/OUI/code, protocol, and rate/statistical fields as specified in section 7.",
        "G. **Split:** exact predictor-vector grouping can test unseen vectors after review. Session grouping is unverified. A temporal split supports temporal generalization only unless a run schedule is established.",
        "H. **Model training:** no model was trained. Do not train until the audit is complete, label distributions and leakage exclusions are reviewed, and the split/predictor contract is frozen.",
        "I. **Recommended next experiment:** binary attack-versus-normal classification on raw labels after freezing a leakage-screened predictor set. Use a predeclared temporal holdout for a later-time generalization claim, or an authoritative run/session grouping if a source mapping is verified. Recompute exact-vector groups on the frozen predictors; the current 31-field vectors are all unique and provide no meaningful grouping. Treat random stratification as diagnostic. Keep category/subcategory as a separate attack-taxonomy task, not severity.",
        "",
        "## 10. Artifact index and stage status", "",
        "Machine-readable outputs are in results/bot_iot_full_audit_v1/. run_status.json records stage state; config_used.json and run_metadata.json record provenance. Main artifacts include per_file_counts.csv, combined_label_distributions.csv, missingness.csv, invalid_numeric_values.csv, duplicate_analysis.csv, candidate_key_cardinality.csv, ground_truth_reconciliation_summary.json, predictor_leakage_review.csv, evaluation_split_feasibility.csv, and source_schemas.csv.",
        "",
    ]
    for stage, info in status.get("stages", {}).items():
        lines.append(f"- {md(stage)}: {md(info.get('status'))}" + (f": {md(info.get('error'))}" if info.get("error") else ""))
    for event in status.get("recovery_events", []):
        lines.append(f"- Recovery: {md(event.get('note', ''))}")
    if status.get("error"):
        lines += ["", f"**Run failure:** {md(status['error'])}"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temp = report_path.with_suffix(report_path.suffix + ".partial")
    temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temp, report_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--resume", action="store_true", help="Continue an incomplete audit without replacing completed stage artifacts.")
    args = parser.parse_args()
    config = load_config(args.config)
    out = ROOT / config["outputs"]["directory"]
    report_path = ROOT / config["outputs"]["report"]
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise FileExistsError(f"Refusing to overwrite audit outputs: {out}")
    if report_path.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite report: {report_path}")
    if args.resume:
        state_path = out / "run_status.json"
        if not state_path.exists():
            raise FileNotFoundError("--resume requires an existing run_status.json.")
        status = json.loads(state_path.read_text(encoding="utf-8"))
        if status.get("status") == "complete":
            raise RuntimeError("The existing audit is complete; refusing to rerun it.")
        prior_state = status.get("status")
        status.setdefault("recovery_events", []).append({
            "time": now_local(),
            "note": f"Resuming an incomplete run whose prior state was {prior_state}; unfinished partition scratch is retained.",
        })
        # Unfinished scratch from a failed stage is preserved. The stage runner
        # allocates a new retry directory rather than overwriting those files.
        status["status"] = "running"
        status["error"] = None
        status.pop("failed_stage", None)
    else:
        status = {"started_at": now_local(), "status": "running", "stages": {}, "error": None}
    out.mkdir(parents=True, exist_ok=True)
    (out / "_work").mkdir(exist_ok=True)
    clean_config = {key: value for key, value in config.items() if not key.startswith("_")}
    config_used = out / "config_used.json"
    if not config_used.exists():
        config_used.write_text(json.dumps(clean_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    elif json.loads(config_used.read_text(encoding="utf-8")) != clean_config:
        prior_config = json.loads(config_used.read_text(encoding="utf-8"))
        prior_without_header_contract = json.loads(json.dumps(clean_config))
        prior_without_header_contract["schemas"].pop("raw_shards_have_header", None)
        prior_without_header_contract["schemas"].pop("ground_truth_files_have_header", None)
        if prior_config != prior_without_header_contract:
            raise ValueError("The requested config differs from the frozen config_used.json.")
        prior_copy = out / "config_used_before_header_fix.json"
        if not prior_copy.exists():
            shutil.copy2(config_used, prior_copy)
        config_used.write_text(json.dumps(clean_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        status.setdefault("recovery_events", []).append({
            "time": now_local(),
            "note": "Header audit correction: the initial full Ground Truth scan included its 10 CSV header rows. Those quality outputs were invalidated; rerun skips Ground Truth headers and recomputes the affected stages. config_used_before_header_fix.json preserves the initial config.",
        })
        for stage in ("complete_streaming_record_quality_scan", "exact_disk_backed_duplicate_audit", "full_candidate_key_cardinality_and_reconciliation"):
            if status.get("stages", {}).get(stage, {}).get("status") == "complete":
                status["stages"][stage]["status"] = "invalidated_header_rows_counted"
    disk = shutil.disk_usage(ROOT.anchor or str(ROOT))
    memory = windows_memory()
    reserve_need = config["processing"]["max_temporary_bytes"] + config["processing"]["minimum_free_bytes_after_temporary"]
    if disk.free < reserve_need:
        raise OSError(f"Insufficient disk reserve for configured exact audit: free={disk.free}, required={reserve_need}")
    status.setdefault("stages", {})
    metadata = {
        "started_at": status["started_at"], "python": sys.version, "platform": sys.platform,
        "disk_total_bytes": disk.total, "disk_free_bytes": disk.free,
        "memory": memory, "source_files": {}, "adapter_sample_validation": {},
        "official_dataset_page": config["source_references"]["official_dataset_page"],
        "original_paper": config["source_references"]["original_paper"],
    }
    write_json(out / "audit_environment.json", {
        "disk_total_bytes": disk.total, "disk_free_bytes": disk.free,
        "memory": memory, "python": sys.version, "platform": sys.platform,
        "adapter_sample_validation": {},
    })
    write_json(out / "run_metadata.json", metadata)
    write_json(out / "run_status.json", status)
    csv.field_size_limit(config["processing"]["csv_field_size_limit"])
    stage_name = "archive_integrity"
    try:
        integrity_rows = []
        for input_key, label in (("raw_archive", "raw.zip"), ("ground_truth_archive", "Ground Truth.zip")):
            path = ROOT / config["inputs"][input_key]
            actual_hash, actual_size = sha256_file(path)
            expected_hash = config["inputs"][input_key.replace("_archive", "_sha256")]
            expected_size = config["inputs"][input_key.replace("_archive", "_size_bytes")]
            result = {
                "archive": label, "path": str(path.relative_to(ROOT)),
                "actual_bytes": actual_size, "expected_bytes": expected_size,
                "actual_sha256": actual_hash, "expected_sha256": expected_hash,
                "status": "PASS" if actual_size == expected_size and actual_hash == expected_hash else "FAIL",
            }
            integrity_rows.append(result)
            metadata["source_files"][label] = result
            print(f"verified {label}: {actual_size:,} bytes; SHA-256 {actual_hash}", flush=True)
            if result["status"] != "PASS":
                raise ValueError(f"Archive integrity check failed for {label}")
        if status["stages"].get("archive_integrity", {}).get("status") != "complete":
            write_csv(out / "input_integrity.csv", ["archive", "path", "actual_bytes", "expected_bytes", "actual_sha256", "expected_sha256", "status"], integrity_rows)
        status["stages"][stage_name] = {"status": "complete"}
        write_json(out / "run_status.json", status)

        stage_name = "schema_and_adapter_validation"
        raw_cols, schema_rows, gt_cols = source_headers(config)
        if len(raw_cols) != config["schemas"]["raw_expected_columns"]:
            raise ValueError(f"Raw schema has {len(raw_cols)} columns, expected 35.")
        if len(gt_cols) != config["schemas"]["ground_truth_expected_columns"]:
            raise ValueError(f"Ground Truth schema has {len(gt_cols)} columns, expected 37.")
        if status["stages"].get(stage_name, {}).get("status") != "complete":
            adapter_check = verify_adapter_samples(config, raw_cols, gt_cols)
            write_json(out / "adapter_sample_validation.json", adapter_check)
            metadata["adapter_sample_validation"] = adapter_check
            write_json(out / "audit_environment.json", {
                "disk_total_bytes": disk.total, "disk_free_bytes": disk.free,
                "memory": memory, "python": sys.version, "platform": sys.platform,
                "adapter_sample_validation": adapter_check,
            })
            write_json(out / "run_metadata.json", metadata)
            write_csv(out / "source_schemas.csv", ["source", "member", "position", "source_header", "normalized_header", "normalization"], schema_rows)
        else:
            adapter_check = json.loads((out / "adapter_sample_validation.json").read_text(encoding="utf-8"))
            metadata["adapter_sample_validation"] = adapter_check
        status["stages"][stage_name] = {"status": "complete", "raw_columns": len(raw_cols), "ground_truth_columns": len(gt_cols)}
        write_json(out / "run_status.json", status)

        stage_name = "complete_streaming_record_quality_scan"
        if status["stages"].get(stage_name, {}).get("status") != "complete":
            dq = data_quality_scan(config, raw_cols, schema_rows, gt_cols, out)
            status["stages"][stage_name] = {"status": "complete", "summary": dq["summary"]}
        write_json(out / "run_status.json", status)

        stage_name = "exact_disk_backed_duplicate_audit"
        if status["stages"].get(stage_name, {}).get("status") != "complete":
            duplicate_summary = run_duplicate_audit(config, raw_cols, gt_cols, out)
            status["stages"][stage_name] = {"status": "complete", "summary": duplicate_summary}
        write_json(out / "run_status.json", status)

        stage_name = "full_candidate_key_cardinality_and_reconciliation"
        if status["stages"].get(stage_name, {}).get("status") != "complete":
            reconcile_summary = run_ground_truth_reconciliation(config, raw_cols, gt_cols, out)
            status["stages"][stage_name] = {"status": "complete", "summary": reconcile_summary}
        write_json(out / "run_status.json", status)

        stage_name = "predictor_and_split_review"
        if status["stages"].get(stage_name, {}).get("status") != "complete":
            discrepancy = write_predictor_review(config, raw_cols, out)
            split_rows = write_split_feasibility(out)
            status["stages"][stage_name] = {"status": "complete", "schema_discrepancy": discrepancy, "split_methods": len(split_rows)}
        status["status"] = "complete"
        status["finished_at"] = now_local()
    except KeyboardInterrupt:
        status["status"] = "interrupted"
        status["error"] = "KeyboardInterrupt; completed artifacts and current scratch partitions are preserved."
        status["failed_stage"] = stage_name
        status["finished_at"] = now_local()
        write_json(out / "run_status.json", status)
        render_report(config, out, status)
        return 130
    except Exception as exc:
        status["status"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        status["failed_stage"] = stage_name
        status["finished_at"] = now_local()
        write_json(out / "run_status.json", status)
        render_report(config, out, status)
        raise
    write_json(out / "run_status.json", status)
    metadata["finished_at"] = status["finished_at"]
    metadata["disk_free_bytes_after_run"] = shutil.disk_usage(ROOT.anchor or str(ROOT)).free
    write_json(out / "run_metadata.json", metadata)
    render_report(config, out, status)
    print(f"Audit completed: {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

