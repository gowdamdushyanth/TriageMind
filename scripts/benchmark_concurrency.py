"""Measure concurrent save/read behavior against temporary SQLite databases."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import tempfile
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/performance_concurrency_v1.json"
sys.path.insert(0, str(ROOT))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_profile(workers: int, operations_per_worker: int, temp_root: Path) -> dict:
    from src.database.db_manager import DatabaseManager
    from src.triage.models import ExtractedIOCs, TriageReport
    from benchmark_system import ProcessRssSampler

    db_path = temp_root / f"concurrency_{workers}_workers.sqlite3"
    database = DatabaseManager(db_path=db_path)
    latencies = []
    failures = []

    def operation(worker_id: int, sequence: int) -> float:
        incident_id = f"SYNTH-{workers}-{worker_id}-{sequence}"
        report = TriageReport(
            incident_id=incident_id,
            title="Synthetic concurrency benchmark fixture",
            category="Benchmark",
            log_source="Synthetic fixture",
            severity="Informational",
            confidence_score=0.0,
            summary="Synthetic row for local database throughput measurement.",
            observed_evidence=["synthetic benchmark only"],
            ai_hypotheses=[],
            mitre_mappings=[],
            recommended_actions=[],
            limitations=["Not a research result or real incident."],
            raw_logs="synthetic fixture",
            iocs=ExtractedIOCs(),
        )
        start = time.perf_counter()
        saved = database.save_incident(report)
        retrieved = database.get_incident_by_id(incident_id) if saved else None
        elapsed = time.perf_counter() - start
        if not saved or retrieved is None or retrieved["incident_id"] != incident_id:
            failures.append(incident_id)
        return elapsed

    tasks = [(worker, seq) for worker in range(workers) for seq in range(operations_per_worker)]
    rss_sampler = ProcessRssSampler()
    rss_sampler.start()
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    tracemalloc.start()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        latencies = list(pool.map(lambda pair: operation(*pair), tasks))
    _, peak_python_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss = rss_sampler.finish()
    wall_seconds = time.perf_counter() - wall_start
    cpu_seconds = time.process_time() - cpu_start
    if failures:
        raise RuntimeError(f"Database benchmark lost {len(failures)} rows; first={failures[0]}")

    import sqlite3
    connection = sqlite3.connect(db_path)
    try:
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        rows = int(connection.execute("SELECT COUNT(*) FROM incidents").fetchone()[0])
    finally:
        connection.close()
    expected = workers * operations_per_worker
    if integrity != "ok" or rows != expected:
        raise RuntimeError(f"Temporary SQLite integrity/count check failed: {integrity}, {rows}/{expected}")
    return {
        "workers": workers,
        "operations_per_worker": operations_per_worker,
        "save_read_operations": expected,
        "wall_seconds": wall_seconds,
        "throughput_operations_per_second": expected / wall_seconds if wall_seconds else None,
        "cpu_seconds": cpu_seconds,
        "cpu_seconds_per_operation": cpu_seconds / expected,
        "latency_ms_median": statistics.median(latencies) * 1000,
        "latency_ms_p95": float(np.percentile(latencies, 95, method="linear") * 1000),
        "latency_ms_max": max(latencies) * 1000,
        "python_allocation_peak_bytes": int(peak_python_bytes),
        "process_rss_baseline_bytes": rss["baseline_bytes"],
        "process_rss_peak_bytes_sampled": rss["peak_bytes"],
        "process_rss_peak_delta_bytes_sampled": rss["peak_delta_bytes"],
        "process_rss_sampling_method": rss["method"],
        "sqlite_rows_verified": rows,
        "sqlite_integrity_check": integrity,
        "database_bytes": db_path.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    output_dir = args.output_dir or ROOT / config["output_directory"]
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with tempfile.TemporaryDirectory(prefix="triagemind_concurrency_") as folder:
        temp_root = Path(folder)
        for workers in config["worker_counts"]:
            results.append(run_profile(
                int(workers), int(config["operations_per_worker"]), temp_root
            ))
    (output_dir / "concurrency_summary.json").write_text(json.dumps({
        "benchmark_id": config["benchmark_id"],
        "status": "executed_temporary_database_only",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": sha256_file(CONFIG_PATH),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "hardware": {
            "platform": sys.platform,
            "python": sys.version.split()[0],
            "logical_cpu_count": __import__("os").cpu_count(),
        },
        "database_scope": "Temporary directories; no project incident database accessed.",
        "measurement_limitations": [
            "Synthetic single-process thread concurrency against one local SQLite file; not a multi-process or multi-host load test.",
            "Latency is per save-plus-read pair, not Streamlit request latency.",
            "Python allocation peak excludes much native SQLite and OS memory; RSS is not separately sampled in this concurrency runner.",
        ],
        "profiles": results,
    }, indent=2), encoding="utf-8")
    pd = __import__("pandas")
    pd.DataFrame(results).to_csv(output_dir / "concurrency_measurements.csv", index=False)
    print(pd.DataFrame(results).to_string(index=False))
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    main()
