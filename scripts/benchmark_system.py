"""Repeatable local TriageMind component benchmark (Gemini calls disabled).

Pass an authorized log fixture with --log-file. Optional flow inference reads a
bounded prefix of --flow-csv. Semantic ATT&CK retrieval runs only when requested
and forces Hugging Face offline mode. All SQLite writes target a fresh database
inside the new benchmark output directory, never the application's database.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
from ctypes import wintypes
import json
import os
import platform
import statistics
import sys
import threading
import time
import tracemalloc
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "performance_benchmark.json"
sys.path.insert(0, str(ROOT))


class ProcessRssSampler:
    def __init__(self):
        self._reader = None
        self.method = "unavailable"
        try:
            import psutil
            self._process = psutil.Process()
            self._reader = lambda: int(self._process.memory_info().rss)
            self.method = "psutil_rss"
        except (ImportError, OSError):
            self._process = None
            self._configure_platform_reader()
        self.available = self._reader is not None
        self.peak = None
        self.baseline = None
        self._stop = threading.Event()
        self._thread = None

    def _configure_platform_reader(self):
        if os.name == "nt":
            try:
                class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                    _fields_ = [
                        ("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                kernel32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
                psapi = ctypes.WinDLL("psapi.dll", use_last_error=True)
                kernel32.GetCurrentProcess.restype = wintypes.HANDLE
                psapi.GetProcessMemoryInfo.argtypes = [
                    wintypes.HANDLE,
                    ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                    wintypes.DWORD,
                ]
                psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

                def windows_working_set():
                    counters = PROCESS_MEMORY_COUNTERS()
                    counters.cb = ctypes.sizeof(counters)
                    ok = psapi.GetProcessMemoryInfo(
                        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
                    )
                    if not ok:
                        raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
                    return int(counters.WorkingSetSize)

                self._reader = windows_working_set
                self.method = "windows_psapi_working_set"
                return
            except (AttributeError, OSError):
                pass

        statm = Path("/proc/self/statm")
        if statm.is_file():
            page_size = os.sysconf("SC_PAGE_SIZE")
            self._reader = lambda: int(statm.read_text().split()[1]) * page_size
            self.method = "proc_statm_rss"

    def _sample(self):
        while not self._stop.is_set():
            try:
                value = int(self._reader())
                self.peak = value if self.peak is None else max(self.peak, value)
            except Exception:
                pass
            self._stop.wait(0.01)

    def start(self):
        if self.available:
            try:
                self.baseline = int(self._reader())
                self.peak = self.baseline
            except Exception:
                self.available = False
                self.method = "unavailable"
                return
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()

    def finish(self):
        if self._thread:
            self._stop.set()
            self._thread.join()
        return {
            "baseline_bytes": self.baseline,
            "peak_bytes": self.peak,
            "peak_delta_bytes": (
                max(0, self.peak - self.baseline)
                if self.peak is not None and self.baseline is not None else None
            ),
            "method": self.method,
            "available": self.available,
        }


def measure(name, operation, warmups, repetitions, input_bytes=None, row_count=None):
    for _ in range(warmups):
        operation()
    times = []
    cpu_times = []
    python_peaks = []
    sampler = ProcessRssSampler()
    sampler.start()
    for _ in range(repetitions):
        tracemalloc.start()
        tracemalloc.reset_peak()
        cpu_start = time.process_time()
        start = time.perf_counter()
        operation()
        times.append(time.perf_counter() - start)
        cpu_times.append(time.process_time() - cpu_start)
        _, peak = tracemalloc.get_traced_memory()
        python_peaks.append(int(peak))
        tracemalloc.stop()
    rss = sampler.finish()
    wall_total = sum(times)
    cpu_total = sum(cpu_times)
    return {
        "stage": name,
        "warmups": warmups,
        "repetitions": repetitions,
        "latency_seconds_median": float(statistics.median(times)),
        "latency_seconds_mean": float(statistics.mean(times)),
        "latency_seconds_stddev": float(statistics.stdev(times)) if len(times) > 1 else 0.0,
        "latency_seconds_p95": float(np.percentile(times, 95, method="linear")),
        "latency_seconds_min": float(min(times)),
        "latency_seconds_max": float(max(times)),
        "cpu_seconds_total": float(cpu_total),
        "cpu_seconds_mean_per_operation": float(cpu_total / len(times)) if times else None,
        "cpu_percent_of_one_logical_core": float(100.0 * cpu_total / wall_total) if wall_total else None,
        "peak_python_allocated_bytes": max(python_peaks) if python_peaks else None,
        "process_rss_baseline_bytes": rss["baseline_bytes"],
        "process_rss_peak_bytes_sampled": rss["peak_bytes"],
        "process_rss_peak_delta_bytes_sampled": rss["peak_delta_bytes"],
        "process_rss_sampling_method": rss["method"],
        "process_rss_sampling_available": rss["available"],
        "input_bytes": input_bytes,
        "row_count": row_count,
    }, times


def hardware_info() -> dict:
    memory_source = "unavailable"
    try:
        import psutil
        total_ram = int(psutil.virtual_memory().total)
        logical_cpus = int(psutil.cpu_count(logical=True))
        memory_source = "psutil"
    except (ImportError, OSError):
        total_ram = windows_total_physical_memory()
        memory_source = "windows_GlobalMemoryStatusEx" if total_ram is not None else "unavailable"
        logical_cpus = os.cpu_count()
    return {
        "platform": platform.platform(),
        "python": sys.version,
        "processor": platform.processor() or None,
        "logical_cpu_count": logical_cpus,
        "total_ram_bytes": total_ram,
        "total_ram_source": memory_source,
    }


def windows_total_physical_memory() -> int | None:
    if os.name != "nt":
        return None
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        kernel32 = ctypes.WinDLL("kernel32.dll", use_last_error=True)
        kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
        kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        return int(status.ullTotalPhys) if kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
    except (AttributeError, OSError):
        return None


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def installed_versions() -> dict[str, str | None]:
    packages = {
        "numpy": "numpy",
        "pandas": "pandas",
        "scikit_learn": "scikit-learn",
        "streamlit": "streamlit",
        "sentence_transformers": "sentence-transformers",
        "faiss": "faiss-cpu",
        "torch": "torch",
        "psutil": "psutil",
    }
    versions = {}
    for key, distribution in packages.items():
        try:
            versions[key] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            versions[key] = None
    return versions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--flow-csv", type=Path)
    parser.add_argument("--include-semantic-retrieval", action="store_true")
    parser.add_argument("--warmups", type=int)
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.warmups is not None and args.warmups < 0:
        raise ValueError("Warmups cannot be negative.")
    if args.repetitions is not None and args.repetitions < 1:
        raise ValueError("Repetitions must be positive.")

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    warmups = config["warmup_runs"] if args.warmups is None else args.warmups
    repetitions = config["measured_repetitions"] if args.repetitions is None else args.repetitions
    output_dir = args.output_dir or ROOT / config["output_directory"]
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty benchmark directory: {output_dir}")
    run_started_utc = datetime.now(timezone.utc).isoformat()

    log_path = args.log_file.resolve()
    if not log_path.is_file():
        raise FileNotFoundError(log_path)
    base_logs = log_path.read_text(encoding="utf-8", errors="replace")
    flow_path = args.flow_csv.resolve() if args.flow_csv else None
    if flow_path and not flow_path.is_file():
        raise FileNotFoundError(flow_path)

    from src.triage.parser import LogTriageParser
    from src.database.db_manager import DatabaseManager

    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = output_dir / "benchmark.sqlite3"
    setup_start = time.perf_counter()
    database = DatabaseManager(db_path=db_path)
    db_setup_seconds = time.perf_counter() - setup_start
    stages = []
    stage_times = {}
    log_profiles = []

    for multiplier in config.get("log_size_multipliers", [1]):
        logs = base_logs * int(multiplier)
        input_bytes = len(logs.encode("utf-8"))
        line_count = len(logs.splitlines())
        profile = f"{int(multiplier)}x"
        log_profiles.append({"profile": profile, "bytes": input_bytes, "lines": line_count})
        for stage_name, operation in (
            ("ioc_extraction", lambda text=logs: LogTriageParser.extract_iocs(text)),
            ("offline_log_analysis", lambda text=logs: LogTriageParser.analyze_offline(
                title="Benchmark fixture", category="Unclassified",
                log_source="synthetic benchmark fixture", logs=text,
            )),
        ):
            row, times = measure(
                f"{stage_name}_{profile}", operation, warmups, repetitions,
                input_bytes=input_bytes, row_count=line_count,
            )
            row["input_profile"] = profile
            stages.append(row)
            stage_times[row["stage"]] = times

        db_report = LogTriageParser.analyze_offline(
            title="Benchmark fixture", category="Unclassified",
            log_source="synthetic benchmark fixture", logs=logs,
        )
        db_report.incident_id = f"BENCHMARK-LOCAL-{profile}"
        for stage_name, operation in (
            ("sqlite_save", lambda report=db_report: database.save_incident(report)),
            ("sqlite_read", lambda report=db_report: database.get_incident_by_id(report.incident_id)),
        ):
            row, times = measure(
                f"{stage_name}_{profile}", operation, warmups, repetitions,
                input_bytes=input_bytes, row_count=1,
            )
            row["input_profile"] = profile
            stages.append(row)
            stage_times[row["stage"]] = times

    classifier_setup_seconds = None
    flow_input_info = None
    classifier = None
    flow_frames = []
    if flow_path:
        from src.triage.network_classifier import load_attack_classifier, predict_attack_categories
        setup_start = time.perf_counter()
        classifier = load_attack_classifier()
        classifier_setup_seconds = time.perf_counter() - setup_start
        import pandas as pd
        requested_sizes = config.get("flow_inference_row_sizes", [config["flow_inference_max_rows"]])
        max_rows = max(int(value) for value in requested_sizes)
        flow_source = pd.read_csv(flow_path, nrows=max_rows)
        for requested in requested_sizes:
            flow_frame = flow_source.iloc[:int(requested)].copy()
            flow_frames.append({"requested_rows": int(requested), "actual_rows": int(len(flow_frame))})
            if flow_frame.empty:
                raise ValueError(f"No flow rows available for benchmark size {requested}.")
            row, times = measure(
                f"ml_classification_{len(flow_frame)}rows",
                lambda frame=flow_frame: predict_attack_categories(classifier, frame),
                warmups, repetitions, input_bytes=flow_path.stat().st_size,
                row_count=len(flow_frame),
            )
            row["input_profile"] = f"{len(flow_frame)}rows"
            stages.append(row)
            stage_times[row["stage"]] = times
        flow_input_info = {
            "path": str(flow_path), "file_bytes": flow_path.stat().st_size,
            "sha256": sha256_file(flow_path), "row_profiles": flow_frames,
        }

    retriever = None
    retrieval_setup_seconds = None
    corpus_path = ROOT / "mitre/enterprise-attack.json"
    if args.include_semantic_retrieval:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        setup_start = time.perf_counter()
        from src.triage.mitre_retrieval import MitreRetriever
        retriever = MitreRetriever()
        retrieval_setup_seconds = time.perf_counter() - setup_start
        base_query = f"Incident category: Unclassified\nLog evidence:\n{base_logs}"
        row, times = measure(
            "semantic_retrieval_base_log", lambda: retriever.retrieve(
                base_query, top_k=config["retrieval"]["top_k"],
                method=config["retrieval"]["method"],
            ), warmups, repetitions, input_bytes=len(base_logs.encode("utf-8")),
            row_count=len(base_logs.splitlines()),
        )
        row["input_profile"] = "1x"
        stages.append(row)
        stage_times[row["stage"]] = times

    for multiplier in config.get("log_size_multipliers", [1]):
        logs = base_logs * int(multiplier)
        profile = f"{int(multiplier)}x"
        input_bytes = len(logs.encode("utf-8"))

        def local_end_to_end(text=logs, profile_name=profile):
            triage_report = LogTriageParser.analyze_offline(
                title="Benchmark fixture", category="Unclassified",
                log_source="synthetic benchmark fixture", logs=text,
            )
            if retriever is not None:
                triage_report.mitre_mappings = retriever.retrieve(
                    f"Incident category: Unclassified\nLog evidence:\n{text}",
                    top_k=config["retrieval"]["top_k"], method=config["retrieval"]["method"],
                )
            triage_report.incident_id = f"BENCHMARK-E2E-{profile_name}"
            database.save_incident(triage_report)
            database.get_incident_by_id(triage_report.incident_id)

        row, times = measure(
            f"local_end_to_end_no_gemini_{profile}", local_end_to_end,
            warmups, repetitions, input_bytes=input_bytes, row_count=len(logs.splitlines()),
        )
        row["input_profile"] = profile
        stages.append(row)
        stage_times[row["stage"]] = times

    raw_path = output_dir / "benchmark_measurements.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as stream:
        fields = list(stages[0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(stages)
    db_size = db_path.stat().st_size if db_path.exists() else 0
    model_path = ROOT / "models/unsw_nb15_multiclass/random_forest.joblib"
    report = {
        "benchmark_id": config["benchmark_id"],
        "status": "measured_local_components",
        "started_utc": run_started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware_info(),
        "software": {
            "python": sys.version,
            "os": platform.platform(),
            "package_versions": installed_versions(),
        },
        "configuration": {
            "warmups": warmups, "repetitions": repetitions,
            "percentile_method": config.get("percentile_method", "linear"),
            "seed_metadata": config.get("seed_metadata", 42),
            "semantic_retrieval_included": bool(retriever),
            "gemini_api_called": False,
        },
        "inputs": {
            "log_fixture": {
                "path": str(log_path), "bytes": log_path.stat().st_size,
                "sha256": sha256_file(log_path), "synthetic": bool(config.get("synthetic_log_fixture", False)),
                "profiles": log_profiles,
            },
            "flow_fixture": flow_input_info,
            "saved_classifier": {
                "path": str(model_path),
                "sha256": sha256_file(model_path) if model_path.is_file() else None,
            },
            "attack_corpus": {
                "path": str(corpus_path),
                "sha256": sha256_file(corpus_path) if retriever and corpus_path.is_file() else None,
            },
            "sqlite_database": {"path": str(db_path), "bytes_after_run": db_size},
        },
        "source_hashes": {
            "benchmark_config_sha256": sha256_file(CONFIG),
            "benchmark_script_sha256": sha256_file(Path(__file__).resolve()),
        },
        "setup_seconds": {
            "sqlite_initialization": db_setup_seconds,
            "classifier_load": classifier_setup_seconds,
            "semantic_retriever_initialization_and_index_build": retrieval_setup_seconds,
        },
        "measurement_statistics": [
            "Median, arithmetic mean, sample standard deviation, P95 using the configured numpy percentile method, minimum and maximum are recorded per stage.",
            "CPU time is measured with time.process_time; very short stage CPU estimates may be quantized by platform timer resolution.",
            "Process RSS is sampled with psutil, Windows PSAPI, or /proc; sampling can miss short transient peaks.",
            "tracemalloc reports Python allocations and excludes most native-library allocations.",
        ],
        "measurements_csv": str(raw_path),
        "gemini_api_latency": "not measured; external paid call requires explicit approval",
        "limitations": [
            "This measures local Python functions, not Streamlit browser rendering, concurrent users, or production deployment throughput.",
            "Log size profiles repeat a synthetic fixture and are workload scaling checks, not realistic incident distributions.",
            "Local end-to-end latency excludes Gemini and includes only locally available stages.",
            "A single-machine microbenchmark is descriptive, not a comparative performance claim.",
        ],
    }
    (output_dir / "benchmark_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "output_dir": str(output_dir),
        "measurement_count": len(stages),
        "stages": [row["stage"] for row in stages],
        "process_rss_method": stages[0]["process_rss_sampling_method"],
        "gemini_api_called": False,
    }, indent=2))


if __name__ == "__main__":
    main()
