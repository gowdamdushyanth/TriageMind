# System Performance Benchmark Protocol

## Existing coverage

Before this phase, no dedicated repeatable benchmark script was present. The application uses a local parser/IOC extractor, a saved UNSW Random Forest, local ATT&CK retrieval, Gemini API generation, and SQLite storage. Those stages have different startup and per-request costs and must be reported separately.

## Executed local microbenchmark

`configs/performance_benchmark.json` fixes three warmups, 30 repetitions, a 1,000-row inference cap, semantic top-5 retrieval, and a unique output folder. `scripts/benchmark_system.py` accepts an authorized log fixture and optional compatible flow CSV. It measures:

- IOC extraction and offline log analysis;
- saved classifier inference when `--flow-csv` is provided;
- local semantic ATT&CK retrieval only when `--include-semantic-retrieval` is provided;
- SQLite save and read using a new benchmark database in the output folder;
- local end-to-end parser/retrieval/database work without Gemini.

Every measured stage records median, p95, min/max latency, CPU seconds, CPU use as a share of one logical core, Python allocation peak, optional sampled process RSS, input byte size, row count, warmups and repetitions. Model/retriever startup is recorded separately from steady-state calls. Machine-readable rows go to `benchmark_measurements.csv`; hardware, software, fixture references, setup times and caveats go to `benchmark_summary.json`. Existing app SQLite data are never opened for writes, and the script refuses to overwrite a non-empty output directory.

The local benchmark ran twice, each with three warmups and 30 repetitions, against a deterministic **synthetic** 253-byte log fixture at `data/benchmark/triagemind_microbenchmark_fixture.log` (SHA-256 `bf967b5565e9f2e172226afb32c8e636a847d37d56610cfc4464cd851adad5e3`) and the first 1,000 rows of the existing public UNSW-NB15 test CSV (SHA-256 `734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559`). The second run enabled semantic retrieval using a locally cached embedding model with Hugging Face/Transformers offline flags. No external request or Gemini call was made. The primary output is `results/performance_benchmark_retrieval_v1/`; the no-retrieval run is in `results/performance_benchmark_v1/`.

| Stage (retrieval-enabled run) | Median | P95 | Notes |
|---|---:|---:|---|
| IOC extraction | 0.070 ms | 0.084 ms | 253-byte synthetic log |
| Offline log analysis | 0.263 ms | 0.485 ms | 253-byte synthetic log |
| SQLite save | 8.60 ms | 11.96 ms | Fresh benchmark-only SQLite database |
| SQLite read | 0.879 ms | 1.707 ms | One report row |
| Saved classifier inference | 368 ms | 385 ms | First 1,000 rows of official UNSW test CSV |
| Semantic ATT&CK retrieval | 33.0 ms | 36.2 ms | Top five, warmed local model; setup/index build took 88.91 s |
| Local end-to-end, no Gemini | 51.8 ms | 79.5 ms | Synthetic log, retrieval, and benchmark SQLite |

This is a machine-specific component microbenchmark, not an application-load or production-throughput claim. The fixture is intentionally synthetic and small. `psutil` was unavailable, so process RSS and total RAM were not measured; `tracemalloc` covers Python allocations only. CPU timing for very short stages is quantized/coarse on this host and should not be used as a precise per-stage CPU estimate. The files contain hardware/software details and raw repetitions.

The semantic retrieval option sets Hugging Face/Transformers offline flags before model initialization. If the embedding model is not cached locally, the run fails without downloading it. `psutil` is optional for RSS and total RAM reporting; the task does not install it. When unavailable, the JSON/CSV records that RSS was not sampled. `tracemalloc` measures Python allocations, not all native-library memory, so do not describe it as total process memory.

## Enhanced benchmark v2 (2026-12-05)

The benchmark script and config were extended to record process RSS (psutil, Windows PSAPI working set, or `/proc` fallback), total physical RAM where available, median/mean/sample standard deviation/P95/min/max latency, CPU time, Python allocation peak, warmups/repetitions, fixture sizes, package versions, input hashes, setup timing, and source hashes. The Windows PSAPI and `GlobalMemoryStatusEx` fallbacks were exercised successfully on this host. The isolated run is `results/performance_benchmark_v2/` and contains 18 stage rows.

This run used three warmups and 30 repetitions, 16 logical CPUs, and 14,827,769,856 bytes of RAM. The 253-byte synthetic log was repeated to 2,530 and 25,300 bytes (4, 40 and 400 lines). The classifier used the first 100 and 1,000 training CSV rows; its recorded input-file size is the full 32,293,018-byte source CSV. Cached semantic retrieval was included, and model/index setup took 30.21 seconds; saved classifier loading took 2.23 seconds.

| Stage | Median | P95 | Sampled process-RSS peak delta |
|---|---:|---:|---:|
| IOC extraction, 1x synthetic log | 0.072 ms | 0.145 ms | 0.07 MB |
| Offline analysis, 1x synthetic log | 0.257 ms | 0.548 ms | 0.07 MB |
| Offline analysis, 100x synthetic log | 4.841 ms | 5.506 ms | 0 MB at sampler resolution |
| Saved classifier, 100 rows | 307.9 ms | 335.4 ms | 2.12 MB |
| Saved classifier, 1,000 rows | 342.7 ms | 424.2 ms | 1.18 MB |
| Semantic retrieval, top five | 30.68 ms | 33.99 ms | 0.52 MB |
| Local end-to-end without Gemini, 1x | 47.97 ms | 79.97 ms | 6.05 MB |
| Local end-to-end without Gemini, 10x | 101.31 ms | 108.19 ms | 4.62 MB |
| Local end-to-end without Gemini, 100x | 176.42 ms | 192.80 ms | 10.15 MB |

The sampled RSS delta is process-level and may include unrelated allocations; 10 ms sampling can miss short peaks, and 0 MB means no change was observed at the sampler's resolution. The setup times are separate from steady-state inference. CSV and JSON include all 18 stages and full summary statistics. This remains a synthetic, one-machine microbenchmark, not a SOC workload or production-throughput claim. Gemini was not called.

## Gemini timing and environment record

Gemini is disabled and no API call is made by the benchmark script. After explicit user approval and confirmation that a log fixture is authorized for external processing, measure API latency as a separate stage from local parse/retrieval and report provider/model, request settings, timestamp, request/response size, retry count, and cost. Do not combine API latency with local processing time or estimate it from unsent calls.

For final reporting, record CPU model/core count, installed RAM, OS, Python and dependency versions, model file size/hash, ATT&CK corpus version/hash, input dataset/log size, row count, and whether processes were warm or cold. A single-machine microbenchmark is descriptive; it does not establish production throughput or user-perceived Streamlit latency. A representative authorized incident fixture, browser/concurrency measurements, and calibrated environment memory data remain outstanding.


## Synthetic SQLite concurrency update (2026-12-05)

`results/performance_concurrency_v1/` records 25 save/read pairs per worker against temporary SQLite databases. At 1/2/4/8 threads, P95 latency was 53.21/85.58/118.64/365.16 ms and throughput was 56.05/58.81/69.29/59.57 pairs/s. Sampled RSS peak deltas were 0.56/0.41/1.00/1.61 MB. Every expected row was recovered and every DB passed `PRAGMA integrity_check`. The run is a single-process synthetic thread-pool test, not Streamlit-request or production-capacity evidence. It did not access the project incident DB or call Gemini.

## Master execution connected-workflow benchmark (2026-12-07)

A new offline run at results/performance_master_v1/ measured 13 components/journeys after one warmup and with 30 measured repetitions per stage. It includes parser, IOC extraction, saved classifier, keyword/semantic/weighted-hybrid/RRF retrieval, candidate-ID verification, v2 verifier, abstention, temporary SQLite, complete synthetic incident workflow, and complete one-row network-flow workflow. The saved classifier loaded in 0.824 s; local Sentence-BERT/index setup took 21.780 s and was measured separately. Gemini was never called.

The machine-readable raw repetitions, summary statistics, hardware/software, hashes, sampled process RSS deltas, and Python allocation peaks are in the run directory. Median and empirical p95 latencies are summarized in docs/FINAL_RESEARCH_PROGRESS_REPORT_V4.md. These are one-machine descriptive timings with synthetic incident content and one flow row; no production capacity, representative concurrency, semantic response quality, or live API latency is claimed.
