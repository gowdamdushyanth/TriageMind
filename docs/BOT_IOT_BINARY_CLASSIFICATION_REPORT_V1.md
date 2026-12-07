# BoT-IoT Binary Classification — Resource Blocker Report

**Date:** 7 December 2026  
**Status:** BLOCKED BEFORE TRAINING — the required available-RAM gate is not met.

## Decision

No model training, validation, or test evaluation was started. The latest physical-memory check reported **3,167,948,800 bytes available (2.95 GiB)**, below the frozen minimum of **6 GB available RAM**. The instruction says to stop below this gate, so the training run was not attempted.

The frozen experiment configuration already specifies the deterministic SHA-256 bottom-k Attack sample and seed 42. No sampling method or seed was changed.

## Resource and archive checks

| Check | Observed value |
|---|---:|
| Available physical RAM | 3,167,948,800 bytes (2.95 GiB) |
| Total physical RAM | 14,827,769,856 bytes (13.81 GiB) |
| Required available-RAM gate | 6 GB |
| Available disk | 314,562,994,176 bytes (about 292.96 GiB) |
| `data/datasets/bot_iot/raw.zip` | 16,707,672,807 bytes; modified 5 December 2026 13:25:04 local |
| `data/datasets/bot_iot/Ground Truth.zip` | 17,874,603,553 bytes; modified 5 December 2026 13:54:01 local |

The preceding full audit recorded SHA-256 `fee34627fe768c14b089b1e627007b146d35fcbdf4c351ebdd3ab022bc1a94f4` for `raw.zip` and `8001444a7d0918cf91ec70b6a6a2151cb59ddbeb34a4f7bebd845663f735a000` for `Ground Truth.zip`. Hashes were not recomputed for this resource check. The archives were not opened or extracted for training; Ground Truth was not used.

## Memory estimate for the frozen representation

The primary representation has 10 numeric predictors plus up to 27 one-hot columns from 13 `flgs` and 14 `state` categories: **37 float32 columns**. At the 500,000-row training cap, the dense feature matrix alone is approximately:

`500,000 × 37 × 4 = 74,000,000 bytes` (about 70.6 MiB).

This is not a peak-memory estimate. It excludes parsed-row buffers, pandas/Arrow and preprocessing copies, model data structures, validation/test batches, and parallel Random Forest workers.

The installed scikit-learn tree node structure is 64 bytes. With 500,000 sampled rows and `min_samples_leaf=5`, a conservative sample-count bound is 100,000 leaves or 199,999 nodes per tree. Including two float64 class-value entries per node gives an approximate upper bound of 16.0 MB per tree and 1.60 GB for 100 Random Forest trees, before other fitting and process overhead. The Decision Tree's corresponding structural bound is about 16.0 MB. `max_depth=20` may reduce these sizes; actual peak memory was not measured because no model was trained.

The frozen 6 GB available-RAM gate leaves room for preprocessing, input copies, estimator construction, and execution overhead. Available memory at the check was below that gate.

## Frozen experiment details retained

- Target: `attack` (`0 = Normal`, `1 = Attack`).
- Training design: retain 8,576 Normal rows; select 491,424 Attack rows; 500,000 total.
- Predictors: `flgs`, `state`, `pkts`, `bytes`, `dur`, `spkts`, `dpkts`, `sbytes`, `dbytes`, `rate`, `srate`, `drate`.
- Exclusive temporal cutoffs: `floor(stime) < 1528097774` for train; `1528097774 <= floor(stime) < 1528099882` for validation; `floor(stime) >= 1528099882` for test.
- Model parameters remain as specified in `configs/bot_iot_experiment_v1.json`.
- Validation and test counts, class distributions, and cutoffs remain those in `results/bot_iot_experiment_design_v1/run_002/split_feasibility_summary.json`.

## Work not performed

No training sample was selected, no preprocessing was fitted, no models or predictions were saved, and no validation/test metrics were produced. No dataset, archive, prior model, historical result, application file, or database was modified. Therefore there is no claim that either model trained or that a model outperforms the always-Attack baseline.

**Next condition:** resume this experiment only when a fresh memory check reports at least 6 GB available. Keep the frozen sample, predictors, preprocessing, model parameters, temporal cutoffs, and natural validation/test distributions unchanged.
