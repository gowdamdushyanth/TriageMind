# BoT-IoT Classification Experiment Protocol V1

**Project:** TriageMind: An Evidence-Grounded Hybrid Machine Learning and Retrieval-Augmented Framework for Security Alert Triage and MITRE ATT&CK Mapping  
**Protocol date:** 7 December 2026  
**Status:** Split feasibility completed; protocol frozen; model training not run.

## 1. Decision summary

| Decision | Frozen design |
|---|---|
| Primary task | Binary network-flow classification: `attack` (`0 = Normal`, `1 = Attack`). |
| Primary split | Chronological 70/15/15 holdout using `stime`; whole-second boundaries keep all records in a timestamp second together. |
| Primary predictors | The 12 core behavioral fields listed in Section 4. |
| Secondary task | Five-class `category` taxonomy only as a separate five-tuple-grouped sensitivity. The chronological split cannot evaluate all five classes. |
| Five-tuple sensitivity | Deterministic SHA-256 group assignment on `(saddr, sport, daddr, dport, proto)`. This is endpoint/protocol separation, not session or scenario separation. |
| Training | Not performed. Use a train-only 500,000-row cap, keep every Normal training row, and sample Attack training rows deterministically. |
| Severity | Not evaluated. BoT-IoT attack categories are network-traffic taxonomy labels and must never be mapped to LOW/MEDIUM/HIGH/CRITICAL. |

The binary target is the most defensible primary task because both Normal and Attack occur in every chronological partition. It is still an extremely imbalanced benchmark: Normal is only 0.0130% of the full dataset, and the test partition contains 615 Normal rows. The five-class temporal task is not feasible as a complete five-class evaluation because classes disappear from train, validation, or test.

## 2. Dataset and provenance

The experiment reads the raw traffic archive directly and uses the raw row labels. It does not extract the archive, open the separate Ground Truth archive, join the two archives, or alter any source data.

| Item | Verified value |
|---|---|
| Raw source | `data/datasets/bot_iot/raw.zip` |
| Previously verified SHA-256 | `fee34627fe768c14b089b1e627007b146d35fcbdf4c351ebdd3ab022bc1a94f4` |
| Size | 16,707,672,807 bytes |
| Raw members | 74 numbered CSV shards |
| Schema | 35 columns |
| Rows streamed for feasibility | 73,370,443 |
| Ground Truth archive | Not opened or used |

The preceding complete archive audit verified the SHA-256. This targeted feasibility scan checked the raw archive's recorded size and last-write time and confirmed the row count, schema width, labels, and attack/category mapping; it did not recompute the 16.7 GB archive hash. See [the archive preflight](BOT_IOT_ARCHIVE_PREFLIGHT_V1.md) and [the full data-quality report](BOT_IOT_DATA_QUALITY_REPORT_V1.md).

The row counts and all three target distributions reproduced the completed audit exactly. The feasibility scan found zero mismatches between `attack` and `category` (`0` corresponds to `Normal`; `1` corresponds to every non-`Normal` category). This is a dataset-label consistency check, not independent ground truth validation.

## 3. Target support and task choice

### 3.1 Global support

| Target | Class | Rows | Share of all rows |
|---|---|---:|---:|
| `attack` | Normal (`0`) | 9,543 | 0.0130% |
| `attack` | Attack (`1`) | 73,360,900 | 99.9870% |
| `category` | DDoS | 38,532,480 | 52.5177% |
| `category` | DoS | 33,005,194 | 44.9843% |
| `category` | Normal | 9,543 | 0.0130% |
| `category` | Reconnaissance | 1,821,639 | 2.4828% |
| `category` | Theft | 1,587 | 0.0022% |

The five category values describe network traffic. They do not describe incident severity, compromise impact, or business risk.

### 3.2 Primary chronological split support

| Partition | Rows | Share | Normal (`0`) | Attack (`1`) | Normal share within partition |
|---|---:|---:|---:|---:|---:|
| Train | 51,339,265 | 69.9727% | 8,576 | 51,330,689 | 0.01670% |
| Validation | 10,951,127 | 14.9258% | 352 | 10,950,775 | 0.00321% |
| Test | 11,080,051 | 15.1015% | 615 | 11,079,436 | 0.00555% |

Every partition contains both binary labels. The test set's 615 Normal rows support preliminary minority-class evaluation, but Normal recall and precision will remain less certain than the majority-class measures. Report the supports and uncertainty; do not present the result as a severity or production-SOC validation.

### 3.3 Five-class category support under the chronological split

| Partition | Normal | DDoS | DoS | Reconnaissance | Theft |
|---|---:|---:|---:|---:|---:|
| Train | 8,576 | 16,503,856 | 33,005,194 | 1,821,639 | **0** |
| Validation | 352 | 10,950,775 | **0** | **0** | **0** |
| Test | 615 | 11,077,849 | **0** | **0** | 1,587 |

This is not a valid five-class temporal generalization test: Theft has no training examples, while DoS and Reconnaissance are absent from validation and test. Do not train a five-class model on this temporal split or report a complete five-class score from it.

### 3.4 Deferred subcategory support

| Partition | Data Exfiltration | HTTP | Keylogging | Normal | OS Fingerprint | Service Scan | TCP | UDP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 0 | 29,706 | 0 | 8,576 | 358,275 | 1,463,364 | 28,819,853 | 20,659,491 |
| Validation | 0 | 0 | 0 | 352 | 0 | 0 | 3,043,747 | 7,907,028 |
| Test | 118 | 19,771 | 1,469 | 615 | 0 | 0 | 0 | 11,058,078 |

Subcategory classification is deferred. Several classes are absent from training or validation, so this split cannot validate the full subcategory taxonomy.

## 4. Predictor contract

### 4.1 Primary behavioral predictors

Use exactly these 12 raw-schema predictors for the initial primary experiment:

`flgs`, `state`, `pkts`, `bytes`, `dur`, `spkts`, `dpkts`, `sbytes`, `dbytes`, `rate`, `srate`, `drate`

`flgs` and `state` are categorical. The feasibility scan observed 13 distinct `flgs` values and 14 `state` values; preserve the raw strings, including their spaces. The other 10 predictors are numeric. The complete data-quality audit found no missing values or nonnumeric entries in these core fields.

Flags, state, rates, packet/byte totals, and duration may capture attack behavior, but they may also reflect the testbed or capture procedure. The primary experiment therefore measures performance on this dataset's defined temporal split only; later feature-family ablations should report whether results depend on rates, flags, or state.

### 4.2 Sensitivity feature families

| Family | Fields | Treatment and limitation |
|---|---|---|
| Aggregate statistics | `mean`, `stddev`, `sum`, `min`, `max` | Add only in a separately named sensitivity. These may be correlated with the core counts and durations and may encode aggregation behavior. |
| Service/protocol | `proto`, `sport`, `dport` | Add only in a separate sensitivity. The scan observed 7 `proto` values. Preserve ports as strings/categories; the full data-quality audit found 64,650 nonnumeric entries for each port field and 2,833 empty values per port field. Do not coerce these values to missing. If rare-port grouping is used, fit `OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=50)` on training rows only. |
| Combined extension | Primary + aggregate + service/protocol | Optional combined sensitivity, clearly separated from the primary predictor experiment. |

### 4.3 Excluded fields

Exclude all of the following from the predictor matrix:

- `pkSeqID`: row identifier; permitted only for provenance and deterministic train-only sampling.
- `saddr`, `daddr`: endpoint fields used in dataset label construction and strong identity/scenario proxies.
- `stime`: split ordering only; never a predictor.
- `ltime`: time-derived field; exclude from the primary model.
- `seq`: capture/order proxy.
- `smac`, `dmac`, `soui`, `doui`, `sco`, `dco`: identifier/code fields that were entirely missing in the audited archives.
- `attack`, `category`, `subcategory`: targets only; never predictors.

Do not use the 46-entry feature workbook as if it were the raw schema. The actual raw CSV schema has 35 columns.

### 4.4 Preprocessing

1. Read only the raw archive's 35-column flow schema and the selected target. Do not join the Ground Truth archive.
2. Convert the 10 numeric core predictors strictly; fail on unexpected nonnumeric values instead of silently replacing them.
3. One-hot encode `flgs` and `state`, learning categories from training rows only. Ignore unseen validation/test categories.
4. No scaling is needed for the tree baselines. If any imputation is required by a later verified schema change, fit it on training data only and record it.
5. Apply the exact same frozen transform to validation and test data. Process validation/test in 100,000-row batches rather than materializing all rows as a single feature matrix.
6. The selected label, every other label, IDs, endpoints, timestamp, and sequence values remain outside the predictor matrix.

## 5. Frozen chronological split

The boundary rule targets 70% and 85% cumulative row positions, selecting the nearest whole-epoch-second boundary. If two boundaries are equally close, choose the earlier one. Every row within one epoch second stays together. Boundaries were determined from `stime` and labels only; no model results or test performance informed them.

| Partition | Exact membership rule |
|---|---|
| Train | `floor(stime) < 1528097774` |
| Validation | `1528097774 <= floor(stime) < 1528099882` |
| Test | `floor(stime) >= 1528099882` |

The exclusive cutoffs are **2018-06-04 07:36:14 UTC** (13:06:14 IST) and **2018-06-04 08:11:22 UTC** (13:41:22 IST). No identical timestamp can cross a boundary. The actual split is 69.9727% / 14.9258% / 15.1015%, close to the requested 70/15/15.

The claim is a later-time holdout only. The local dataset does not provide a verified run/session key or mapping from rows to capture schedules, and numbered shard boundaries are not session boundaries. A temporal split may still place the same five-tuple in more than one partition; that overlap was not measured by this feasibility pass. The separate five-tuple sensitivity addresses this specific dependence only.

## 6. Five-tuple grouped sensitivity

Use the exact tuple fields `saddr`, `sport`, `daddr`, `dport`, `proto`. For each complete parsed tuple, compute SHA-256 over its five UTF-8 field strings, each preceded by its four-byte length. Assign the group using the first 64 digest bits, big-endian: values below the 70% threshold go to train, below 85% go to validation, and the rest go to test. The allocation does not use class labels. Identical complete tuple strings therefore always receive one partition assignment.

| Partition | Complete-key rows | Share of eligible rows | Unique five-tuples | Share of tuple groups |
|---|---:|---:|---:|---:|
| Train | 51,383,405 | 70.0355% | 2,732,305 | 70.0245% |
| Validation | 11,000,897 | 14.9942% | 584,870 | 14.9893% |
| Test | 10,983,308 | 14.9702% | 584,754 | 14.9863% |
| **Total** | **73,367,610** | **100%** | **3,901,929** | **100%** |

There are 2,107,245 repeated tuple groups and 69,465,681 excess rows beyond one row per group. The largest raw five-tuple group has 310 rows. The group-size bands by partition are:

| Group size | Train groups | Validation groups | Test groups |
|---|---:|---:|---:|
| 1 | 1,256,508 | 268,707 | 269,469 |
| 2 | 4,120 | 868 | 840 |
| 3 | 389 | 74 | 83 |
| 4–10 | 2,561 | 561 | 554 |
| 11–100 | 1,468,721 | 314,658 | 313,808 |
| 101–1,000 | 6 | 2 | 0 |
| >1,000 | 0 | 0 | 0 |

The grouped rows contain the following class support. These are **row counts**, not counts of independent sessions or incidents.

| Partition | Normal | DDoS | DoS | Reconnaissance | Theft |
|---|---:|---:|---:|---:|---:|
| Train | 6,274 | 26,985,887 | 23,115,144 | 1,275,011 | 1,089 |
| Validation | 1,800 | 5,775,266 | 4,950,787 | 272,800 | 244 |
| Test | 998 | 5,770,378 | 4,938,307 | 273,380 | 245 |

The 2,833 rows with incomplete five-tuple keys (missing `sport` and/or `dport`) are excluded only from this sensitivity and remain in the primary temporal experiment. The grouped assignment has zero tuple crossings by construction, and its distinct SHA-256 fingerprint count matches the prior exact parsed-key audit's 3,901,929 groups.

This split supports an exploratory unseen-tuple sensitivity. It does **not** establish unseen-session, unseen-host, unseen-campaign, or unseen-scenario generalization. Row metrics can still be influenced by repeated records within each held-out tuple. Class-specific distinct tuple counts were not calculated; the class table must not be described as independent group counts.

Grouped-split subcategory row supports are also retained in `five_tuple_class_support.csv`; subcategory is still deferred because the rare classes need a separate feasibility decision. Do not promote it to a full taxonomy claim based only on row counts.

## 7. Training and resource plan (not executed)

### 7.1 Train-only sample

The chronological training partition contains 51,339,265 rows: 8,576 Normal and 51,330,689 Attack. For the initial binary experiment:

1. Retain all 8,576 Normal training rows.
2. Select 491,424 Attack training rows by sorting SHA-256 digests of the UTF-8 prefix `TriageMind-BoT-IoT-TrainSample-v1|seed=42`, one NUL byte, and the raw UTF-8 `pkSeqID` bytes; keep the first 491,424 digests.
3. This creates a deterministic maximum 500,000-row fit sample. `pkSeqID` is not a predictor.
4. Use `class_weight='balanced'` as the prespecified treatment for the remaining training imbalance. Do not use SMOTE or synthetic records.
5. The sample is uniform by hashed row identifier, not explicitly time-stratified. Before fitting, report training time-bin coverage and acknowledge that short windows may be underrepresented.
6. Do not sample, balance, or otherwise change validation/test rows. Keep their natural distribution.

### 7.2 Baseline models

| Model | Frozen parameters |
|---|---|
| Decision Tree | `max_depth=20`, `min_samples_leaf=5`, `class_weight='balanced'`, `random_state=42` |
| Random Forest | `n_estimators=100`, `max_depth=20`, `min_samples_leaf=5`, `max_features='sqrt'`, `class_weight='balanced'`, `n_jobs=2`, `random_state=42` |

These are fixed baseline settings. Do not tune against the final test partition. If later work changes them, record the change as a separately versioned experiment.

### 7.3 Resource assessment

The observed core encoding has 10 numeric columns plus at most 27 one-hot columns for `flgs` and `state`, or 37 float32 columns. A dense matrix for all 51,339,265 temporal training rows would require approximately **7.60 GB (7.08 GiB)** before dataframe copies, model structures, or evaluation buffers. The 500,000-row design matrix alone is approximately **74 MB**, also before preprocessing and model overhead.

At the last feasibility-run measurement, the machine had 14.83 GB total RAM and 4.42 GB available. The config sets a conservative minimum of **6 GB available before fitting**; current measured availability was below that guard. Full-data training is not recommended. Peak memory and model runtime have not been measured because no model was trained. Evaluate validation and test in 100,000-row batches.

## 8. Evaluation plan

For the binary task, report macro-F1, balanced accuracy, precision/recall/F1 for each class, Normal recall, Attack recall, the `[0,1]` confusion matrix, MCC, and one-vs-rest average precision/PR-AUC wherever defined. Use a fixed probability threshold of 0.5 unless a separate validation-only threshold protocol is approved and frozen before test evaluation.

For the optional five-class grouped taxonomy sensitivity, report macro-F1, balanced accuracy, per-class precision/recall/F1, confusion matrix, class support, and one-vs-rest precision-recall results only where both positive and negative examples are present. Do not report a complete five-class temporal score because several classes are absent from required partitions.

For each task, include the training-majority-class baseline, class distributions, the exact split, sampling counts, and failure-case interpretation. The majority baseline is Attack for binary classification. On the chronological split, an always-Attack predictor would obtain 99.9833% train accuracy, 99.9968% validation accuracy, and 99.9944% test accuracy, but its balanced accuracy is 0.5 and Normal recall is 0. This demonstrates why accuracy alone is misleading.

For the temporal category split, the training-majority class is DoS; DoS is absent from both validation and test, so the train-majority baseline would score 0% accuracy there. For the grouped category sensitivity, the training-majority class is DDoS; its majority baseline accuracy is 52.50% on validation and 52.54% on test.

Use validation only for prespecified comparisons. Freeze preprocessing, model parameters, and decision policy before one final test evaluation. Preserve predictions, probabilities, metrics, confusion matrices, and run metadata in a new versioned results directory; never replace the previous official UNSW results.

## 9. Limitations and validity threats

1. This is network-flow classification, not security-alert or incident severity classification.
2. `attack`, `category`, and `subcategory` are dataset-provided labels; their consistency does not prove independent label validity.
3. The binary target is extremely imbalanced, and the temporal split has only 615 Normal test rows.
4. Category and subcategory classes occupy different time periods. Their temporal class absences prevent full-taxonomy temporal evaluation.
5. The raw archive does not establish a run/session identifier. Neither shard number nor five-tuple is a verified session key.
6. Temporal partitioning does not prevent identical five-tuples from appearing on both sides; the separate grouped sensitivity is necessary context, not a replacement for the temporal result.
7. Five-tuple groups may span distinct connection events. Grouped metrics are still row-weighted and class-specific group counts were not calculated.
8. Excluding addresses, times, IDs, sequence fields, and target columns reduces direct leakage but cannot remove all testbed/scenario patterns from behavioral features.
9. The train-only sample is not time-stratified. Its time-bin coverage must be checked and reported before fitting.
10. No cross-dataset feature equivalence, severity mapping, calibration result, or model performance is claimed here.

## 10. Reproducibility and artifacts

| Artifact | Path |
|---|---|
| Frozen protocol | `docs/BOT_IOT_EXPERIMENT_PROTOCOL_V1.md` |
| Frozen config | `configs/bot_iot_experiment_v1.json` |
| Feasibility script | `scripts/check_bot_iot_split_feasibility_v1.py` |
| Feasibility output | `results/bot_iot_experiment_design_v1/run_002/` |
| Main summary | `results/bot_iot_experiment_design_v1/run_002/split_feasibility_summary.json` |
| Temporal class support | `results/bot_iot_experiment_design_v1/run_002/temporal_class_support.csv` |
| Five-tuple class support | `results/bot_iot_experiment_design_v1/run_002/five_tuple_class_support.csv` |
| Five-tuple group sizes | `results/bot_iot_experiment_design_v1/run_002/five_tuple_group_sizes.csv` |

The feasibility script reads directly from the ZIP, verifies row/label counts, checks the raw file size and audit-recorded modification time, and refuses to overwrite an existing output directory. To repeat the calculation, choose a new empty output directory:

```powershell
.\.venv\Scripts\python.exe scripts\check_bot_iot_split_feasibility_v1.py `
  --output-dir results\bot_iot_experiment_design_v1\replicate_01
```

The actual finalized output is marked `complete_from_verified_partial_scan`: the full tuple scan and grouped support tables completed, then a summary-serialization error interrupted packaging. The corrected finalization path reused those tables and independently rescanned timestamps and labels; the temporal supports matched exactly. The initial out-of-range timestamp preflight attempt is marked superseded in `results/bot_iot_experiment_design_v1/run_status.json`. The source archives and previous experiment outputs were not changed.

## 11. Training gate and next experiment

**Training did not run.** At the recorded memory snapshot, available RAM (4.42 GB) was below the frozen 6 GB safety guard. Once the machine has at least 6 GB available, the next experiment is the binary Normal/Attack temporal-holdout comparison of the frozen Decision Tree and Random Forest using the 500,000-row train-only sample, the unchanged natural validation/test partitions, and the metrics in Section 8. Run it into a new results directory and keep it separate from official UNSW results.
