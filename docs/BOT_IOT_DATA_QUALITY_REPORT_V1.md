# BoT-IoT Full Dataset Data-Quality Report v1

**Audit started:** 2026-12-06T14:41:05+05:30  
**Audit completed:** 2026-12-06T23:46:57+05:30  
**Run status:** complete  
**Scope:** Full streaming audit of the existing raw and Ground Truth ZIP archives. No extraction, cleaning, row deletion, relabeling, model training, API calls, or source archive changes.

## Executive summary

This report separates completed checks from any incomplete stage. All source records remain in the original ZIP archives. SHA-256 is used only to place keys into disk partitions; groups are then compared using full canonical parsed values, so hash collisions cannot merge distinct keys.

## 1. Provenance, integrity, and resources

The official UNSW dataset page describes normal and botnet traffic, reports more than 72 million full-dataset records, and grants academic research use with required citations; commercial use requires agreement with the authors ([official UNSW dataset page](https://research.unsw.edu.au/projects/bot-iot-dataset)). The original paper describes the testbed, Argus flow extraction, labels, and address-based labeling ([Koroniotis et al. paper](https://arxiv.org/html/1811.00701v1)).

| Archive | Bytes | LastWriteTime (Asia/Kolkata) | SHA-256 | Start/end integrity |
|---|---:|---|---|---|
| raw.zip | 16,707,672,807 | 2026-12-05 13:25:04 +05:30 | fee34627fe768c14b089b1e627007b146d35fcbdf4c351ebdd3ab022bc1a94f4 | PASS |
| Ground Truth.zip | 17,874,603,553 | 2026-12-05 13:54:01 +05:30 | 8001444a7d0918cf91ec70b6a6a2151cb59ddbeb34a4f7bebd845663f735a000 | PASS |

- Available disk at start: 314,598,109,184 bytes.
- Available physical memory at start: 4,337,160,192 bytes of 14,827,769,856 bytes.
- Both archives were rehashed read-only after the audit at 2026-12-07T05:38:30+05:30; byte sizes and checksums match the start-of-run values.
- Members were read directly from ZIP files; no extraction was performed.
- Existing adapter sample cross-check: {"ground_truth": {"columns": 37, "label_values_match": true, "member": "Ground Truth/DDoS_HTTP.csv", "rows_checked": 5, "source_header_preserved": true}, "raw": {"columns": 35, "label_values_match": true, "member": "Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_1.csv", "rows_checked": 5}, "status": "pass"}.

## 2. Full row counts and schema validation

| Dataset | CSV records read | Schema-valid records | Malformed field-count records | Files |
|---|---:|---:|---:|---:|
| Raw traffic shards | 73,370,443 | 73,370,443 | 0 | 74 |
| Ground Truth files | 73,370,443 | 73,370,443 | 0 | 10 |

Every parser-returned CSV record is counted. Rows with field-count mismatches are listed with source member and row number in row_issues.csv and remain untouched in the archives. They are excluded only from fixed-schema analyses. A CSV parser/decoding exception makes the run incomplete and is captured in run_status.json.
Raw shards are headerless. Ground Truth CSV headers are excluded from data-row counts; Ground Truth row pointers refer to CSV record numbers including the header line.

The raw source header has a trailing space in subcategory; the audit maps that header explicitly to canonical subcategory while preserving the original spelling in source_schemas.csv. Ground Truth DoS_HTTP.csv has subsubcategory; the audit maps it explicitly and records the mapping. Cell values and labels are not changed.
Normalized schemas: raw 35 columns; Ground Truth 37 columns; 34 shared names. Raw-only: pkSeqID; Ground Truth-only: dir, record, srcid.
The ZIP internal member names/sizes, including non-traffic metadata members, are listed in the earlier [BoT-IoT archive preflight](BOT_IOT_ARCHIVE_PREFLIGHT_V1.md); this audit fully scanned all 74 raw traffic CSVs and all 10 Ground Truth CSVs.

## 3. Exact label distributions

| Dataset | Label | Value | Count |
|---|---|---|---:|
| ground_truth | attack | 0 | 9,543 |
| ground_truth | attack | 1 | 73,360,900 |
| ground_truth | category | DDoS | 38,532,480 |
| ground_truth | category | DoS | 33,005,194 |
| ground_truth | category | Normal | 9,543 |
| ground_truth | category | Reconnaissance | 1,821,639 |
| ground_truth | category | Theft | 1,587 |
| ground_truth | subcategory | Data_Exfiltration | 118 |
| ground_truth | subcategory | HTTP | 49,477 |
| ground_truth | subcategory | Keylogging | 1,469 |
| ground_truth | subcategory | Normal | 9,543 |
| ground_truth | subcategory | OS_Fingerprint | 358,275 |
| ground_truth | subcategory | Service_Scan | 1,463,364 |
| ground_truth | subcategory | TCP | 31,863,600 |
| ground_truth | subcategory | UDP | 39,624,597 |
| raw | attack | 0 | 9,543 |
| raw | attack | 1 | 73,360,900 |
| raw | category | DDoS | 38,532,480 |
| raw | category | DoS | 33,005,194 |
| raw | category | Normal | 9,543 |
| raw | category | Reconnaissance | 1,821,639 |
| raw | category | Theft | 1,587 |
| raw | subcategory | Data_Exfiltration | 118 |
| raw | subcategory | HTTP | 49,477 |
| raw | subcategory | Keylogging | 1,469 |
| raw | subcategory | Normal | 9,543 |
| raw | subcategory | OS_Fingerprint | 358,275 |
| raw | subcategory | Service_Scan | 1,463,364 |
| raw | subcategory | TCP | 31,863,600 |
| raw | subcategory | UDP | 39,624,597 |

Raw and Ground Truth counts are separate. A category in a filename is not treated as a row label. See category_subcategory_crosstab.csv and labels_by_file.csv for all combinations and source files.
Source label meanings: attack is binary (0 = normal, 1 = attack); category and subcategory are attack-traffic taxonomy labels, not severity labels.
Binary class imbalance is severe: raw attack=99.987% and normal=0.013%. Report minority-class precision/recall/F1, balanced accuracy, and confusion matrix; accuracy alone would be misleading.

## 4. Missingness, numeric validity, and shard differences

Missingness uses the configured explicit empty/null tokens over schema-valid records; no values are filled. invalid_numeric_values.csv lists nonnumeric, nonfinite, and unexpected binary target values in the audited numeric fields.

- Missing cells summed across fields: raw 440,228,324; Ground Truth 440,228,324. Each count is a cell count, not a distinct-row count.
- smac, dmac, soui, doui, sco, and dco are entirely missing in both archives (73,370,443 values per field per archive); sport and dport each have 2,833 missing values per archive. Those 2,833 rows per source have incomplete candidate keys.
- Malformed-width rows: raw 0; Ground Truth 0.
- Invalid numeric or unexpected binary-label entries: 129,300.
- All nonnumeric numeric-field entries occur in sport (64,646) or dport (64,654); source totals are raw 64,650, Ground Truth 64,650. No other audited numeric fields or binary target values were flagged.
- Raw shard profiles computed: 74; see raw_shard_profile.csv for row counts, label proportions, category mix, and timestamp ranges.
- Shard-number associations: {"category_shard_presence": {"DDoS": 40, "DoS": 34, "Normal": 74, "Reconnaissance": 2, "Theft": 1}, "interpretation": "Descriptive correlation only; numbered CSV shards are not established sessions or attack runs.", "pearson_shard_number_vs_attack_fraction": 0.2628597505824466, "pearson_shard_number_vs_row_count": -0.19999999999999998, "pearson_shard_number_vs_stime_max": 0.019375697677639143, "pearson_shard_number_vs_stime_min": 0.3034825089221055, "shard_count": 74}. These are descriptive file-order patterns and do not establish independent sessions.

## 5. Exact duplicate and conflicting-label analysis

Complete-row equality and predictor-vector equality use exact parsed cell strings. Predictor vectors use the 31 raw columns other than pkSeqID, attack, category, and subcategory. The flow_tuple key is the five fields saddr, sport, daddr, dport, and proto (start time is not part of this key). Duplicate excess rows are group size minus one. A conflicting-label vector has more than one observed tuple of attack/category/subcategory. Label-conflict checks are evaluated only for predictor vectors; other key types are marked not assessed. No rows are removed.
Exact predictor-vector comparison columns (31): stime, flgs, proto, saddr, sport, daddr, dport, pkts, bytes, state, ltime, seq, dur, mean, stddev, smac, dmac, sum, min, max, soui, doui, sco, dco, spkts, dpkts, sbytes, dbytes, rate, srate, drate.

| Dataset | Key type | Eligible rows | Unique keys | Duplicate groups | Excess rows | Cross-file groups | Conflicting-label vector groups* |
|---|---|---:|---:|---:|---:|---:|---:|
| raw | complete_row | 73,370,443 | 73,370,443 | 0 | 0 | 0 | N/A |
| ground_truth | complete_row | 73,370,443 | 73,370,443 | 0 | 0 | 0 | N/A |
| raw | pkSeqID | 73,370,443 | 73,370,443 | 0 | 0 | 0 | N/A |
| ground_truth | pkSeqID | 0 | 0 | 0 | 0 | 0 | N/A |
| raw | flow_tuple | 73,367,610 | 3,901,929 | 2,107,245 | 69,465,681 | 2,104,582 | N/A |
| ground_truth | flow_tuple | 73,367,610 | 3,901,929 | 2,107,245 | 69,465,681 | 2,098,358 | N/A |
| raw | predictor_vector | 73,370,443 | 73,370,443 | 0 | 0 | 0 | 0 |
| ground_truth | predictor_vector | 73,370,443 | 73,370,443 | 0 | 0 | 0 | 0 |

*Label-conflict counts are tested for predictor vectors only; N/A for complete-row, pkSeqID, and five-tuple duplicate keys. No conflicting predictor-vector groups were found. duplicate_groups.csv gives group fingerprints and source files; conflicting_label_vectors.csv gives conflicting-vector source member/row references and labels; pkseqid_by_file.csv gives unique and duplicate ID counts by shard. Original rows remain in the ZIP files.
The full audit found that all current 31-field raw predictor vectors are unique (73,370,443 unique among 73,370,443 rows). Therefore an exact-vector grouped split would be a trivial constraint and would not isolate repeated flow tuples, related activity, hosts, runs, or sessions. Recompute vector groups after freezing a leakage-screened predictor set; report the current result as no exact duplicate vectors, not as strong group-disjoint validation.

## 6. Full candidate-key reconciliation

- Candidate key: stime, saddr, sport, daddr, dport, proto.
- Complete-key rows: raw 73,367,610; Ground Truth 73,367,610.
- Rows with one or more missing key components: raw 2,833; Ground Truth 2,833. Component counts are in candidate_key_missing_components.csv.
- Candidate-key cardinality groups: one-to-one 66,015,257; raw-one-to-GT-many 0; raw-many-to-GT-one 0; many-to-many 0.
- One-to-one keys cover 89.98% of complete-key rows in each source.
- No-counterpart rows: raw 7,352,353 (10.02%); Ground Truth 7,352,353 (10.02%). Ambiguous rows are separate: raw 0; Ground Truth 0.
- Unique one-to-one keys exact across all 34 common fields: 2,078,897 of 66,015,257.
- Exact all-field matches are 3.15% of unique one-to-one keys; all matched one-to-one records agree on all three labels.
- Exact common-field record multiplicity across all candidate-key groups: 2,078,897; exact signatures: 2,078,897.
- Label agreement on unique one-to-one keys: {"attack_agree": 66015257, "category_agree": 66015257, "subcategory_agree": 66015257}.
- Per-field differences on unique one-to-one keys are in ground_truth_field_mismatches.csv.
- No join was materialized; zero many-to-many rows were created. Missing, unmatched, ambiguous, and mismatched row pointers are in ground_truth_reconciliation_exceptions.csv.gz.

Interpretation: 
Some candidate-key matches are unique, but global equivalence requires complete coverage and field agreement. Only verified unique one-to-one records were compared; other records remain unresolved.

## 7. Predictor leakage and workbook/schema discrepancy

- Actual raw columns: 35; workbook entries: 46.
- Workbook-only fields: flgs_number, proto_number, state_number, TnBPSrcIP, TnBPDstIP, TnP_PSrcIP, TnP_PDstIP, TnP_PerProto, TnP_Per_Dport, AR_P_Proto_P_SrcIP, AR_P_Proto_P_DstIP, N_IN_Conn_P_SrcIP, N_IN_Conn_P_DstIP, AR_P_Proto_P_Sport, AR_P_Proto_P_Dport, Pkts_P_State_P_Protocol_P_DestIP, Pkts_P_State_P_Protocol_P_SrcIP.
- Raw-only fields: smac, dmac, soui, doui, sco, dco.
The comparison is case-insensitive for names but preserves source spellings. Workbook-only features are not synthesized into the raw data.

| Field | Role | Evidence | Leakage risk | Recommended treatment |
|---|---|---|---|---|
| pkSeqID | row identifier | Workbook calls it a row identifier. | high | Exclude from predictors; retain as audit key only. |
| stime | flow start time | Source schema and paper define record start time; scenario scripts ran at scheduled times. | high for random split; potential scenario/time proxy | Exclude from primary predictors; use for temporal ordering/split analysis. |
| flgs | flow flags | Paper describes flow-state flags. | medium; testbed/tool behavior may be scenario-specific | Candidate behavioral feature; report ablation and unseen-vector split. |
| proto | network protocol | Paper describes protocol field and categories use protocols. | medium/high for attack taxonomy; may encode scenario | Keep only with protocol/category leakage analysis; report ablation. |
| saddr | source IP address | Paper says labels were assigned using source/destination address values. | very high; direct label-generation proxy | Exclude from primary predictors; separate leakage ablation only. |
| sport | source port | Flow endpoint field in source schema and five-tuple. | medium/high; may identify service or scenario | Test separately; do not use as sole evidence of generalization. |
| daddr | destination IP address | Paper says labels were assigned using source/destination address values. | very high; direct label-generation proxy | Exclude from primary predictors; separate leakage ablation only. |
| dport | destination port | Flow endpoint field; dataset scenarios target services/ports. | medium/high; service/scenario proxy | Evaluate ablation and group-held-out performance. |
| pkts | packet count | Paper defines transaction packet count. | low/medium; attack volume may dominate | Candidate behavior feature; report feature-family ablation. |
| bytes | byte count | Paper defines transaction bytes. | low/medium; volume attack proxy | Candidate behavior feature; report feature-family ablation. |
| state | transaction state | Paper defines transaction state. | medium; may reflect tool/scenario pattern | Candidate behavioral feature; assess category and group holdout. |
| ltime | flow end time | Paper defines record last time. | high for random split; temporal/scenario proxy | Exclude from primary predictors; retain for temporal audit. |
| seq | Argus sequence number | Workbook describes it as Argus sequence number. | high; ordering or capture identity proxy | Exclude from primary predictors unless documented otherwise; ablate. |
| dur | flow duration | Paper defines total duration. | low/medium; attack-pattern proxy | Candidate behavior feature; inspect derivation and ablate. |
| mean | aggregate duration statistic | Workbook describes average duration of aggregated records. | medium; aggregation/window dependence may leak related flows | Retain only after derivation review; group identical/related vectors. |
| stddev | aggregate duration statistic | Workbook describes standard deviation of aggregated records. | medium; aggregation/window dependence may leak related flows | Retain only after derivation review; report ablation. |
| smac | source MAC address | Present in raw schema; omitted from bundled feature workbook. | high/unknown; endpoint identity | Exclude until field semantics and label dependence are verified. |
| dmac | destination MAC address | Present in raw schema; omitted from bundled feature workbook. | high/unknown; endpoint identity | Exclude until field semantics and label dependence are verified. |
| sum | aggregate duration statistic | Workbook describes total duration of aggregated records. | medium; aggregation/window dependence may leak related flows | Retain only after derivation review; report ablation. |
| min | aggregate duration statistic | Workbook describes minimum duration of aggregated records. | medium; aggregation/window dependence may leak related flows | Retain only after derivation review; report ablation. |
| max | aggregate duration statistic | Workbook describes maximum duration of aggregated records. | medium; aggregation/window dependence may leak related flows | Retain only after derivation review; report ablation. |
| soui | source OUI/vendor-related field | Present in raw schema; omitted from bundled workbook. | high/unknown; endpoint identity proxy | Exclude until authoritative semantics and leakage are established. |
| doui | destination OUI/vendor-related field | Present in raw schema; omitted from bundled workbook. | high/unknown; endpoint identity proxy | Exclude until authoritative semantics and leakage are established. |
| sco | source code field | Present in raw schema; omitted from bundled workbook. | unknown; possible endpoint/location proxy | Exclude until authoritative field definition is available. |
| dco | destination code field | Present in raw schema; omitted from bundled workbook. | unknown; possible endpoint/location proxy | Exclude until authoritative field definition is available. |
| spkts | directional packet count | Paper defines source-to-destination packet count. | low/medium; scenario/volume proxy | Candidate behavior feature; test feature-family ablation. |
| dpkts | directional packet count | Paper defines destination-to-source packet count. | low/medium; scenario/volume proxy | Candidate behavior feature; test feature-family ablation. |
| sbytes | directional byte count | Paper defines source-to-destination byte count. | low/medium; scenario/volume proxy | Candidate behavior feature; test feature-family ablation. |
| dbytes | directional byte count | Paper defines destination-to-source byte count. | low/medium; scenario/volume proxy | Candidate behavior feature; test feature-family ablation. |
| rate | packet rate | Paper defines total packets per second. | medium; attack-generation rate may be highly scenario-specific | Candidate behavior feature; report rate-family ablation. |
| srate | directional packet rate | Paper defines source-to-destination packets per second. | medium; attack-generation rate may be highly scenario-specific | Candidate behavior feature; report rate-family ablation. |
| drate | directional packet rate | Paper defines destination-to-source packets per second. | medium; attack-generation rate may be highly scenario-specific | Candidate behavior feature; report rate-family ablation. |
| attack | binary target | Source defines 0 normal and 1 attack. | complete target leakage if used as predictor | Target for binary experiment only; never predictor. |
| category | multiclass target | Source defines traffic category. | target leakage for category/subcategory experiments | Target only when explicitly selected; never predictor. |
| subcategory | multiclass target | Source defines traffic subcategory. | target leakage for subcategory experiment | Target only when explicitly selected; never predictor. |

## 8. Evaluation split feasibility

| Approach | Status | What it can establish | Limitation |
|---|---|---|---|
| documented scenario/session grouping | not established | Unseen-session generalization only if an authoritative key/mapping is later verified. | Do not use shard number, seq, IP, or class label as a guessed session key. |
| five-tuple grouped sensitivity | computationally feasible; group meaning limited | No identical five-tuple crosses partitions, if grouped before splitting; this tests endpoint/protocol separation only. | A five-tuple may span separate connection events and is not a documented run/session key. Class balance and fold feasibility have not been evaluated; do not call this session-disjoint. |
| temporal holdout | conditionally feasible | Later-time temporal holdout, after selecting boundaries without model outcomes. | Without schedule mapping, this is not proven unseen-scenario/session testing; normal background can span attack windows. |
| exact predictor-vector grouped split | trivially satisfied; not a meaningful group split | No exact current 31-field vector can occur in both partitions; after leakage-screened predictors are frozen, recompute grouping and use it only for unseen-vector claims. | Every current vector is unique, so this constraint does not isolate related flows or sessions. Recompute after freezing a leakage-screened predictor set; do not claim unseen-session generalization. |
| random stratified split | diagnostic only | Random-split baseline for comparability only. | Can split repeated five-tuples and scenario-correlated flows across partitions; not the primary generalization claim. |

No session-disjoint claim is justified without an authoritative run/session key or mapping. Because the current 31-field vectors are all unique, exact-vector grouping adds no separation beyond a row-level partition. Recompute on a frozen, leakage-screened feature set; consider temporal holdout only for a later-time claim.

## 9. Final decisions

A. **Raw record count:** 73,370,443.
B. **Exact label distributions:** section 3 and combined_label_distributions.csv.
C. **Malformed, missing, and duplicate status:** sections 2, 4, and 5. Malformed rows are retained in source and indexed, not silently discarded.
D. **Conflicting-label vectors:** exact counts by source are in duplicate_analysis.csv.
E. **Ground Truth reconciliation:** section 6. No join was performed; only candidate-key cardinality and safe unique-key comparisons were used.
F. **Predictors:** never include the selected target or pkSeqID. Exclude saddr and daddr from primary attack classification because the paper says address values were used for labeling. Treat time, sequence, endpoint, MAC/OUI/code, protocol, and rate/statistical fields as specified in section 7.
G. **Split:** exact predictor-vector grouping can test unseen vectors after review. Session grouping is unverified. A temporal split supports temporal generalization only unless a run schedule is established.
H. **Model training:** no model was trained. Do not train until the audit is complete, label distributions and leakage exclusions are reviewed, and the split/predictor contract is frozen.
I. **Recommended next experiment:** binary attack-versus-normal classification on raw labels after freezing a leakage-screened predictor set. Use a predeclared temporal holdout for a later-time generalization claim, or an authoritative run/session grouping if a source mapping is verified. Recompute exact-vector groups on the frozen predictors; the current 31-field vectors are all unique and provide no meaningful grouping. Treat random stratification as diagnostic. Keep category/subcategory as a separate attack-taxonomy task, not severity.

## 10. Artifact index and stage status

Machine-readable outputs are in results/bot_iot_full_audit_v1/. run_status.json records stage state; config_used.json and run_metadata.json record provenance. Main artifacts include per_file_counts.csv, combined_label_distributions.csv, missingness.csv, invalid_numeric_values.csv, duplicate_analysis.csv, candidate_key_cardinality.csv, ground_truth_reconciliation_summary.json, predictor_leakage_review.csv, evaluation_split_feasibility.csv, and source_schemas.csv.

- archive_integrity: complete
- complete_streaming_record_quality_scan: complete
- exact_disk_backed_duplicate_audit: complete
- full_candidate_key_cardinality_and_reconciliation: complete
- predictor_and_split_review: complete
- schema_and_adapter_validation: complete
- Recovery: Resuming an incomplete run whose prior state was running; unfinished partition scratch is retained.
- Recovery: Resuming an incomplete run whose prior state was running; unfinished partition scratch is retained.
- Recovery: Header audit correction: the initial full Ground Truth scan included its 10 CSV header rows. Those quality outputs were invalidated; rerun skips Ground Truth headers and recomputes the affected stages. config_used_before_header_fix.json preserves the initial config.
- Recovery: Post-run QA correction: fixed exact matched-record multiplicity undercount in report logic; the verified cardinality histogram has no non-unique candidate keys, so corrected count equals the exact one-to-one pair count. Clarified that all current raw 31-field predictor vectors are unique, making vector grouping vacuous; session/run grouping remains unverified.
- Recovery: Post-run report clarification: label conflicts were tested for exact predictor-vector groups; they were not tested for complete-row, identifier, or five-tuple groups. Those metrics are now N/A rather than misleading zeroes. Added five-tuple grouped sensitivity as a limited candidate, not a session key.
