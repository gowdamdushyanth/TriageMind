# BoT-IoT Archive Preflight v1

**Audit date:** 2026-12-06 (Asia/Kolkata)  
**Scope:** Read-only inspection of the two already-downloaded archives and relevant project reports/scripts. No archive was extracted or modified; no model was trained; no experiment output was written.

## Executive result

Both archives are present, readable as ZIP files, have unique internal member paths, and their members pass the ZIP CRC scan. The raw archive contains 74 headerless traffic CSV shards with 35 fields per sampled first record, plus a feature-name CSV and an Excel description. The separate Ground Truth archive contains 10 semicolon-delimited CSVs with 37 fields each. Both archive sets contain label fields, but a global row-to-row reconciliation has not been performed. A targeted sample found exact and non-exact matches, so the ground-truth archive must not be joined to raw rows without full reconciliation.

**BoT-IoT classification is not yet evaluated. Training should not begin until full-row schema/label audits and a defensible split key are completed.**

## 1. Prior reports and project implementation inspected

- docs/FINAL_RESEARCH_PROGRESS_REPORT_V3.md
- docs/RESEARCH_PROGRESS_REPORT_STAGES_1_TO_4.md
- docs/DATASET_ACQUISITION_MANIFEST_V3.md
- results/bot_iot/INSPECTION_AND_BLOCKER.md
- results/bot_iot_v2/INSPECTION_AND_BLOCKER.md
- src/datasets/adapters.py
- configs/cross_dataset_mapping_v2.json

The earlier reports accurately state that the archives had not been opened or processed at the time of those audits. This preflight supersedes only that earlier archive-inspection blocker: it does not change prior results, and it does not count as model evaluation. The existing adapter can stream raw shards in chunks using the embedded feature-name member; it deliberately reads the separate Ground Truth files independently and does not merge or relabel them.

## 2. Archive inventory and integrity

| Archive | Exact bytes | Created (filesystem) | Last modified | SHA-256 | ZIP members | Uncompressed member bytes | Compression |
|---|---:|---|---|---|---:|---:|---|
| raw.zip | 16,707,672,807 | 2026-12-05T12:58:50.488315+05:30 | 2026-12-05T13:25:04.214850+05:30 | fee34627fe768c14b089b1e627007b146d35fcbdf4c351ebdd3ab022bc1a94f4 | 76 | 16,707,654,919 | all stored |
| Ground Truth.zip | 17,874,603,553 | 2026-12-05T12:59:02.038429+05:30 | 2026-12-05T13:54:01.776701+05:30 | 8001444a7d0918cf91ec70b6a6a2151cb59ddbeb34a4f7bebd845663f735a000 | 10 | 17,874,601,561 | all stored |

- SHA-256 values were computed over the complete archive byte streams; archives were not rewritten.
- A full ZIP member CRC scan returned no bad member for either archive (ZipFile.testzip() returned None).
- Internal duplicate member paths: raw.zip: 0; Ground Truth.zip: 0. Exact member basename overlap between the two archives: 0.
- ZIP members use stored mode, so extraction would create about 32.2 GiB of file payload.

## 3. Complete ZIP member manifest

Compressed and uncompressed sizes are copied from each ZIP central-directory entry. CRC is CRC-32. The listed directory names are path prefixes; neither ZIP has separate directory entries.

| Archive | Internal member path | Compressed bytes | Uncompressed bytes | CRC-32 | Method |
|---|---|---:|---:|---|---|
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_1.csv | 242,960,072 | 242,960,072 | 2dd07f41 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_10.csv | 223,009,426 | 223,009,426 | 70097c1e | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_11.csv | 224,653,332 | 224,653,332 | f61509b1 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_12.csv | 220,742,538 | 220,742,538 | 850705cd | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_13.csv | 225,398,900 | 225,398,900 | c3ad9a37 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_14.csv | 226,420,339 | 226,420,339 | 5b0bb8da | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_15.csv | 230,198,330 | 230,198,330 | 1fe135b2 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_16.csv | 232,127,722 | 232,127,722 | dd007b81 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_17.csv | 227,005,824 | 227,005,824 | a18161ea | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_18.csv | 230,218,543 | 230,218,543 | 6236b04d | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_19.csv | 230,369,284 | 230,369,284 | a5f40cfa | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_2.csv | 243,215,846 | 243,215,846 | b6d15df0 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_20.csv | 222,021,189 | 222,021,189 | b118eafd | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_21.csv | 232,941,538 | 232,941,538 | e2c566c6 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_22.csv | 231,799,245 | 231,799,245 | c42a32ab | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_23.csv | 231,758,732 | 231,758,732 | d8289cdf | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_24.csv | 232,283,189 | 232,283,189 | 744c4c4e | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_25.csv | 231,263,608 | 231,263,608 | c96cd071 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_26.csv | 220,991,844 | 220,991,844 | 30b75646 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_27.csv | 233,225,987 | 233,225,987 | 18873c42 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_28.csv | 228,904,249 | 228,904,249 | 644e149f | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_29.csv | 233,227,943 | 233,227,943 | 69f0dba5 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_3.csv | 224,346,044 | 224,346,044 | 2b1c7668 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_30.csv | 231,147,288 | 231,147,288 | 8159672c | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_31.csv | 223,691,206 | 223,691,206 | 805c0359 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_32.csv | 232,987,901 | 232,987,901 | d057bb6b | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_33.csv | 222,402,226 | 222,402,226 | 9c3b05e8 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_34.csv | 232,312,877 | 232,312,877 | a537b4d9 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_35.csv | 227,977,581 | 227,977,581 | 728a1ea1 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_36.csv | 230,518,669 | 230,518,669 | 0c9dac99 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_37.csv | 227,332,997 | 227,332,997 | 4c34144f | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_38.csv | 228,386,655 | 228,386,655 | 64cbf8be | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_39.csv | 228,668,546 | 228,668,546 | 7a74c0e2 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_4.csv | 224,779,803 | 224,779,803 | ad928125 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_40.csv | 222,295,916 | 222,295,916 | 5bdcb332 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_41.csv | 229,957,977 | 229,957,977 | c0de3ea5 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_42.csv | 221,963,738 | 221,963,738 | d6bbccc9 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_43.csv | 222,940,196 | 222,940,196 | 7f05c7a2 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_44.csv | 225,388,956 | 225,388,956 | 38c37e1f | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_45.csv | 228,919,743 | 228,919,743 | 8f3b073d | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_46.csv | 228,601,428 | 228,601,428 | 20581e1e | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_47.csv | 218,652,568 | 218,652,568 | a4ac6fe9 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_48.csv | 216,406,211 | 216,406,211 | 71bcbedb | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_49.csv | 223,013,183 | 223,013,183 | b0b33783 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_5.csv | 224,440,480 | 224,440,480 | 41a37027 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_50.csv | 223,004,769 | 223,004,769 | 82885ff8 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_51.csv | 211,063,041 | 211,063,041 | 54902f6c | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_52.csv | 224,341,743 | 224,341,743 | 6f089ab2 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_53.csv | 228,424,898 | 228,424,898 | 1a9847d9 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_54.csv | 228,432,614 | 228,432,614 | be50562a | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_55.csv | 229,668,480 | 229,668,480 | 2f700947 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_56.csv | 237,409,774 | 237,409,774 | 89258e7a | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_57.csv | 236,065,013 | 236,065,013 | da75adc8 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_58.csv | 235,194,178 | 235,194,178 | a7330613 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_59.csv | 234,736,689 | 234,736,689 | 539639ba | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_6.csv | 221,144,837 | 221,144,837 | 53b9555f | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_60.csv | 236,619,323 | 236,619,323 | cbb45c6e | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_61.csv | 237,866,986 | 237,866,986 | 3316fe8f | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_62.csv | 238,025,778 | 238,025,778 | 13573f9f | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_63.csv | 235,919,705 | 235,919,705 | 30acfe80 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_64.csv | 231,868,957 | 231,868,957 | 0f0640a4 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_65.csv | 228,823,029 | 228,823,029 | a4480274 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_66.csv | 228,463,560 | 228,463,560 | bb49a4a4 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_67.csv | 224,491,523 | 224,491,523 | c6af0bd0 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_68.csv | 224,111,574 | 224,111,574 | 06199ecb | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_69.csv | 224,656,463 | 224,656,463 | e6f5a002 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_7.csv | 223,820,790 | 223,820,790 | 1ed2a5de | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_70.csv | 206,175,274 | 206,175,274 | cc122198 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_71.csv | 225,922,359 | 225,922,359 | c2d71e94 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_72.csv | 227,949,946 | 227,949,946 | aaca1155 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_73.csv | 227,278,547 | 227,278,547 | 0bcff36f | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_74.csv | 82,395,196 | 82,395,196 | 58944527 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_8.csv | 224,542,791 | 224,542,791 | 15176e3e | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_9.csv | 217,356,255 | 217,356,255 | c8bec2f9 | stored |
| raw.zip | Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_Feature_Names.csv | 203 | 203 | 00d5d079 | stored |
| raw.zip | Features Explanation/Total Feature Description.xlsx | 10,755 | 10,755 | 801381dc | stored |
| Ground Truth.zip | Ground Truth/Data_exfiltration.csv | 38,420 | 38,420 | 6afb933c | stored |
| Ground Truth.zip | Ground Truth/DDoS_HTTP.csv | 5,026,641 | 5,026,641 | bd11eab7 | stored |
| Ground Truth.zip | Ground Truth/DDoS_TCP.csv | 4,714,410,401 | 4,714,410,401 | 0c7cffc5 | stored |
| Ground Truth.zip | Ground Truth/DDoS_UDP.csv | 4,649,898,137 | 4,649,898,137 | 23306024 | stored |
| Ground Truth.zip | Ground Truth/DoS_HTTP.csv | 7,519,542 | 7,519,542 | 91cc1c5a | stored |
| Ground Truth.zip | Ground Truth/DoS_TCP.csv | 2,967,359,033 | 2,967,359,033 | f9bf6e79 | stored |
| Ground Truth.zip | Ground Truth/DoS_UDP.csv | 5,050,532,775 | 5,050,532,775 | a8ef34d8 | stored |
| Ground Truth.zip | Ground Truth/Keylogging.csv | 413,480 | 413,480 | 2e5940f9 | stored |
| Ground Truth.zip | Ground Truth/OS_Scan.csv | 95,061,313 | 95,061,313 | 727d1825 | stored |
| Ground Truth.zip | Ground Truth/Service_Scan.csv | 384,341,819 | 384,341,819 | 62391a99 | stored |

### Contents by archive

- raw.zip (76 members): 74 files named Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_1.csv through _74.csv; Entire Dataset/UNSW_2018_IoT_Botnet_Dataset_Feature_Names.csv; and Features Explanation/Total Feature Description.xlsx.
- Ground Truth.zip (10 members): Ground Truth/Data_exfiltration.csv, DDoS_HTTP.csv, DDoS_TCP.csv, DDoS_UDP.csv, DoS_HTTP.csv, DoS_TCP.csv, DoS_UDP.csv, Keylogging.csv, OS_Scan.csv, and Service_Scan.csv.
- No exact paths or basenames overlap between archives. This is a filename finding only; it does not establish record-level uniqueness or non-overlap.

## 4. Actual schema and label findings

### Raw archive

The feature-name member is one comma-delimited header row. It defines 35 columns:

    pkSeqID, stime, flgs, proto, saddr, sport, daddr, dport, pkts, bytes, state, ltime, seq, dur, mean, stddev, smac, dmac, sum, min, max, soui, doui, sco, dco, spkts, dpkts, sbytes, dbytes, rate, srate, drate, attack, category, subcategory

The final raw field name has a trailing space (subcategory ). The 74 shard CSVs have no header row; the first parsed record of each shard had 35 comma-separated fields, consistent in width with the feature-name file. This is a first-record structural check, not a full-file malformed-row or record-count audit.

- Label fields present in the raw shards: attack (sample values 0/1), category, and subcategory.
- Example sampled labels: raw shard _1.csv starts with attack=0, category=Normal, subcategory=Normal; _2.csv starts with attack=1, category=Reconnaissance, subcategory=Service_Scan; _35.csv starts with attack=1, category=DDoS, subcategory=UDP. These examples are not class-distribution counts.
- The Excel description workbook has 46 feature/label entries. It does not map one-to-one to the 35-column raw CSV schema: it lists derived/encoded fields not present in the raw header and omits raw fields smac, dmac, soui, doui, sco, and dco. Resolve this schema-version discrepancy before selecting predictors.
- The workbook describes pkSeqID as a row identifier and stime as record start time. Descriptions for fields absent from the actual raw CSVs must not be treated as part of the current schema.

### Ground Truth archive

Each of the 10 files is semicolon-delimited and has 37 header fields: 34 fields shared with raw (after explicit header normalization), plus dir, srcid, and record; it does not have raw pkSeqID. One file, Ground Truth/DoS_HTTP.csv, spells the final label header subsubcategory instead of subcategory. Do not silently normalize that source header without recording it in any derived schema.

The Ground Truth files contain the same label types (attack, category, and a subcategory field) as the raw shards. A category-specific filename does not mean every row has that attack label: the first two sampled rows from Data_exfiltration.csv were attack=0, Normal, Normal; the first sampled rows from several other category-named files were normal too.

### Targeted raw-to-ground-truth sample reconciliation

A one-pass scan over the raw archive searched the first two rows of DDoS_HTTP.csv and the first two rows of Data_exfiltration.csv by timestamp. Each of the four timestamps occurred exactly once among the raw shards:

| Ground Truth sample | Label in sample | Raw occurrence | Common-field comparison |
|---|---|---|---|
| DDoS_HTTP.csv, row 1 (stime=1528102921.344614) | attack / DDoS / HTTP | once, shard _35.csv | exact across all 34 shared fields |
| DDoS_HTTP.csv, row 2 (stime=1528102921.345212) | attack / DDoS / HTTP | once, shard _35.csv | exact across all 34 shared fields |
| Data_exfiltration.csv, row 1 (stime=1529283982.483604) | normal / Normal / Normal | once, shard _2.csv | 6 of 34 differ: mean, stddev, sum, min, max, drate |
| Data_exfiltration.csv, row 2 (stime=1529283952.847683) | normal / Normal / Normal | once, shard _2.csv | ltime differs; other 33 match |

This timestamp search is not a join-key validation across all records. stime plus the documented flow tuple (saddr, sport, daddr, dport, proto) is a candidate key to test, not an approved join key. Before joining, measure key missingness, multiplicity, coverage, label agreement, and feature mismatches over all records; retain unmatched or conflicting rows for review. The raw archive already carries labels and can be audited independently of a Ground Truth join.

### Label meaning and provenance

The archives contain no README, licence text, or run/session mapping document. The included Excel file is feature-description material. The original authors’ paper describes simulated and legitimate IoT network traffic from a testbed and Argus-generated flows. It defines attack as 0 for normal and 1 for attack, and describes category/subcategory labels. It also says different scenarios were scheduled at different times, identifies pkSeqID as a row identifier, and describes the five-tuple saddr/sport/daddr/dport/proto as a flow identifier at a given time. The paper says label assignment used address values.

- attack, category, and subcategory are traffic/attack-classification targets, not severity labels.
- IP addresses are high-risk predictors because the paper describes labels being assigned using source/destination addresses. Exclude saddr and daddr from the primary predictor set or report a controlled leakage ablation.
- Exclude pkSeqID from predictors. Evaluate stime, ltime, seq, endpoint/port fields and flow-derived aggregates for temporal, scenario, or identifier leakage before deciding their use.
- A positive attack label identifies a testbed attack flow; it does not establish real-world compromise impact or four-level incident severity.

Source: Koroniotis et al., [“Towards the Development of Realistic Botnet Dataset in the Internet of Things for Network Forensic Analytics: Bot-IoT Dataset”](https://arxiv.org/html/1811.00701v1), especially the flow extraction, feature/label definitions, time-scheduled scenarios, and preprocessing sections.

## 5. Duplicate, overlap, and record-count status

- Duplicate ZIP member names were checked and none were found. This does not count duplicate CSV records.
- No duplicate complete rows, repeated feature vectors, or conflicting labels have been counted in either archive. No rows have been removed or relabeled.
- Exact row totals per CSV, label distributions, null counts, malformed-row counts, within-archive duplicate counts, and complete cross-archive join coverage remain unmeasured. ZIP central-directory sizes are not data-row counts.
- The four sample timestamps were searched across the full raw archive and each appeared once; this does not prove global timestamp uniqueness.

## 6. Group-disjoint evaluation feasibility

**Status: plausible in principle, not yet verified from the local fields.** The raw schema has no explicit incident, scenario, campaign, capture-session, or run ID. pkSeqID is a row identifier; seq is an Argus sequence number. The source paper says attack scenarios were scheduled at different times and capture files were separated by scenario, but the local 74 shard names do not expose a documented session key or mapping to capture runs. Do not use shard number, seq, IP address, or category as a session key without independent justification.

Recommended decision path:

1. Seek an authoritative capture/run schedule or documented mapping from local shards/timestamps to attack episodes. If available, group each episode wholly into one partition.
2. If no mapping is available, use a temporal holdout only after defining time blocks independently of model outcomes and checking correspondence to documented scenario boundaries. Call this temporal generalization, not unseen-session generalization.
3. At minimum, keep identical predictor vectors together and report a vector-group-disjoint experiment. It tests unseen vectors only, not unseen sessions.
4. Split groups before preprocessing/model selection; fit transformations on training data only and reserve the final test partition.
5. Report class distribution by partition. If grouping causes absent or severely imbalanced classes, disclose that rather than breaking groups to force stratification.

## 7. Disk and extraction assessment

- C: drive free space at the check: 327,246,897,152 bytes (304.77 GiB).
- Full extraction would require approximately 34,582,256,480 bytes (32.20 GiB) of payload, before filesystem overhead or experiment outputs.
- Estimated free space afterward, based on this snapshot: 292,664,640,672 bytes (272.57 GiB).
- Full extraction is technically feasible but unnecessary for inspection. The existing adapter streams members in 100,000-row chunks.
- Preferred approach: process directly from ZIP members, write approved derived artifacts only into a new versioned output directory, and leave source archives untouched. Recheck disk space before derived writes. Do not extract into the source dataset directory or overwrite any existing result.

## 8. Exact next steps before model training

1. Freeze this archive baseline: retain SHA-256 values, manifest, and source citation in experiment metadata.
2. Stream-audit every raw shard: validate every row against the 35-column schema; record per-shard row counts, parse errors, nulls, label distributions, category/subcategory cross-tabs, and identifier ranges. Do not discard malformed or duplicate rows.
3. Audit all 10 Ground Truth files independently: counts, schemas, labels, duplicate keys, and source fields. Record the DoS_HTTP header typo in any derived schema mapping.
4. If using Ground Truth, reconcile it to raw on a candidate composite key; publish match cardinality, unmatched rows, duplicate-key cases, feature agreement, and label conflicts. Do not join by timestamp or filename alone.
5. Resolve the workbook/raw-schema discrepancy. Define a versioned target and predictor contract. Exclude target fields and pkSeqID; investigate address-based label leakage and time/scenario identifiers.
6. Establish a defensible group key from capture/session documentation. If unavailable, explicitly choose temporal-window or exact-feature-vector grouping and limit the claim accordingly.
7. Only after these checks, create a new experiment directory such as results/bot_iot_full_v1/ with config, split membership, preprocessing metadata, artifacts, metrics, and checksums. Preserve prior results.
8. Then train baseline models for the declared target(s), report accuracy, macro-F1, balanced accuracy, class-wise precision/recall/F1 and confusion matrices, and state group-split limitations. This archive audit contains no model metrics.

## 9. Remaining blockers

- Full row counts and label distributions have not been computed.
- Full-schema validity and duplicate/conflicting-record audits have not been computed.
- Ground Truth-to-raw reconciliation has only been checked on four sampled rows: two exact matches and two with feature discrepancies.
- The feature workbook and actual raw CSV schema differ; predictor selection is not frozen.
- No authoritative local run/session key is present; a session-level group-disjoint split has not been established.
- No BoT-IoT classifier has been trained or evaluated.

## Final status

- **Successfully verified:** Both archive files, byte sizes, filesystem timestamps, SHA-256 values, ZIP CRC scan, complete internal member names and sizes, duplicate member-path status, sampled schemas, candidate labels, and four targeted sample matches.
- **Can safely be processed:** Raw shards can be streamed from the existing ZIP in chunks without extraction. Current disk space also permits full extraction, though that is not required. Raw labels can be audited without joining Ground Truth.
- **Still blocked:** Training is pending full row/schema/label/duplicate audits, predictor leakage review, full reconciliation if Ground Truth is used, and a justified group-split strategy.
- **Can BoT-IoT training begin now? No.** The archives are now inspected, but required data-quality, label, predictor, and group-split checks are incomplete.
