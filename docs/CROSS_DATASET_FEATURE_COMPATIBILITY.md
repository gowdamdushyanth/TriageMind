# UNSW-NB15 to ToN-IoT Feature Compatibility

## Scope

The historical transfer model uses six numeric fields. The local UNSW dictionary is `data/datasets/unsw_nb15/NUSW-NB15_features.csv` (CP1252 encoding); project provenance is in `docs/DATA_PROVENANCE.md`. The repository has no ToN-IoT feature dictionary or units specification: local evidence is the CSV header, observed types, and values. Consequently none of these mappings is source-verified. Similar names or transfer performance do not establish equivalence.

| UNSW feature | ToN-IoT feature | Meaning in local source evidence | Units | Historical preprocessing | Compatibility assessment | Evidence source |
|---|---|---|---|---|---|---|
| `dur` | `duration` | UNSW dictionary: record total duration. ToN-IoT definition is not documented locally. | UNSW dictionary does not state a unit; ToN-IoT units unknown. | Numeric coercion; infinities to missing; median imputation fit on UNSW training rows; no scaling. | Candidate only. Extractor, measurement unit, aggregation and timing boundaries require source confirmation. Local p99: 45.35 vs 117.90; ToN-IoT maximum 93,516.93 vs 60.00. | UNSW dictionary row 7; local ToN-IoT CSV header; `docs/DATA_PROVENANCE.md`. |
| `spkts` | `src_pkts` | UNSW: source-to-destination packet count. ToN-IoT meaning is inferred from its name only. | Packet counts; exact ToN-IoT direction/orientation undocumented locally. | Same conversion/imputation pipeline. | Candidate only. Flow orientation, retransmission accounting and collection semantics need verification. | UNSW dictionary row 17 (`Spkts`); local ToN-IoT CSV header. |
| `dpkts` | `dst_pkts` | UNSW: destination-to-source packet count. ToN-IoT meaning is inferred from its name only. | Packet counts; exact ToN-IoT direction/orientation undocumented locally. | Same conversion/imputation pipeline. | Candidate only. Destination direction and counting semantics need verification. | UNSW dictionary row 18 (`Dpkts`); local ToN-IoT CSV header. |
| `sbytes` | `src_bytes` | UNSW: source-to-destination transaction bytes. ToN-IoT definition is not documented locally. | Bytes are implied by the UNSW name/description; ToN-IoT unit and header/payload accounting unknown. | Same conversion/imputation pipeline. | Candidate only. Whether counts include headers, payload, transactions, or aggregates is unverified. | UNSW dictionary row 8; local ToN-IoT CSV header. |
| `dbytes` | `dst_bytes` | UNSW: destination-to-source transaction bytes. ToN-IoT definition is not documented locally. | Bytes are implied by the UNSW name/description; ToN-IoT unit and header/payload accounting unknown. | Same conversion/imputation pipeline. | Candidate only. Direction and accounting semantics are unverified. | UNSW dictionary row 9; local ToN-IoT CSV header. |
| `response_body_len` | `http_response_body_len` | UNSW dictionary name is `res_bdy_len`: actual uncompressed content size transferred from the server HTTP service. The local UNSW CSV column uses `response_body_len`; ToN-IoT semantics are not documented locally. | Content length/bytes implied for UNSW; ToN-IoT units and extraction rules unknown. | Same conversion/imputation pipeline. | Candidate only, with major sparsity shift: 93.56% zero in UNSW vs 99.87% in ToN-IoT. HTTP filtering and body-length measurement require verification. | UNSW dictionary row 26; UNSW CSV header; local ToN-IoT CSV header. |

## Label and preprocessing audit

Both datasets use `label=0` for their normal category and `label=1` for non-normal attack categories; the per-row category cross-tabs had zero inconsistencies in the existing read-only audit. This confirms binary label direction only; it does not align attack subtypes or establish equivalent samples.

The historical script applies `pandas.to_numeric(errors="coerce")`, replaces positive and negative infinity with missing values, and uses a median imputer in a pipeline fit on UNSW training data. It does not scale the six numeric features. The ToN-IoT target labels are used only for evaluation in that historical transfer experiment. The `trans_depth` to `http_trans_depth` mapping is excluded: local ToN-IoT stores the field as text and 210,740/211,043 values fail numeric coercion. The same-name `proto` and `service` fields are categorical, have different vocabularies, and are not included in the historical six-feature model.

The read-only checker `scripts/validate_cross_dataset_feature_compatibility.py` verifies the mapped columns, UNSW dictionary rows, observed raw dtypes, numeric coercion/missingness, unit-evidence declaration, and label direction. It writes new artifacts only to `results/cross_dataset_compatibility_v1/`; it does not train a model or alter historical transfer results. The machine-readable mapping is `configs/cross_dataset_feature_compatibility.json`.

## What remains before corrected transfer modeling

An investigator must obtain authoritative ToN-IoT definitions and verify duration unit/boundaries, source/destination orientation, packet and byte accounting, and HTTP inclusion/content-length semantics. Record dataset release and extraction provenance, then freeze or exclude each feature before training. Resolve the UNSW `response_body_len`/dictionary `res_bdy_len` naming difference. If primary mappings cannot be verified, report the transfer experiment as a measurement-compatibility limitation rather than selecting a mapping based on target performance. The historical transfer output remains unchanged.


## Training guard update (2026-12-05)

`scripts/train_cross_dataset_baseline.py` now refuses to create transfer outputs unless every feature mapping is explicitly marked verified, has verified units, has an authoritative source URL, and the config authorizes training. The current UNSW?ToN mapping config does not meet these conditions, so a new cross-dataset model was **not** trained. Historical transfer outputs are unchanged diagnostics. Confirm units, orientation, aggregation and feature semantics from authoritative ToN-IoT documentation before revising the mapping file. Tests verify both rejection of the current config and acceptance only of a fully source-backed mapping fixture.
