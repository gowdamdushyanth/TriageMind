# UNSW-NB15 / ToN-IoT Compatibility Audit V4

**Status:** Cross-dataset transfer training remains blocked.  
**Scope:** Review all 42 UNSW predictor definitions against the actual local ToN-IoT network table and the official provider documentation available for inspection. No model was trained and no dataset was downloaded or modified.

## Local dataset verification

`data/datasets/ton_iot/train_test_network.csv` was rechecked read-only:

- 29,902,775 bytes;
- 211,043 records and 44 columns;
- SHA-256 `26ddc513552de36de6428b2e578efaed2b57504c716dfba847cc0109a64e1974` (matches the recorded project hash);
- `type` contains normal (50,000), MITM (1,043), and eight 20,000-record attack categories.

The directory contains this single processed network CSV; `Description_stats_datasets` is not present locally. The provider's current official page describes ToN-IoT as a heterogeneous testbed collection. It says the network datasets include Zeek/Bro PCAP, log, and CSV material; describes four processed datasets; and states that `Description_stats_datasets` contains processed-feature definitions and row statistics. It also describes a separate `SecurityEvents_GroundTruth_datasets` folder. This documentation confirms the release organization and collection context, but the accessible page does not provide the individual candidate feature units, flow direction, aggregation boundaries, or exact feature-generation formulas needed here.

The official page's “HERE” download link points to an UNSW SharePoint folder. The browser inspection returned an access error. Therefore the actual file listing, individual documentation filenames, archive formats, and sizes are **not established**. No attempt was made to download or extract a second copy. The exact local file's acquisition source and transformations also remain unverified; matching the official row count/hash in the project does not establish upstream provenance.

The provider page grants free academic research use and asks users to cite its listed papers; commercial use requires asking the dataset author. Confirm the current terms from the provider at the time of any future use.

## All 42 candidate mappings

`results/cross_dataset_compatibility_v4/feature_compatibility_matrix.csv` contains every predictor, the existing UNSW-local definition, any candidate ToN-IoT header field, whether that candidate is present in the local file, missing equivalence dimensions, and a transfer eligibility flag. Counts:

| Compatibility status | Predictors | Interpretation |
|---|---:|---|
| VERIFIED shared | 0 | No pair has source-supported equivalence across meaning, units, direction, aggregation, and collection method. |
| UNVERIFIED local candidates | 10 | A similarly named/candidate ToN-IoT field exists; the semantic contract is not established. |
| No defensible local counterpart | 32 | No candidate counterpart is established from the audited local schema; this does not prove an upstream concept is absent. |

The ten candidate pairs remain exactly the ones already audited: `dur`→`duration`, `proto`→`proto`, `service`→`service`, `state`→`conn_state`, `spkts`→`src_pkts`, `dpkts`→`dst_pkts`, `sbytes`→`src_bytes`, `dbytes`→`dst_bytes`, `trans_depth`→`http_trans_depth`, and `response_body_len`→`http_response_body_len`. Candidate presence is not a verification of equivalence. The official ToN-IoT feature-guide folder could not be opened, so none is promoted.

The existing row-level local audit found no binary label consistency mismatches in either source (`label=0` when its dataset-native category is normal and `label=1` otherwise). This checks local encoding consistency; it does not establish equivalent attack taxonomies, collection conditions, or features. `type` is not harmonized with UNSW `attack_cat` for multiclass transfer.

## Decision and next step

Do not train a new UNSW→ToN-IoT transfer model. Historical transfer results remain diagnostics and are unchanged. The official provider describes an appropriate documentation folder, but its link was inaccessible to this audit and its archive contents/size remain unknown. A human may access the official folder or contact the author and provide the actual feature dictionary/source bundle. Before revising the matrix, record its exact source URL, filename, version, size, hash, and definitions, then verify each candidate's meaning, unit, direction, aggregation, and collection method. Continue to exclude or leave unverified any feature lacking that evidence.

## Reproduction

```powershell
.venv\Scripts\python.exe -m py_compile scripts\build_cross_dataset_v4_compatibility.py
.venv\Scripts\python.exe scripts\build_cross_dataset_v4_compatibility.py
```

The script checks the existing local ToN-IoT checksum and expected 211,043×44 shape, reads only the already-present feature mapping and CSV, and refuses an existing output directory. It does not download, train, or alter any source data or prior results.

## Provider references

- [Official UNSW ToN-IoT provider page](https://research.unsw.edu.au/projects/toniot-datasets) (provider last-updated date shown there: 2 June 2021).
- [Official UNSW-NB15 provider page](https://research.unsw.edu.au/projects/unsw-nb15-dataset).
