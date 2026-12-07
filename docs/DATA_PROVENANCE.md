# Dataset and Knowledge-Base Provenance

Record this manifest with experiment outputs. SHA-256 values identify the exact local files audited on 4 December 2026; regenerate them if any data file changes.

| Local file | Known source / version | SHA-256 | Notes |
|---|---|---|---|
| `data/datasets/unsw_nb15/UNSW_NB15_training-set.csv` | UNSW-NB15 partition; official source documents 175,341 training rows. | `BEC7DD5EC88DC2A0CCC7A07879D338395ED7421750F675FD0339E07DFE0648FA` | Local file has 175,341 rows in previous experiment metadata. Cite the UNSW-NB15 dataset papers in the final report. |
| `data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv` | UNSW-NB15 partition; official source documents 82,332 testing rows. | `734FE6642EDF758F7C94D7D9149426B49D202FE8E7BF0BEF47392489C3C0A559` | Keep this test partition isolated from model/threshold selection. |
| `data/datasets/ton_iot/train_test_network.csv` | ToN-IoT network dataset family, UNSW Canberra. | `26DDC513552DE36DE6428B2E578EFAED2B57504C716DFBA847CC0109A64E1974` | Record the exact source download and any transformations that produced this combined local file. Previous result metadata reports 20,569 exact duplicate rows before deduplication. |
| `data/datasets/guide/GUIDE_Train.csv` | Microsoft GUIDE training partition downloaded from the [Microsoft Kaggle dataset page](https://www.kaggle.com/datasets/Microsoft/microsoft-security-incident-prediction); see the [GUIDE paper](https://arxiv.org/abs/2407.09017). | `3D6C286E1353236B3457A011A20CB9A8CEC26A589AB685DAB31DAD261D47B8C3` | 2,425,409,087 bytes; full read-only scan found 9,516,837 evidence rows, 730,778 `(OrgId, IncidentId)` incidents, and 1,666,227 incident-alert associations. There are 22,559 exact repeated complete rows beyond the first. `IncidentGrade` is triage ground truth (TP/BP/FP), not four-band severity; the local CSV has no `Severity` column. The 400-incident annotation pack is metadata-only; reviewers must mark inadequate context insufficient. Keep this multi-gigabyte raw file out of version control. |
| `mitre/enterprise-attack.json` | MITRE ATT&CK Enterprise **19.2**; local STIX collection metadata modified 2026-08-05. 697 active technique objects in the current retrieval loader. | `DC1639CAA5501D720E280CF1CBD8FBE009884A0C9B3E6E9ED9D0C25166C3D8F4` | Use this fixed local copy for reproducible runs; do not silently replace it with the latest bundle. |

Official source pages: [UNSW-NB15 dataset and citation guidance](https://research.unsw.edu.au/projects/unsw-nb15-dataset), [ToN-IoT datasets](https://research.unsw.edu.au/projects/toniot-datasets), and [MITRE ATT&CK STIX data and releases](https://github.com/mitre-attack/attack-stix-data). The UNSW-NB15 source page describes the provided train/test partition and requests citation of the associated dataset papers. The ATT&CK source repository publishes versioned Enterprise STIX collections. Cite the page used and the fixed local version/hash in the report.

## Still required for the final artifact

- Record the original download URL, retrieval date, license/terms, and any preprocessing for each local dataset file. Verify the local ToN-IoT file's derivation rather than assuming it is an unmodified upstream download.
- Record Python, OS, CPU/GPU, RAM, library versions, embedding model ID/revision, Gemini model identifier/date/configuration, and random seeds for each experiment.
- Store a manifest with every final result directory. Keep credentials, raw sensitive alerts, and private annotation records out of version control.
# Recent candidate datasets reviewed (2026-12-05)

`docs/RECENT_DATASET_COMPATIBILITY.md` contains a source-linked review of public candidates. It remains a desk review for the listed CIC, Windows-APT, Edge-IIoTset, Farm-Flow, Gotham, and BigFlow sources. WitFoo Precinct6 is now downloaded locally and inventoried below; do not use the earlier desk-review statement that none of the candidates is local for WitFoo.

The candidate report distinguishes file/record counts actually reported by the release source from values that must be computed after download. Do not infer missing file sizes or class distributions from third-party mirrors. In particular, BigFlow-NIDS's Mendeley v1 record reports 34 attack categories while its linked 2026 article reports 32; resolve the exact release's label values before use. BigFlow also derives from NF-UNSW-NB15-v3 and NF-ToN-IoT-v3, so it is not an independent replication of this project's UNSW/ToN-IoT work.

No network attack category, ATT&CK scenario tag, vendor disposition, GUIDE `IncidentGrade`, or pre-existing product `severity` field is accepted as TriageMind's four-band human severity. The independent evidence pilot now draws from VCDB incident records and WitFoo sanitized incident-linked events; separate blank GUIDE forms remain a distinct, metadata-limited study. Neither study has returned human labels or evaluation results.

## Additional local sources and evidence-packet inputs (2026-12-05)

| Local input | Source snapshot / hash | Use and limits |
|---|---|---|
| `data/datasets/bot_iot/raw.zip` | 16,707,672,807 compressed bytes; 76 members. No upstream checksum pinned. | Full-collection-looking raw flow shards plus feature names and description. Completeness is not proven by filenames/size; raw archive kept separate from ground truth. |
| `data/datasets/bot_iot/Ground Truth.zip` | 17,874,603,553 compressed bytes; 10 CSV members. No upstream checksum pinned. | Source ground-truth tables kept separate. No automatic row join or common-label mapping is performed. |
| `data/datasets/vcdb/raw/VCDB-master.zip` | SHA-256 `cd5af02596e269403e6f3459f329625538418b305c12f754752ed5d23dbb0b4c`; 63,131,769 bytes. | Archived VCDB repository, CC BY-SA 4.0. Current local release commit is not pinned; one JSON parse error. Used as a source of referenced, curated incident evidence, not severity truth. |
| `data/datasets/WitFoo_Precinct6/raw/README.md` | Local data card reports Precinct6 v2.1.0, built 2026-09-22; Hugging Face Hub client version `1.33.0` is a separate software package version, not the dataset release. Dataset card: [Hugging Face](https://huggingface.co/datasets/witfoo/precinct6-cybersecurity). | Local card describes a sanitized companion subset and Apache-2.0. The review packet reads `incident_signals.parquet` (10,518,589 bytes; SHA-256 `378f0a3fe6ad22a46215c66440d1e33fbb41a68668319678d96b400d8de404c6`) with a strict evidence-column allow-list; machine-derived labels, scores, ATT&CK tags, dispositions, and generated reports are withheld. |

The current, spreadsheet-safe 100-case packet, selection rules, hashes for source files and outputs, exact local counts, and cell-length check are recorded in `data/risk_assessment/severity_review_v2/manifest.json`. Its reviewer forms are blank. The source facts were not transformed into four-band labels. The preserved v1 pack is superseded because one evidence JSON cell exceeded the spreadsheet-safe length; use v2 for human review.

## Synopsis-sized GUIDE alert-anchor review pack (2026-12-05)

The synopsis recommends 200–500 labelled alerts. The primary handoff is `data/risk_assessment/guide_synopsis_alert_review_v1/`, containing 400 selected alert anchors, one per unique incident in the existing 400-case GUIDE incident sample. The parent incidents contain 565 associated alerts; only the selected anchor is a review case. Selection, source/output hashes, row-order seed, private-key hash, and spreadsheet cell checks are recorded in that pack's manifest. The evidence remains metadata-only, with no raw logs, human-readable alert narratives, business criticality, or confirmed impact details. The separate 100-case VCDB/WitFoo pack remains an incident-level supplementary pilot and must not be counted as the synopsis alert sample.


## New experiment provenance (2026-12-05)

The isolated model comparison records training and official test SHA-256 values in `results/unsw_model_comparison_v1/experiment_report.json`: training `bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa`, test `734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559`. The run records Python 3.13.14, scikit-learn 1.9.1, pandas 3.0.6, NumPy 2.5.3, seed 42, predictor/excluded-column list, validation fold, model parameters and saved model hashes. New artifacts are isolated under the v1 comparison directory and versioned model directory. Calibration v2 also records the source data/config hashes. The original dataset hashes match the prior manifest; no source CSV was edited. The ten-candidate public-source desk review is `RECENT_DATASET_COMPATIBILITY.md`; no candidate data was downloaded.
