# Dataset Acquisition Manifest v3

**Status: prepared for review; no datasets were downloaded.** The official UNSW dataset pages link to SharePoint routes that were not inspectable through the current research browser. The linked file names, exact byte sizes, archive layout and checksum therefore remain unverified. No transfer is authorized by this manifest.

## BoT-IoT 5% sample

| Field | Finding |
|---|---|
| Official source | [UNSW BoT-IoT dataset page](https://research.unsw.edu.au/projects/bot-iot-dataset) |
| Official route | “HERE” link on the source page points to a UNSW SharePoint folder; the storage page could not be inspected here. |
| Offered sample | The page says the 5% sample comprises four files, about 1.07 GB total and about 3 million records. It does not enumerate the four file names or their individual/archive byte sizes. |
| Expected formats | The page describes source formats including PCAP, Argus and CSV. The 5% sample's exact per-file formats must be checked at the download route before approval. |
| Academic reuse | UNSW grants free academic research use in perpetuity and requires citation of the listed dataset publications. Commercial use requires agreement with the authors. This is a dataset-use condition, not a general open-source software licence. |
| Proposed destination | `data/datasets/bot_iot/official_5_percent_v1/raw/` (proposed only; not created). Keep separate from the existing protected archives and full dataset. |
| Storage allowance | Reserve at least 3 GB as a conservative planning allowance for a reported 1.07 GB sample plus temporary/extracted working copies. This is not the publisher's exact transfer size. Confirm actual bytes first. |
| Current local status | Existing full/ground-truth archives were not accessed or changed. No new sample files were downloaded. |
| Before approval | Obtain the exact four filenames, each size, archive-versus-folder packaging, expected extraction size and a visible checksum if provided. Then calculate free-space needs from those actual values. |

## ToN-IoT `Description_stats_datasets`

| Field | Finding |
|---|---|
| Official source | [UNSW ToN-IoT dataset page](https://research.unsw.edu.au/projects/toniot-datasets) |
| Official route | The page's “HERE” link points to a UNSW SharePoint route that could not be inspected here. The official page describes `Description_stats_datasets` as a directory in the dataset release; it does not provide a separately downloadable documentation archive or its size. |
| Contents described by publisher | Feature descriptions for the four processed datasets and normal/attack record statistics. The same page describes a separate `SecurityEvents_GroundTruth_datasets` directory with security-event timestamps and attacker-IP tagging; these are distinct materials and must not be conflated. |
| Expected format and size | Exact documentation filenames, formats, compressed/uncompressed sizes and a standalone retrieval route are not stated on the accessible page. Do not assume a separate small download exists. |
| Academic reuse | UNSW grants free academic research use in perpetuity and requires citation of the eight publications listed on the dataset page. Commercial use requires contacting the author. |
| Proposed destination | `data/datasets/ton_iot/docs/Description_stats_datasets/` (proposed only; not created). Preserve the publisher's original folder structure. |
| Current local status | The project currently has only `data/datasets/ton_iot/train_test_network.csv` (29,902,775 bytes); no official feature-definition directory was found in that dataset folder. No files were downloaded. |
| Before approval | Inspect the official SharePoint contents, identify whether the documentation folder can be downloaded alone, record each exact file and size, and confirm whether access is public or requires account authentication. If only a larger release is offered, report its full transfer and extraction size before approval. |

## Capacity snapshot

At inspection, the C: volume reported 326,926,221,312 free bytes (approximately 304.47 GiB). This is a current machine snapshot, not a guarantee that the space remains available at download time. The BoT-IoT planning allowance is small relative to this snapshot, but ToN-IoT's exact package size remains unknown. No download has been started.

## Reproducibility steps after approval

1. Record publisher URL, access date, exact file list, byte sizes and terms.
2. Download to the proposed versioned raw destination without replacing existing content.
3. Compute SHA-256 for each received archive/file and record extraction listing and sizes.
4. Preserve archives and extracted publisher structures; perform all preprocessing into separate derived directories.
5. Verify academic-use attribution and the dataset's own label definitions before any evaluation.

Publisher pages last show an update date of 2 June 2021. Their linked SharePoint contents must be checked at the time of acquisition; the page-level summary alone is not sufficient to claim exact downloadable files or sizes.
