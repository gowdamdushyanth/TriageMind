# TriageMind Organization Plan

**Status:** The exact historical snapshot/export moves authorized in the user's implementation instruction are complete and hash-verified. No other organization changes were made.  
**Approval gate:** The user authorized only the listed historic moves. Any broader reorganization remains unapproved. WitFoo was re-inventoried at 17:03 IST; see the dataset inventory for the local dataset version and client-version distinction.

## Guiding decision

Most active directories are already grouped by their roles. The safest professional organization is to keep all runtime paths and research data where they are, and group only historical snapshots/exports under a new `archive/` directory. This avoids breaking the fixed paths used by code/configs and preserves every dataset, model, result, database, credential file, and snapshot.

## Proposed file movements

| Source path | Destination path | Reason and evidence | Path/import risk |
|---|---|---|---|
| `backup_2026-12-01/` | `archive/snapshots/backup_2026-12-01/` | Dated 96-file prior project snapshot. Its internal project tree remains unchanged. 74 files are byte-identical to current same-path files; 22 differ. The differing versions are preserved. | No active-code references found. User-authorized move completed; hashes verified in `docs/ARCHIVE_MOVEMENT_MANIFEST.json`. |
| `app/app_backup_before_stage1.py` | `archive/legacy_source/app/app_backup_before_stage1.py` | Historical app snapshot, not imported by active app files. | No active import/reference found; preserve original relative context under archive. |
| `app/views/new_incident_view_before_gemini.py` | `archive/legacy_source/app/views/new_incident_view_before_gemini.py` | Historical pre-Gemini view; current view is `new_incident_view.py`. | No active import/reference found; preserve unchanged. |
| `src/triage/mitre_enrichment_before_dataset.py` | `archive/legacy_source/src/triage/mitre_enrichment_before_dataset.py` | Historical pre-dataset implementation; current imports use `mitre_enrichment.py`. | No active import/reference found; preserve unchanged. |
| `_share/` (five text exports) | `archive/share_exports/_share/` | Concatenated source exports, not imported or executed by the application. Keep all five. | No active path references found; external handoff paths are unknown. |
| `tree_listing.txt` | `archive/snapshots/tree_listing_2026-10-13.txt` | Stale, dated static tree snapshot, not a live inventory. Preserved as historical output. | No active path references found. User-authorized move/rename completed and hash-verified. |

These were moves, not deletions. The nested backup layout and all bytes were preserved. The three legacy source files remain separately recoverable even though some also occur in the dated backup.

## Files and directories to keep in their current locations

- `app/`, active `src/`, `scripts/`, `tests/`, `configs/`, `docs/`, `models/`, `results/`, and `mitre/`.
- All of `data/`: every dataset/ZIP/repository file, the active WitFoo cache, annotation material, private key/audit data, benchmark fixture, and SQLite database.
- `.venv/`, `.env`, `.env.example`, `.gitignore`, `README.md`, dependency files, and root `test_gemini.py`.
- Empty `notebooks/` and `knowledge_base/`; purpose may be reserved/future and is marked **UNKNOWN PURPOSE - PRESERVE**.
- Existing `__pycache__/` and `.pyc` files during this pass. They are generated caches and already ignored by `.gitignore`; they are not research results, but no cache cleanup is proposed under the current preservation constraints.

`test_gemini.py` is intentionally not moved in this plan: it imports `src.*` from the root and performs a live Gemini request if executed. Moving it without a separately reviewed import/bootstrap and explicit live-call guard could make it fail or trigger a billable request. `scripts/test_mitre_retriever.py` also remains in `scripts/` pending purpose review; it is a small manual script, not one of the `tests/` modules.

## Renaming plan

- No active source, data, model, result, config, or annotation file is renamed.
- The only proposed rename is `tree_listing.txt` to `tree_listing_2026-10-13.txt` during its move, because the file is a dated static listing.
- Do not normalize dataset casing/names (`WitFoo_Precinct6`, `Ground Truth.zip`, `NUSW-NB15_features.csv`) during this pass; upstream names and existing paths are provenance.
- Do not rename duplicate model/result files; separate directory and manifest names preserve run identity.

## Duplicate findings and handling

1. The backup snapshot has 74 same-path byte-identical files and 22 changed files compared with the current tree. All 96 are retained in the snapshot; no duplicate is removed.
2. These model pairs are byte-identical by SHA-256 but remain in separate experiment directories: `decision_tree.joblib`, `logistic_regression.joblib`, and `random_forest.joblib` under `models/unsw_model_comparison_v1/` and `models/unsw_nb15_multiclass/`. Configs/results refer to their experiment paths; keep both copies.
3. `results/unsw_model_comparison_v1/confusion_matrix_random_forest.csv` and `results/unsw_nb15_multiclass/random_forest_confusion_matrix_counts.csv` are byte-identical; keep both provenance-specific copies.
4. The v1 and v2 calibration reliability PNGs are identical; keep both under their respective runs.
5. Two private GUIDE audit directories contain identical merged annotation CSVs and confusion matrices but different agreement JSON. Keep both entire audits.
6. Empty `app/__init__.py` and `src/risk/__init__.py` have the same zero-byte hash but belong to different packages. Do not remove either.

Hash coverage excluded `.venv`, the dataset payloads (including the active WitFoo download), and Python bytecode. No claim is made that every byte across the 48 GB tree was globally deduplicated. In any case, the project instruction is to preserve all dataset and research files.

## Import/path and configuration impact

No import or runtime path change is proposed for active code. The following hard-coded paths remain stable:

- model: `models/unsw_nb15_multiclass/random_forest.joblib`;
- ATT&CK corpus: `mitre/enterprise-attack.json`;
- SQLite DB: `data/triage_mind.db`;
- data/config/output references under `data/datasets/`, `models/`, and `results/`;
- project-root launch command: `streamlit run app/app.py`.

The proposed archive moves are not imported by current application code. A targeted search of active source, scripts, tests, configs, README, and docs found no path references to the old snapshot/export names. External IDE tasks, shortcuts, or shell scripts were not available to inspect. Preserve original paths until approval and retain an easy rollback record.

The app's top-level `styles`/`views` imports and `src.*` imports rely on current layout and execution context. A conventional packaging refactor (for example `src/triagemind/` plus explicit package imports and `pyproject.toml`) is a separate engineering task, not included in this file-organization proposal.

## Git and ignore-policy findings

`.git` and the Git CLI are absent, so there is no inspectable history or tracked-file set. Do not initialize Git or rewrite `.gitignore` as part of this plan. The current `.gitignore` excludes GUIDE, private risk data, the local DB, `.venv`, bytecode, `.env`, and authorized Gemini traces, but not the other local dataset directories. After the repository's intended data-tracking policy is approved, a separate change could exclude all local `data/datasets/` while retaining dataset cards/manifests; this would not delete local data.

## Risks and safeguards

- **WitFoo inventory:** The 17:03 IST refresh found the expected files and no `.lock`/`.incomplete` markers; the bundled verification report says zero violations and warnings. Preserve the dataset in place. Recheck process/marker state and counts if substantial time passes before any approved organization work.
- **Very large files:** BoT-IoT archives are 34.6 GB combined and other datasets are multi-gigabyte. Do not copy them to reorganize; they stay in place.
- **Path sensitivity:** Keep all active data/model/results paths unchanged. If future changes move any, update and review every source/config/doc reference before execution.
- **Secrets and privacy:** Never open, print, relocate, or version `.env`; keep private severity source key/audits in their current ignored directory.
- **Research reproducibility:** Keep historical result duplicates, saved models, raw inputs, and snapshot versions even when hashes match.
- **Git history:** No `.git` exists; moving files cannot preserve unavailable Git history. The dated snapshot remains the only local historical record found.
- **API cost:** Do not execute `test_gemini.py` or make Gemini calls as part of file organization.
- **Verification:** After approval, apply only the approved archive moves, then check source paths, directory counts/sizes, and archive bytes. Do not run tests or application/API calls unless separately requested.

## Approval boundary

This plan stops before all movements, renames, ignore-rule changes, packaging changes, test runs, downloads, and data/model/result operations. Await explicit approval of the proposed archive moves and any optional `.gitignore` follow-up before proceeding.


## Approved archive move execution (2026-12-05)

The user authorized the exact historical moves listed in this plan. They were carried out after verifying that `archive/` did not exist and no active Python/config references depended on the paths. A pre-move SHA-256 manifest was created at `docs/ARCHIVE_MOVEMENT_MANIFEST.json`; all 105 moved files (1,497,224 bytes) now match their recorded sizes and hashes. This includes the dated 96-file backup, three historical source files, five `_share` exports, and the dated tree listing rename. No content was changed or deleted. The manifest records source and destination paths and post-move verification.
