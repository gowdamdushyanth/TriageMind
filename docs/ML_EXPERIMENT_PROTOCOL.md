# Machine-learning experiment protocol

**Status checked: 2026-12-05.** This protocol governs experiments; it does not claim that every planned validation has run.

## Dataset and target boundaries

Use source-native adapters in `src/datasets/`. Preserve the original label and its meaning, source fields, record unit, and provenance. Do not treat network-flow rows, Microsoft GUIDE triage outcomes, incident records, and WitFoo automated telemetry labels as a common target. BoT-IoT raw shards and ground-truth archives are separate inputs; join only under an explicitly reviewed mapping protocol. See `DATASET_INTEGRATION_GUIDE.md` and `CROSS_DATASET_FEATURE_COMPATIBILITY.md`.

## Split and leakage control

- Keep official source splits intact for published-benchmark comparisons and report their limitations.
- For UNSW-NB15, retain the official baseline but disclose the 8,541 repeated 42-feature vectors across train/test and the 4,294 multiclass conflicts in the overlap audit. The group-disjoint experiment is a separate test of unseen feature vectors and must not be presented as an equivalent replacement benchmark.
- Group exact feature-vector duplicates before assigning any new partitions. Prefer reliable entity/session/source identifiers and temporal grouping when they exist and have documented semantics; do not invent identifiers absent from a source.
- Fit preprocessing, feature selection, threshold selection, calibration, and hyperparameter selection on training/development data only. Keep a locked test partition for one final evaluation.
- For cross-dataset evaluation, verify field names, units, label definitions, collection context, and class mapping from authoritative documentation first. Fail closed when semantic mapping is unverified.

## Baselines and metrics

Choose a small set of justified baselines for the task. Record model/configuration, seed, source file hashes, preprocessing, features, grouping/split, software versions, and output path in an immutable experiment manifest. Report accuracy with macro-F1, weighted-F1, balanced accuracy, class-wise precision/recall/F1, class support, and confusion matrix. Use ROC/PR curves only where target construction and class structure make them appropriate.

Calibration must be fitted on a development partition distinct from final test. Report reliability/Brier/ECE with definitions and class support. For abstention, report coverage, accepted-row metrics, rejected counts, and selective risk against a declared coverage floor. A component-only benchmark is not a full end-to-end result. Preserve historical models, metrics, and results; write every run into a new versioned directory.

## Current evidence and gaps

Existing UNSW model-comparison, calibration/abstention, and group-disjoint artifacts are preserved and documented. Their specific numbers and limitations are in `RESULTS_EVIDENCE_AUDIT.md`, `UNSW_GROUP_DISJOINT_VALIDATION_PROTOCOL.md`, and the manifests in `results/`. The current cross-dataset guard fails closed for unverified ToN-IoT mappings. No severity classifier can be evaluated until independent, adjudicated four-band labels exist. No fresh model retraining is claimed in the current implementation phase.
