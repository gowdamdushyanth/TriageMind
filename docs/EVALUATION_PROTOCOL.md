# TriageMind Evaluation Protocol

**Created:** 2026-12-06  
**Purpose:** Set reporting and split rules for the remaining experiments. This document does not claim that every rule below governed historical runs.

## 1. Result status labels

Use one of these labels for every reported result:

- **VERIFIED EXPERIMENT** — a real model or component was run on the stated data, with its outputs and method independently checked.
- **EXPLORATORY EXPERIMENT** — a real run exists, but its sample, mapping, grouping, or evaluation design does not support a confirmatory claim.
- **SYNTHETIC DEMONSTRATION** — inputs or expected outcomes were constructed for illustration, not sampled as research evidence.
- **UNIT-TEST RESULT** — code behavior was checked using fixtures or mocked inputs; this is not a model-quality result.
- **NOT EVALUATED** — no applicable experiment or result exists.
- **BLOCKED** — a required dataset, provenance, permission, or methodology is unavailable.

State the split, source data, target, model, preprocessing, seed, and principal limitations beside every score. A passed software test must not be described as scientific validation.

## 2. Classification metrics

For multiclass and binary classification, report:

1. **Primary: macro-F1**, calculated as the unweighted mean of per-class F1 scores.
2. **Secondary: balanced accuracy**, calculated as mean class recall.
3. Accuracy.
4. Per-class precision, recall, F1, and support.
5. Confusion matrix with explicit class order.

Report weighted-F1 where useful, but do not substitute it for macro-F1. Interpret accuracy alongside class prevalence and per-class results. Report ROC-AUC/PR-AUC only when the output is meaningful for the target and the averaging scheme is explicit. Probability calibration requires Brier score and a stated ECE definition/binning; abstention requires coverage, accepted/rejected counts, accepted-set metrics and selective risk.

## 3. Official split and grouped evaluation

Keep an official source-provided train/test evaluation separate from every grouped cross-validation or diagnostic subset. Do not call grouped cross-validation the official test result, and do not replace historical official metrics with a new split.

For any newly selected model, mapping, threshold, calibration method or feature set:

- Use training/development data only for selection.
- Freeze decisions before scoring the locked test partition.
- Do not use test performance to revise the protocol or repeat selection.
- Report any test rows that share groups or feature vectors with training; do not silently remove them.
- When a group-disjoint subset is also reported, retain the full official result and explain how the subset was formed and how its class distribution differs.

Prefer documented source/session/entity/time identifiers when they represent the unit of dependence. If only feature values are available, exact predictor-vector grouping is a weaker sensitivity analysis; it does not establish source-, host-, or session-level independence.

## 4. Existing UNSW-NB15 experiments and seeds

These are historical facts read from the scripts, configs and run artifacts:

| Existing experiment | Evidence-backed split/seed | Qualification |
|---|---|---|
| Multiclass official benchmark | Training-only 80/20 row-stratified selection split, random state 42; official testing CSV used for final scoring. RF seed repetitions: 42, 43, 44, 45, 46. | Test was not used for selection. Exact predictor vectors can cross the row-wise validation split; official train/test also has 8,541 overlapping test rows and 4,294 conflicting-label rows. |
| Exact-vector grouped RF 5-fold | StratifiedGroupKFold, five folds, shuffle true, splitter seed 42; estimator seeds 42–46. | Uses only the official training CSV. The fixed balanced RF setting was selected in earlier row-wise validation; this grouped estimate is not an untouched confirmatory test. |
| Group-selected four-model comparison | Grouped training validation, splitter seed 42; model seed 42; official test scored after selection. | Better group-aware class-weight selection than the older row split, but official test feature overlaps and label conflicts remain. |
| Calibration/abstention v1 and v2 | Configuration records seed 42 and exact-vector-grouped partitions. | These concern UNSW attack-category probabilities, not severity or ATT&CK confidence. The official test still has overlap with fit/calibration/validation vectors. |

The ToN-IoT baseline used an 80/20 stratified random row split with random state 42 and RF seed 42, after exact complete-row deduplication in that training script. Its separate source-IP experiment used one GroupShuffleSplit with 20% test fraction and random state 42; it is one grouped holdout, not grouped cross-validation. Existing outputs must retain those labels and limitations.

## 5. Planned seeds for new experiments

The following are protocol choices for future runs, not claims about historical runs:

- **ToN-IoT grouped CV:** plan five folds with splitter seed 42 and RF estimator seed 42 in every fold. Before fitting, inspect per-fold group/class counts. If stratification cannot place classes feasibly while keeping groups intact, use a predeclared deterministic GroupKFold assignment and report the resulting imbalance; do not search seeds for a better score.
- **BoT-IoT grouped experiment:** planned splitter seed 42 and estimator seed 42 only if an available small processed table has a defensible grouping field and target. If not, mark the experiment blocked instead of forcing a split.
- **Any future UNSW sensitivity run:** planned seed 42 for split generation and estimator seeds 42–46 only when measuring RF seed variability. Freeze the config before evaluating held-out data.
- **Cross-dataset experiments:** planned estimator seed 42 after feature and label mappings are frozen from source evidence. A target dataset is not a tuning set.

If a planned seed, fold count, or split type changes for a documented feasibility reason, record the reason before examining model metrics. Never select a random seed because it produces a preferred score.

## 6. Repeated vectors, duplicate rows, and label conflicts

For UNSW multiclass reporting, define predictor comparison as the exact 42 columns after excluding `id`, `label`, and `attack_cat`. Report row counts and distinct-vector counts separately. Report:

- repeated feature rows within each split;
- exact feature-vector overlap rows and distinct vectors across official train/test;
- the rule and count for a conflicting label (a test target absent from the set of training targets for the same vector);
- complete-row duplicates separately from repeated feature vectors.

Never delete, deduplicate, or relabel conflicting observations for the primary result. A separate documented diagnostic may describe a subset, but it is not a replacement for the official result.

## 7. Cross-dataset evaluation

Do not equate similarly named features or labels. Before transferring a model:

1. Verify feature meaning, units, direction, aggregation, collection context, and missing-value semantics from authoritative source documentation.
2. Freeze the approved mapping in a versioned rule before fitting or target evaluation.
3. Preserve class support for unsupported source/target classes; report excluded counts and reasons.
4. Fit all preprocessing and model choices on the source training data only.
5. Do not tune features, thresholds, class mapping, or preprocessing against target labels or target metrics.
6. Report the result as cross-dataset transfer and disclose domain/measurement shift. It is not same-dataset cross-validation.

Mark features `verified`, `unverified`, or `incompatible` only according to the feature audit. Only `verified` mappings may enter the primary transfer rule.

## 8. Severity and other human-labelled tasks

Four-level severity is a separate target from network attack category. Do not derive severity from attack labels, detector names, alert counts, automated vendor labels, or model predictions. Independent severity evaluation requires a suitable alert-level evidence set, two independent reviewers, evidence-backed rationale, adjudication, agreement statistics, and class-wise metrics. It remains pending.

Retrieval relevance and generated-claim grounding also require independently judged labels. Synthetic examples can test evaluator arithmetic and validation gates, but cannot count as retrieval or grounding accuracy.

## 9. Reproducibility and reporting

For each experiment, preserve original datasets, models and outputs. Write new artifacts to a new, clearly named directory; refuse to overwrite a non-empty output folder. Record:

- dataset paths, row counts, source/version and SHA-256;
- predictor/target fields and exclusions;
- grouping definition, split type, fold counts, random seeds and class/group distributions;
- model parameters and training/selection boundary;
- preprocessing and where it was fitted;
- package/runtime and hardware context where applicable;
- aggregate and per-class metrics, confusion matrix, runtime and result status label;
- deviations, failed runs, limitations and commands for reproduction.

Distinguish unit tests, integration tests, UI smoke checks, saved-model inference, newly trained experiments, synthetic demonstrations and human evaluation. A component benchmark is not a connected end-to-end benchmark. Do not claim an end-to-end workflow unless every stage was run and its connection to the preceding stage was observed.
