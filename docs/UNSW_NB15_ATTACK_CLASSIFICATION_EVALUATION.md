# UNSW-NB15 Attack-Classification Evaluation

**Verification date:** 2026-12-06  
**Purpose:** Finalize the existing attack-category classification evidence without changing the dataset, models, or historical evaluation outputs.

## Executive result

Saved official-test results for Random Forest (RF) and Decision Tree (DT) were independently reproduced by loading saved estimators and predicting the original official test CSV. Row predictions, aggregate metrics, per-class metrics, and confusion matrices matched the existing artifacts. No model was retrained.

The separate five-fold exact-feature-vector-grouped RF result was recalculated from its saved out-of-fold predictions. Aggregate metrics, per-class metrics, and confusion matrix matched the saved artifacts; no exact feature group crossed folds. This is grouped cross-validation on the official training CSV, not the official test result or external validation.

The official split contains **8,541 test rows (10.374%)** whose 42-predictor vector occurs in training. These rows represent **1,302 distinct vectors**. Of the 8,541, **4,294 rows (50.275%)** have an attack category absent among training rows with that exact vector. The official test remains a useful benchmark, but it is not a clean estimate for previously unseen feature vectors.

## Source files and reproduction

Original data:

- Training: data/datasets/unsw_nb15/UNSW_NB15_training-set.csv
- Official test: data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv
- Training SHA-256: bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa
- Test SHA-256: 734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559
- RF comparison-model SHA-256: e4ad7220f970b6fbecfd0a5d41531eb458cc7865ecb8034741f32d7c299fea35
- DT comparison-model SHA-256: facc369215f7175508773886aa9c31db6305cf2ff8a96baec43c73f6a01bc276

Run the read-only verifier from the project root:

    .\.venv\Scripts\python.exe scripts\verify_unsw_classification_artifacts.py

It reads source CSVs, saved models, predictions, and metrics; recalculates metrics and asserts saved-artifact agreement. It does not fit models, write results, call Gemini, or access .env.

Relevant implementation and evidence:

- Training and official evaluation logic: scripts/train_unsw_multiclass.py
- Exact-vector-grouped five-fold evaluation: scripts/evaluate_unsw_group_disjoint.py
- Group-selected model comparison: scripts/run_unsw_model_comparison.py
- Official metrics: results/unsw_nb15_multiclass/multiclass_metrics.json
- Official per-class metrics: results/unsw_nb15_multiclass/per_class_metrics.csv
- Official RF confusion matrix: results/unsw_nb15_multiclass/random_forest_confusion_matrix_counts.csv
- Grouped OOF metrics: results/unsw_nb15_group_disjoint/metrics.json
- Grouped OOF per-class report and matrix: results/unsw_nb15_group_disjoint/oof_per_class_report.csv and results/unsw_nb15_group_disjoint/oof_confusion_matrix.csv
- RF/DT comparison metrics, predictions, class metrics, and matrices: results/unsw_model_comparison_v1/
- Saved estimators: models/unsw_nb15_multiclass/ and models/unsw_model_comparison_v1/

The verifier completed successfully. Its calculations are read-only and do not replace or regenerate any existing experiment output.

## Features and preprocessing

The training CSV has 175,341 rows; the official test CSV has 82,332. There are 42 predictors. The fields id, label, and attack_cat are excluded from predictors; attack_cat is the multiclass target. Feature-overlap comparison uses only these 42 predictors.

The scripts place preprocessing and the classifier inside a scikit-learn Pipeline. The categorical columns proto, service, and state use OneHotEncoder(handle_unknown="ignore"). Numeric features pass through for tree models; Logistic Regression additionally scales numeric features. Transformers are fitted only on the current fit partition, then applied to validation/test through the fitted pipeline. The group-fold experiment uses the same model factory and fits a new pipeline inside each fold. No preprocessing fit on the official test was found.

There is a model-selection limitation in the older multiclass training script: its 80/20 training-only validation split is stratified by row rather than by feature vector. Identical vectors can land in both fit and validation subsets, so validation selection may benefit from repeated predictors. The later unsw_model_comparison_v1 experiment uses an exact-vector-grouped validation fold for class-weight selection. The separate five-fold grouped RF run keeps vectors together, but its fixed balanced RF configuration was selected earlier using row-wise validation; it is not an untouched confirmatory estimate.

## Duplicate and label-overlap audit

The counts below were recalculated from exact 42-value predictor tuples in the original CSVs.

| Check | Result |
|---|---:|
| Unique training feature vectors | 101,040 |
| Repeated training feature rows | 74,301 |
| Unique test feature vectors | 53,946 |
| Repeated test feature rows | 28,386 |
| Test rows with a vector also in training | 8,541 / 82,332 (10.374%) |
| Distinct overlapping vectors | 1,302 |
| Overlapping test rows with label absent from training labels for that vector | 4,294 / 8,541 (50.275%) |
| Distinct overlapping vectors with at least one conflict | 428 |
| Distinct training vectors with multiple attack_cat labels | 1,772 |
| Exact duplicate complete rows within training | 0 |
| Exact duplicate complete rows within test | 0 |
| Exact complete rows shared across train and test | 0 |

The 4,294 count is row-based. For each test row whose predictor vector appears in training, its attack_cat is checked against the set of training labels for that exact vector. The row is counted as conflicting only when its label is absent from that set. This handles vectors with more than one training label.

These are repeated feature vectors, not duplicate complete records. Identical predictor values have different target categories in the original CSVs, including within training. The available tables do not establish whether this reflects coarse feature collisions, underlying record differences not represented in the 42 fields, or source annotation ambiguity. It is not introduced by preprocessing or encoding: the calculation uses raw predictor values and raw attack_cat, with id and label excluded.

The official result should not be declared invalid solely because of the overlap: the supplied official split was retained, and test labels were not used for tuning. However, the repeated vectors mean that some official-test rows are not unseen at the predictor level, and conflicts make the target ambiguous for some identical vectors. State this limitation whenever reporting the official result.

## Official train/test results

Saved RF and DT comparison estimators were re-run over the 82,332 original official-test rows. Direct inference matched the saved row predictions, test metrics, per-class metrics, and confusion matrices.

| Metric | Random Forest | Decision Tree |
|---|---:|---:|
| Accuracy | 0.6781 | 0.7348 |
| Macro precision | 0.4922 | 0.4950 |
| Macro recall | 0.6002 | 0.5256 |
| Macro-F1 | 0.4765 | 0.4964 |
| Balanced accuracy | 0.6002 | 0.5256 |
| Weighted F1 | 0.7318 | 0.7635 |

DT has higher accuracy, macro-F1, and weighted F1. RF has higher macro recall/balanced accuracy. Neither dominates on every metric. If macro-F1 is the chosen primary metric, DT leads this pair by about 0.020; if balanced accuracy is primary, RF leads by about 0.075. Accuracy alone would miss this tradeoff.

### Per-class official-test metrics

Precision, recall, and F1 are proportions; support is the true test-row count.

| Class | Support | RF precision | RF recall | RF F1 | DT precision | DT recall | DT F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Analysis | 677 | 0.0140 | 0.0532 | 0.0222 | 0.0208 | 0.0871 | 0.0336 |
| Backdoor | 583 | 0.0481 | 0.5437 | 0.0884 | 0.0226 | 0.0943 | 0.0364 |
| DoS | 4,089 | 0.3927 | 0.1607 | 0.2280 | 0.3014 | 0.1854 | 0.2296 |
| Exploits | 11,132 | 0.8015 | 0.6143 | 0.6955 | 0.6264 | 0.6795 | 0.6518 |
| Fuzzers | 6,062 | 0.2542 | 0.7177 | 0.3754 | 0.2637 | 0.4512 | 0.3329 |
| Generic | 18,871 | 1.0000 | 0.9624 | 0.9808 | 0.9874 | 0.9766 | 0.9820 |
| Normal | 37,000 | 0.9952 | 0.5983 | 0.7473 | 0.9403 | 0.7521 | 0.8357 |
| Reconnaissance | 3,496 | 0.8331 | 0.8478 | 0.8404 | 0.8935 | 0.7969 | 0.8425 |
| Shellcode | 378 | 0.1895 | 0.9127 | 0.3138 | 0.3835 | 0.6878 | 0.4924 |
| Worms | 44 | 0.3939 | 0.5909 | 0.4727 | 0.5106 | 0.5455 | 0.5275 |

Low Analysis and Backdoor F1, low RF DoS recall, and small Shellcode/Worms support are important limitations. The common classes have much larger support and influence aggregate accuracy.

Full matrices (rows are actual; columns are predicted; label order is stored in the CSV) are at:

- RF: results/unsw_nb15_multiclass/random_forest_confusion_matrix_counts.csv
- DT: results/unsw_model_comparison_v1/confusion_matrix_decision_tree.csv

## Separate exact-vector-grouped five-fold evaluation

This experiment used only the 175,341-row official training CSV. It formed 101,040 groups from exact tuples of the 42 predictors and used StratifiedGroupKFold with five folds. The saved OOF artifact has one prediction per training row. Fresh checks confirmed its source row labels and feature fingerprints match the training CSV, no exact group crosses folds, and recalculated metrics/matrix match the saved outputs.

| Metric | RF pooled out-of-fold |
|---|---:|
| Accuracy | 0.7659 |
| Macro precision | 0.5887 |
| Macro recall / balanced accuracy | 0.6904 |
| Macro-F1 | 0.5980 |
| Weighted F1 | 0.7960 |
| OOF rows / feature groups | 175,341 / 101,040 |
| Exact feature groups crossing folds | 0 |

Per-class grouped metrics are in results/unsw_nb15_group_disjoint/oof_per_class_report.csv; the grouped confusion matrix is in results/unsw_nb15_group_disjoint/oof_confusion_matrix.csv. This is not the official test score and must not replace it. It is a secondary within-training estimate of predictions on feature vectors excluded from the corresponding fold's fit data.

## Limitations and conclusion

1. Preserve official-split metrics as the benchmark, with 8,541 overlap rows and 4,294 conflict rows disclosed.
2. Present group-disjoint CV separately; it is internal training-only evaluation, not external validation.
3. Source/session identifiers are absent. Exact-vector grouping cannot prevent different vectors from the same source or capture session crossing folds.
4. Minority-class estimates are noisy, especially Worms (44 official-test rows) and Shellcode (378).
5. Do not remove or relabel conflicting rows silently; this audit made no data changes.
6. RF and DT trade off metrics. Name the primary selection metric instead of choosing by accuracy alone.

The saved official RF/DT predictions and grouped RF OOF results are reproducible from current local artifacts. No test-set preprocessing fit or accidental inclusion of identifier/target columns was found. The major concerns are repeated predictors with conflicting original labels, the older row-wise validation selection, and unavailable source/session grouping.

**Recommended next task:** retain the official and grouped evaluations as separate results. For any further model selection, use the group-selected comparison and state the primary metric. Stronger source/session-disjoint validation requires reliable identifiers absent from the current model tables.
