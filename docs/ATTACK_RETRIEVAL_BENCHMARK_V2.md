# ATT&CK Retrieval Benchmark V3 — Provisional Results

**Project:** TriageMind  
**Run:** `results/attack_retrieval_v3/run_001/`  
**Status:** Provisional retrieval experiment; independent mapping review is pending.

## Purpose and scope

This run expands the historical 24-query benchmark to 50 behavior-oriented scenarios. The historical benchmark files under `results/attack_retrieval_v2/` were preserved. The new benchmark compares the existing keyword, Sentence-BERT semantic, weighted hybrid, and reciprocal-rank-fusion (RRF) methods against the local MITRE ATT&CK Enterprise STIX corpus, version 19.2.

This is a retrieval-ranking experiment against researcher-proposed expected mappings. It is not a human-validated measurement of ATT&CK mapping correctness, and it does not evaluate Gemini or evidence grounding.

## Reproducible setup

- Active Enterprise technique documents: 697.
- Corpus SHA-256: `DC1639CAA5501D720E280CF1CBD8FBE009884A0C9B3E6E9ED9D0C25166C3D8F4`.
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
- The model was loaded from the local cache with `local_files_only=True`; Hugging Face and Transformers offline mode were enabled. No model download, Gemini request, or other network call was made by the benchmark run.
- 50 cases: 25 development and 25 evaluation. Technique family assignments were frozen before the run; zero families cross the split.
- Top 10 candidates; weighted hybrid alpha 0.5; RRF constant 60. These remain the existing defaults; evaluation queries were not used to tune them.
- Expected mappings are single exact technique IDs curated by the researcher from the local ATT&CK corpus. They are marked `PROVISIONAL_NOT_INDEPENDENTLY_REVIEWED`.
- The 50 cases comprise the 24 historical scenarios and 26 additional scenarios. This preserves the earlier work while providing 50 total cases, rather than presenting 50 new independently authored or independently labelled cases.

Run command:

```powershell
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
.venv\Scripts\python.exe scripts\evaluate_attack_retrieval_v3.py
```

The script refuses to overwrite existing package or result directories. Primary files are `configs/attack_retrieval_v3.json`, `scripts/evaluate_attack_retrieval_v3.py`, `data/grounding/attack_retrieval_v3/`, and `results/attack_retrieval_v3/run_001/`.

## Evaluation-split results

Recall@k is whether the single provisional expected ID appears in the first *k* results. With one expected ID per case, this equals Hit@k; it is not multi-label recall.

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|---:|
| Keyword | 0.360 | 0.560 | 0.600 | 0.680 | 0.4624 |
| Semantic | **0.640** | 0.800 | **0.920** | 0.960 | **0.7567** |
| Weighted hybrid (alpha 0.5) | 0.560 | 0.720 | 0.800 | 0.840 | 0.6640 |
| RRF (constant 60) | **0.640** | **0.880** | 0.880 | **1.000** | 0.7507 |

Semantic has the highest evaluation MRR and Recall@5. RRF ties semantic at Recall@1 and retrieves every expected mapping by rank 10, with slightly lower MRR. This small difference is descriptive only; 25 evaluation cases do not justify a claim of statistically significant superiority.

## Development-split results

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|---:|
| Keyword | 0.040 | 0.160 | 0.280 | 0.520 | 0.1604 |
| Semantic | **0.360** | **0.760** | 0.840 | **0.920** | **0.5462** |
| Weighted hybrid (alpha 0.5) | 0.320 | 0.680 | 0.840 | 0.920 | 0.5250 |
| RRF (constant 60) | 0.320 | 0.640 | 0.800 | 0.880 | 0.5137 |

No parameters were selected or tuned from the evaluation split. The fixed alpha and RRF constant were carried over from the existing protocol.

## Error and ranking-stability analysis

On the 25 evaluation cases, the expected exact ID was absent from top 10 for 8 keyword queries, 1 semantic query, 4 hybrid queries, and 0 RRF queries. The per-case candidate rankings and exact ranks are in `query_results.csv`; category-level counts and scores are in `per_category_metrics.csv`.

Category groups are small and uneven (one to four evaluation cases in the reported categories). Their values are diagnostic examples, not reliable category-level generalisation estimates. Semantic and RRF results also disagree in ranking order: across the 150 pairwise method-by-case comparisons on evaluation queries, mean pairwise top-10 Jaccard overlap was 0.3562 and top-1 agreement was 0.5267. This measures cross-method agreement, not run-to-run stability or uncertainty.

## Reviewer package and blinding checks

The package is in `data/grounding/attack_retrieval_v3/`:

- `reviewer_1.csv` and `reviewer_2.csv` contain the same 50 case IDs in different deterministic orders.
- All reviewer answer fields are blank. Expected technique IDs, canonical names, and provisional rationales are not in the reviewer forms.
- `reviewer_instructions.md` directs independent exact-ID review, written rationale, citation, and an insufficient-evidence option.
- The expected mapping and source key are in `data/grounding/private/attack_retrieval_v3/adjudication_key.csv`, under an ignored private-data path.
- `package_manifest.json` records both case-order hashes, the query hash, and zero family crossings.

These checks establish that the forms are structurally prepared; they do not show that reviewers have completed them or that adjudication has occurred.

## Important limitations

1. No independent reviewer labels or adjudication exist. All scores are conditional on provisional expected mappings.
2. The query authors knew the intended technique. The additional behavior descriptions and expected IDs were curated with reference to the same local corpus being searched. This creates a risk of wording/benchmark circularity and does not simulate naturally occurring analyst alerts.
3. Every scenario has one expected exact ID. Ambiguous behaviors may reasonably support a set of mappings or insufficient context; reviewer adjudication must be allowed to correct the target set.
4. The evaluation contains only 25 cases and small per-category slices. No confidence interval or significance claim is made.
5. Ranking overlap is between retrieval methods, not stability across random seeds or corpus revisions.
6. This benchmark evaluates retrieval only. It provides no evidence for Gemini's analysis, grounding, severity, or operational safety.

## Required next step

Have two independent reviewers complete the provided sheets without viewing each other's work or the private key. Adjudicate disagreements after both forms are locked, preserve acceptable multiple IDs and insufficient-context decisions, and then evaluate against the adjudicated mappings with the established multi-answer metric protocol. Until then, retain the present results as a provisional engineering benchmark and do not report them as final retrieval validation.
