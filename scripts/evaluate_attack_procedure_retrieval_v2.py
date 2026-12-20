"""ATT&CK procedure retrieval v2: add the training split's procedure examples as evidence for each technique.

Plan, fixed before the first run (13 Dec 2026):
- Same corpus, queries, filters and source-group split as v1 (configs/attack_procedure_retrieval_v1.json); the
  script stops unless the v1 hybrid reproduces the stored v1 test metrics exactly.
- v1 indexes only each technique's ATT&CK description. Its training split (6,298 procedure descriptions from
  sources that never appear in development or test) was used only to keep the splits apart. Here it becomes a
  second index: for a query, a technique's example score is its best match among its own training examples.
  Training examples whose normalised text equals a development or test query are dropped first.
- Candidates (fixed list):
    R  v1 hybrid over technique descriptions (alpha 0.7 from v1's development split): the reference
    E1 examples only, Sentence-BERT (best cosine among the technique's examples)
    E2 examples only, hybrid of BM25 and Sentence-BERT over the examples (alpha 0.7, as v1)
    F1 R fused with E1: (1 - beta) * rank score of R + beta * rank score of E1
    F2 R fused with E2, same form
  beta is chosen from 0.0, 0.1, ..., 1.0 by development MRR (tie-break development Recall@10, then smaller beta).
- Selection: the highest development MRR among E1, E2, F1, F2.
- The test split is scored once, for R and the selected candidate: Recall@1/3/5/10 and MRR with 95% intervals from
  1,000 bootstrap resamples of source groups (seed 20261207, as v1), and the paired difference.
- Labels come from ATT&CK itself (curator-assigned), not from independent reviewers, as in v1.
- Nothing in the application changes here; the flow pipeline keeps its retrieval.

Output: results/attack_procedure_retrieval_v2/run_<timestamp>/ (summary.json, development_grid.csv,
test_per_query_ranks.csv)

Post hoc option --description-backoff (added after the first run, run_20261213_081959): that run selected F2
(beta 0.9), which cannot retrieve the 181 of 697 techniques that have no training example (the 21 test queries
aimed at them scored MRR 0.002). With the option, each technique's own ATT&CK description is also added to the
example index as one more example, so every technique is present in the example channel. Candidates, beta grid
and selection rule are unchanged; the test split is looked at a second time, so its numbers are post hoc.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sentence_transformers import SentenceTransformer  # noqa: E402

from evaluate_attack_procedure_retrieval_v1 import (  # noqa: E402
    DEFAULT_CONFIG,
    assign_source_splits,
    build_queries,
    load_corpus,
    normalize,
)
from src.retrieval.ranking import (  # noqa: E402
    hybrid_scores,
    make_bm25,
    rank_index,
    rank_scores,
    ranking_metrics,
    ranks_from_scores,
)

V1_REFERENCE = ROOT / "results/attack_procedure_retrieval_v1/run_003_shared_module_parity/benchmark_summary.json"
OUT_BASE = ROOT / "results/attack_procedure_retrieval_v2"
BETAS = [round(0.1 * i, 1) for i in range(11)]
METRICS = ("recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10", "mrr")


def order_from_score(score: np.ndarray, doc_ids: np.ndarray) -> np.ndarray:
    return np.lexsort((doc_ids, -score))


def per_technique_max(scores: np.ndarray, example_tech: np.ndarray, n_tech: int) -> np.ndarray:
    """Max over each technique's examples; techniques without examples get -inf."""
    out = np.full((scores.shape[0], n_tech), -np.inf, dtype=np.float32)
    for t in np.unique(example_tech):
        out[:, t] = scores[:, example_tech == t].max(axis=1)
    return out


def per_query_metric_rows(ranks: np.ndarray, n_docs: int) -> np.ndarray:
    reciprocal = np.where(ranks < n_docs, 1.0 / (ranks.astype(np.float64) + 1.0), 0.0)
    return np.stack([ranks < 1, ranks < 3, ranks < 5, ranks < 10, reciprocal], axis=1).astype(np.float64)


def group_bootstrap(groups: list[str], arrays: dict[str, np.ndarray], replicates: int, seed: int) -> dict:
    index: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        index[g].append(i)
    names = sorted(index)
    counts = np.asarray([len(index[g]) for g in names], dtype=np.float64)
    sums = {k: np.stack([a[index[g]].sum(axis=0) for g in names]) for k, a in arrays.items()}
    sampled = np.random.default_rng(seed).integers(0, len(names), size=(replicates, len(names)))
    denominators = counts[sampled].sum(axis=1)[:, None]
    means = {k: s[sampled].sum(axis=1) / denominators for k, s in sums.items()}
    out = {"unit": "source_ref group", "groups": len(names), "replicates": replicates, "methods": {}}
    for k, a in arrays.items():
        q = np.quantile(means[k], [0.025, 0.975], axis=0)
        point = a.mean(axis=0)
        out["methods"][k] = {m: {"estimate": float(point[i]), "ci95": [float(q[0, i]), float(q[1, i])]}
                             for i, m in enumerate(METRICS)}
    keys = list(arrays)
    if len(keys) == 2:
        delta = means[keys[1]] - means[keys[0]]
        q = np.quantile(delta, [0.025, 0.975], axis=0)
        point = arrays[keys[1]].mean(axis=0) - arrays[keys[0]].mean(axis=0)
        out["difference_selected_minus_reference"] = {
            m: {"estimate": float(point[i]), "ci95": [float(q[0, i]), float(q[1, i])],
                "share_of_resamples_above_zero": float(np.mean(delta[:, i] > 0))} for i, m in enumerate(METRICS)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--description-backoff", action="store_true",
                        help="post hoc: also index each technique description as one example of that technique")
    args = parser.parse_args()
    started = time.perf_counter()
    out = OUT_BASE / f"run_{datetime.now():%Y%m%d_%H%M%S}"
    if out.exists():
        raise FileExistsError(out)
    config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    objects, techniques, version = load_corpus(ROOT / config["corpus_path"], config)
    records, _ = build_queries(objects, techniques)
    records = assign_source_splits(records, config)
    tech_ids = [t["id"] for t in techniques]
    n = len(tech_ids)
    doc_ids = np.asarray(tech_ids)
    tech_index = {t: i for i, t in enumerate(tech_ids)}
    alpha = float(json.loads(V1_REFERENCE.read_text(encoding="utf-8"))["selected_hybrid_alpha"])

    train = [r for r in records if r["split"] == "train"]
    evaluation = [r for r in records if r["split"] in ("development", "test")]
    held_out_texts = {normalize(r["query"]) for r in evaluation}
    kept = [r for r in train if normalize(r["query"]) not in held_out_texts]
    dropped = len(train) - len(kept)
    example_texts = [r["query"] for r in kept]
    example_tech = np.asarray([tech_index[r["target_id"]] for r in kept])

    model = SentenceTransformer(config["embedding_model"], revision=config["embedding_model_revision"],
                                device=config["model_device"], local_files_only=True)
    encode = lambda texts: model.encode(texts, normalize_embeddings=True, convert_to_numpy=True,  # noqa: E731
                                        show_progress_bar=False, batch_size=64).astype(np.float32)
    doc_emb = encode([t["text"] for t in techniques])
    # Encode every query in v1's order and batches, so the reference reproduces v1 bit for bit.
    all_emb = encode([r["query"] for r in records])
    position = {id(r): i for i, r in enumerate(records)}
    q_emb = all_emb[[position[id(r)] for r in evaluation]]
    ex_emb = all_emb[[position[id(r)] for r in kept]]
    doc_sem_all = np.empty((len(evaluation), n), dtype=np.float32)
    eval_positions = np.asarray([position[id(r)] for r in evaluation])
    for start in range(0, len(records), 256):   # v1 scores queries in blocks of 256
        block = np.arange(start, min(start + 256, len(records)))
        wanted = np.flatnonzero((eval_positions >= block[0]) & (eval_positions <= block[-1]))
        if len(wanted):
            scores = all_emb[block] @ doc_emb.T
            doc_sem_all[wanted] = scores[eval_positions[wanted] - block[0]]
    doc_bm25 = make_bm25([t["text"] for t in techniques], config["retrieval"]["bm25_k1"], config["retrieval"]["bm25_b"])
    if args.description_backoff:
        example_texts = example_texts + [t["text"] for t in techniques]
        example_tech = np.concatenate([example_tech, np.arange(n)])
        ex_emb = np.vstack([ex_emb, doc_emb])
    ex_bm25 = make_bm25(example_texts, config["retrieval"]["bm25_k1"], config["retrieval"]["bm25_b"])

    ex_sem = per_technique_max(q_emb @ ex_emb.T, example_tech, n)
    ranks = {name: np.empty((len(evaluation), n), dtype=np.uint16) for name in ("R", "E1", "E2")}
    for i, r in enumerate(evaluation):
        doc_sem_rank = ranks_from_scores(doc_sem_all[i])
        doc_lex_rank = ranks_from_scores(doc_bm25(r["query"]), positive_only=True)
        # v1's hybrid order (ties broken by document ID).
        r_order = order_from_score(hybrid_scores(doc_sem_rank, doc_lex_rank, alpha), doc_ids)
        ranks["R"][i][r_order] = np.arange(n, dtype=np.uint16)
        e1 = ex_sem[i].copy()
        has = np.isfinite(e1)
        e1_rank = np.full(n, n, dtype=np.uint16)
        e1_order = np.lexsort((doc_ids[has], -e1[has]))
        e1_rank[np.flatnonzero(has)[e1_order]] = np.arange(has.sum(), dtype=np.uint16)
        ranks["E1"][i] = e1_rank
        lex_examples = ex_bm25(r["query"])
        lex_tech = np.full(n, 0.0, dtype=np.float64)
        np.maximum.at(lex_tech, example_tech, lex_examples)
        e2_lex_rank = ranks_from_scores(lex_tech, positive_only=True)
        e2_score = hybrid_scores(e1_rank, e2_lex_rank, alpha)
        e2_rank = np.full(n, n, dtype=np.uint16)
        included = np.flatnonzero(e2_score > 0)
        e2_rank[included[np.lexsort((doc_ids[included], -e2_score[included]))]] = np.arange(len(included), dtype=np.uint16)
        ranks["E2"][i] = e2_rank

    targets = np.asarray([tech_index[r["target_id"]] for r in evaluation])
    is_dev = np.asarray([r["split"] == "development" for r in evaluation])
    is_test = ~is_dev

    def target_ranks(score_fn, rows: np.ndarray) -> np.ndarray:
        out_ranks = np.empty(len(rows), dtype=np.int64)
        for j, i in enumerate(rows):
            score = score_fn(i)
            order = order_from_score(score, doc_ids)
            out_ranks[j] = rank_index(order, targets[i], n)
        return out_ranks

    def fused(base: str, other: str, beta: float):
        return lambda i: (1 - beta) * rank_scores(ranks[base][i]) + beta * rank_scores(ranks[other][i])

    def single(name: str):
        return lambda i: rank_scores(ranks[name][i]) - (ranks[name][i] >= n) * 1.0   # absent documents last

    dev_rows, test_rows = np.flatnonzero(is_dev), np.flatnonzero(is_test)
    grid = []
    for name in ("R", "E1", "E2"):
        grid.append({"candidate": name, "beta": None, **ranking_metrics(target_ranks(single(name), dev_rows), n)})
    for fused_name, other in (("F1", "E1"), ("F2", "E2")):
        for beta in BETAS:
            grid.append({"candidate": fused_name, "beta": beta, **ranking_metrics(target_ranks(fused("R", other, beta), dev_rows), n)})

    # Reproduction gate: R on the test split must equal the stored v1 hybrid.
    stored = json.loads(V1_REFERENCE.read_text(encoding="utf-8"))["test_metrics"]["hybrid"]
    r_test = ranking_metrics(target_ranks(single("R"), test_rows), n)
    if any(abs(r_test[m] - stored[m]) > 1e-12 for m in METRICS):
        raise RuntimeError(f"v1 hybrid not reproduced: {r_test} vs {stored}")

    best_by_candidate = {}
    for row in grid:
        key = row["candidate"]
        rank_key = (row["mrr"], row["recall_at_10"], -(row["beta"] or 0.0))
        if key not in best_by_candidate or rank_key > best_by_candidate[key][0]:
            best_by_candidate[key] = (rank_key, row)
    contenders = {k: v[1] for k, v in best_by_candidate.items() if k != "R"}
    selected = max(contenders.values(), key=lambda row: (row["mrr"], row["recall_at_10"], -(row["beta"] or 0.0)))
    if selected["candidate"] in ("F1", "F2"):
        selected_fn = fused("R", "E1" if selected["candidate"] == "F1" else "E2", selected["beta"])
    else:
        selected_fn = single(selected["candidate"])

    # ---- the single test look
    ref_ranks = target_ranks(single("R"), test_rows)
    sel_ranks = target_ranks(selected_fn, test_rows)
    groups = [evaluation[i]["source_ref"] for i in test_rows]
    boot = group_bootstrap(groups, {"R": per_query_metric_rows(ref_ranks, n), "selected": per_query_metric_rows(sel_ranks, n)},
                           1000, 20261207)
    trained_targets = {tech_index[r["target_id"]] for r in kept}   # training examples only, not the back-off
    with_examples = np.asarray([targets[i] in trained_targets for i in test_rows])
    subsets = {
        "test_targets_with_training_examples": {"queries": int(with_examples.sum()),
                                                "R": ranking_metrics(ref_ranks[with_examples], n),
                                                "selected": ranking_metrics(sel_ranks[with_examples], n)},
        "test_targets_without_training_examples": {"queries": int((~with_examples).sum()),
                                                   "R": ranking_metrics(ref_ranks[~with_examples], n),
                                                   "selected": ranking_metrics(sel_ranks[~with_examples], n)},
    }

    out.mkdir(parents=True)
    with (out / "development_grid.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["candidate", "beta", *METRICS])
        writer.writeheader()
        writer.writerows(grid)
    with (out / "test_per_query_ranks.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["query_id", "source_ref", "target_technique_id", "rank_reference", "rank_selected"])
        for j, i in enumerate(test_rows):
            writer.writerow([evaluation[i]["query_id"], evaluation[i]["source_ref"], evaluation[i]["target_id"],
                             int(ref_ranks[j]) + 1, int(sel_ranks[j]) + 1])
    summary = {
        "experiment": "attack_procedure_retrieval_v2_with_training_examples",
        "plan": "see the script docstring (fixed before the first run)",
        "description_backoff": bool(args.description_backoff),
        "post_hoc": bool(args.description_backoff),
        "corpus_version": version,
        "techniques": n,
        "queries": {"train_examples_available": len(train), "train_examples_dropped_as_duplicates_of_held_out_queries": dropped,
                    "train_examples_used": len(kept), "techniques_with_examples": len(trained_targets),
                    "development": int(is_dev.sum()), "test": int(is_test.sum())},
        "reference_alpha": alpha,
        "reference_reproduces_v1": True,
        "development_best_per_candidate": {k: v[1] for k, v in best_by_candidate.items()},
        "selected": selected,
        "test_once": {"reference_R": ranking_metrics(ref_ranks, n), "selected": ranking_metrics(sel_ranks, n),
                      "bootstrap": boot, "subsets": subsets},
        "runtime_seconds": round(time.perf_counter() - started, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"selected": selected, "test_once": {k: summary["test_once"][k] for k in ("reference_R", "selected")},
                      "difference": boot.get("difference_selected_minus_reference", {}).get("mrr"),
                      "subsets": subsets}, indent=1))
    print("saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
