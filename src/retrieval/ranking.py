"""Single source of truth for lexical scoring, score fusion and ranking metrics.

These functions were extracted verbatim (behaviour-preserving) from
``scripts/evaluate_attack_procedure_retrieval_v1.py`` so that the Streamlit
application and the research benchmark rank ATT&CK techniques with exactly the
same code. Before this module existed the application used a query-token
overlap score and a cosine-plus-overlap score fusion that were never evaluated.

Ranking conventions (unchanged from the benchmark):

* ``ranks[d]`` is the 0-based position of document ``d``; documents that are
  excluded (for example zero BM25 score with ``positive_only=True``) receive
  rank ``n_docs``.
* Ties are broken by document index (``ranks_from_scores``) or by document ID
  (``hybrid_order`` / ``rrf_order``), so results are deterministic.
* The weighted hybrid is the synopsis formula ``S = alpha*S_sem + (1-alpha)*S_lex``
  applied to rank-normalised scores in ``[0, 1]`` over the whole corpus.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Callable, Iterable

import numpy as np

WORD = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lower-case alphanumeric tokens."""
    return WORD.findall(text.lower())


def make_bm25(docs: list[str], k1: float, b: float) -> Callable[[str], np.ndarray]:
    """Return a function that scores every document against a query with Okapi BM25."""
    if not docs:
        raise ValueError("BM25 needs at least one document.")
    tokens = [tokenize(doc) for doc in docs]
    lengths = np.asarray([len(row) for row in tokens], dtype=np.float32)
    avg_len = float(lengths.mean())
    term_freqs: list[Counter] = [Counter(row) for row in tokens]
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    doc_freq: Counter = Counter()
    for index, freqs in enumerate(term_freqs):
        for term, freq in freqs.items():
            postings[term].append((index, freq))
            doc_freq[term] += 1
    count = len(docs)
    idf = {term: float(np.log(1.0 + (count - df + 0.5) / (df + 0.5))) for term, df in doc_freq.items()}

    def score(query: str) -> np.ndarray:
        scores = np.zeros(count, dtype=np.float32)
        for term in set(tokenize(query)):
            term_idf = idf.get(term)
            if term_idf is None:
                continue
            for index, tf in postings[term]:
                denom = tf + k1 * (1.0 - b + b * lengths[index] / avg_len)
                scores[index] += term_idf * tf * (k1 + 1.0) / denom
        return scores

    return score


def keyword_score(query: str, doc_token_sets: list[set[str]]) -> np.ndarray:
    """Fraction of query tokens present in each document (the legacy app baseline)."""
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return np.zeros(len(doc_token_sets), dtype=np.float32)
    return np.asarray([len(query_tokens & words) / len(query_tokens) for words in doc_token_sets], dtype=np.float32)


def ranks_from_scores(scores: np.ndarray, positive_only: bool = False) -> np.ndarray:
    """Convert scores to 0-based ranks; excluded documents get rank ``len(scores)``."""
    order = np.lexsort((np.arange(len(scores)), -scores))
    ranks = np.full(len(scores), len(scores), dtype=np.uint16)
    if positive_only:
        positive = scores[order] > 0
        selected = order[positive]
        ranks[selected] = np.arange(len(selected), dtype=np.uint16)
    else:
        ranks[order] = np.arange(len(order), dtype=np.uint16)
    return ranks


def rank_scores(ranks: np.ndarray) -> np.ndarray:
    """Map ranks to ``[0, 1]`` (best = 1, excluded = 0)."""
    n = len(ranks)
    return np.where(ranks < n, (n - 1 - ranks) / max(n - 1, 1), 0.0).astype(np.float32)


def hybrid_scores(semantic_ranks: np.ndarray, lexical_ranks: np.ndarray, alpha: float) -> np.ndarray:
    """Synopsis weighted hybrid on rank-normalised component scores."""
    validate_alpha(alpha)
    return alpha * rank_scores(semantic_ranks) + (1.0 - alpha) * rank_scores(lexical_ranks)


def hybrid_order(semantic_ranks: np.ndarray, lexical_ranks: np.ndarray, alpha: float, doc_ids: list[str]) -> np.ndarray:
    """Document indices ordered by the weighted hybrid score (ties: document ID)."""
    score = hybrid_scores(semantic_ranks, lexical_ranks, alpha)
    return np.lexsort((np.asarray(doc_ids), -score)).astype(np.uint16)


def rrf_scores(semantic_ranks: np.ndarray, lexical_ranks: np.ndarray, constant: int) -> np.ndarray:
    n = len(semantic_ranks)
    score = np.zeros(n, dtype=np.float64)
    for ranks in (semantic_ranks, lexical_ranks):
        present = ranks < n
        score[present] += 1.0 / (constant + ranks[present].astype(np.float64) + 1.0)
    return score


def rrf_order(semantic_ranks: np.ndarray, lexical_ranks: np.ndarray, constant: int, doc_ids: list[str]) -> np.ndarray:
    """Reciprocal-rank fusion over the full rankings (documents absent from both are dropped)."""
    score = rrf_scores(semantic_ranks, lexical_ranks, constant)
    included = np.flatnonzero(score > 0)
    return included[np.lexsort((np.asarray(doc_ids)[included], -score[included]))].astype(np.uint16)


def rank_index(order: np.ndarray, target: int, n_docs: int) -> int:
    """0-based position of ``target`` in ``order``; ``n_docs`` when absent."""
    positions = np.flatnonzero(order == target)
    return int(positions[0]) if len(positions) else n_docs


def ranking_metrics(ranks: np.ndarray, n_docs: int) -> dict[str, float]:
    """Recall@1/3/5/10 and MRR for one relevant document per query."""
    ranks = np.asarray(ranks)
    if ranks.size == 0:
        raise ValueError("ranking_metrics needs at least one query.")
    reciprocal = np.zeros(len(ranks), dtype=np.float64)
    present = ranks < n_docs
    reciprocal[present] = 1.0 / (ranks[present].astype(np.float64) + 1.0)
    return {
        "recall_at_1": float(np.mean(ranks < 1)),
        "recall_at_3": float(np.mean(ranks < 3)),
        "recall_at_5": float(np.mean(ranks < 5)),
        "recall_at_10": float(np.mean(ranks < 10)),
        "mrr": float(np.mean(reciprocal)),
    }


def multi_relevant_metrics(ranked_ids: Iterable[list[str]], relevant_sets: Iterable[set[str]], ks=(1, 3, 5, 10)) -> dict[str, float]:
    """Recall@K (any relevant item in top K) and MRR for graded/multi-label human judgements.

    Queries with an empty relevant set are excluded from the denominator and
    counted separately, because "no relevant technique exists" is a legitimate
    human judgement and must not be scored as a retrieval miss.
    """
    hits = {k: 0 for k in ks}
    reciprocal = 0.0
    scored = 0
    no_relevant = 0
    for ranking, relevant in zip(ranked_ids, relevant_sets):
        if not relevant:
            no_relevant += 1
            continue
        scored += 1
        first = next((i for i, tid in enumerate(ranking) if tid in relevant), None)
        if first is not None:
            reciprocal += 1.0 / (first + 1)
            for k in ks:
                if first < k:
                    hits[k] += 1
    if scored == 0:
        return {"queries_scored": 0, "queries_without_relevant_item": no_relevant}
    result = {f"recall_at_{k}": hits[k] / scored for k in ks}
    result.update({"mrr": reciprocal / scored, "queries_scored": scored, "queries_without_relevant_item": no_relevant})
    return result


def bounded_relevance_metrics(ranked_ids: Iterable[list[str]], relevant_sets: Iterable[set[str]],
                              judged_sets: Iterable[set[str]], ks=(1, 3, 5)) -> dict[str, dict[str, float]]:
    """Recall@K and MRR when some retrieved items were never judged by the raters.

    ``lower`` counts unjudged items as not relevant, ``upper`` counts them as relevant, and
    ``condensed`` removes them from the ranking before scoring. The true value lies between
    lower and upper. Queries without a judged relevant item are excluded from all three, as
    in :func:`multi_relevant_metrics`, so every variant is computed on the same queries.
    ``judged_at_k`` is the share of the top-K items that were judged, over all queries.
    """
    ranked_ids, relevant_sets, judged_sets = list(ranked_ids), list(relevant_sets), list(judged_sets)
    if not (len(ranked_ids) == len(relevant_sets) == len(judged_sets)):
        raise ValueError("Rankings, relevant sets and judged sets must have the same length.")
    for relevant, judged in zip(relevant_sets, judged_sets):
        if not set(relevant) <= set(judged):
            raise ValueError("Every relevant item must also be a judged item.")
    scored = [i for i, relevant in enumerate(relevant_sets) if relevant]
    lower = [ranked_ids[i] for i in scored]
    upper_sets = [set(relevant_sets[i]) | (set(ranked_ids[i]) - set(judged_sets[i])) for i in scored]
    condensed = [[t for t in ranked_ids[i] if t in judged_sets[i]] for i in scored]
    relevant = [relevant_sets[i] for i in scored]
    result = {"lower": multi_relevant_metrics(lower, relevant, ks),
              "upper": multi_relevant_metrics(lower, upper_sets, ks),
              "condensed": multi_relevant_metrics(condensed, relevant, ks)}
    for k in ks:
        shown = [t for ranking in ranked_ids for t in ranking[:k]]
        judged = sum(t in judged_sets[i] for i, ranking in enumerate(ranked_ids) for t in ranking[:k])
        result.setdefault("judged_at_k", {})[f"judged_at_{k}"] = judged / len(shown) if shown else float("nan")
    return result


def select_alpha(grid_rows: list[dict]) -> float:
    """Pick alpha by development MRR, tie-break development Recall@10, then lower alpha.

    ``grid_rows`` must come from the development partition only.
    """
    if not grid_rows:
        raise ValueError("Empty alpha grid.")
    best = max(grid_rows, key=lambda row: (row["mrr"], row["recall_at_10"], -row["alpha"]))
    return float(best["alpha"])


def validate_alpha(alpha: float) -> None:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)) or not np.isfinite(alpha) or not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must be a finite value between 0 and 1.")


def example_search_scores(description_ranks: np.ndarray, example_semantic: np.ndarray, example_lexical: np.ndarray,
                          semantic_weight: float, example_weight: float, doc_ids: list[str]) -> np.ndarray:
    """Final score of every technique when real examples are searched as well (candidate F2 of the procedure benchmark).

    ``description_ranks`` is the description hybrid's ranking; ``example_semantic`` and ``example_lexical`` hold each
    technique's best score among its own examples. Order by descending score, ties by document ID.
    """
    validate_alpha(semantic_weight)
    validate_alpha(example_weight)
    ids, n = np.asarray(doc_ids), len(doc_ids)

    def to_ranks(scores: np.ndarray, included: np.ndarray) -> np.ndarray:
        ranks = np.full(n, n, dtype=np.uint16)
        ranks[included[np.lexsort((ids[included], -scores[included]))]] = np.arange(len(included), dtype=np.uint16)
        return ranks

    semantic_ranks = to_ranks(example_semantic, np.arange(n))
    both = hybrid_scores(semantic_ranks, ranks_from_scores(example_lexical, positive_only=True), semantic_weight)
    example_ranks = to_ranks(both, np.flatnonzero(both > 0))
    return (1 - example_weight) * rank_scores(description_ranks) + example_weight * rank_scores(example_ranks)


def example_search_sum(description_semantic: np.ndarray, description_lexical: np.ndarray, example_semantic: np.ndarray,
                       example_lexical: np.ndarray, semantic_weight: float, example_weight: float) -> np.ndarray:
    """The same four scores as :func:`example_search_scores`, each ranked once and added up, without ranking the sums again."""
    validate_alpha(example_weight)

    def part(semantic: np.ndarray, lexical: np.ndarray) -> np.ndarray:
        return hybrid_scores(ranks_from_scores(semantic), ranks_from_scores(lexical, positive_only=True), semantic_weight)

    return (1 - example_weight) * part(description_semantic, description_lexical) + example_weight * part(example_semantic, example_lexical)
