"""The entailment models again, on statements that were judged later (plan of 27 Dec 2026, guide's point 39).

Why       In round 2 (scripts/evaluate_nli_support_v2.py) the largest model separated supported from unsupported claims better than
          the similarity (AUC 0.87 against 0.77), but only 15 claims were unsupported, so the gain could be chance. The second
          Gemini run has now been judged by people and gives new claims.
Data      new     claims of the second run (not the recommended actions), with the citations Gemini wrote: every unsupported one and
                  186 supported ones drawn at random (seed 20261227), because the large model needs seconds per claim. An AUC does
                  not depend on how many supported claims are drawn.
          first   the 882 claims of round 2 with their saved scores.
Measures  AUC of 1 - P(entailment) and of the similarity, on the new claims and as the mean of both studies weighted by their
          unsupported claims. Paired bootstrap of the gain, drawn within each study and answer (2,000 draws), 97.5% interval as
          in round 2 because two models are tried.
Adoption  a model joins the verifier as a review flag if its AUC on the new claims is at least 0.80, and the interval of the
          gain over both studies lies above 0. If both pass, the one with the higher AUC on the new claims.

Usage: python -I scripts/evaluate_nli_support_v3.py   -> results/nli_support_v3/summary.json, per_claim.csv
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import grounding_strict_checks_v1 as checks  # noqa: E402
from evaluate_nli_support_v1 import premise  # noqa: E402
from evaluate_nli_support_v2 import MODELS, entailment_scores  # noqa: E402
from src.triage.mitre_retrieval import MitreRetriever, load_retrieval_config  # noqa: E402

OUT, ROUND2 = ROOT / "results/nli_support_v3", ROOT / "results/nli_support_v2/per_claim.csv"
SEED, SUPPORTED, DRAWS = 20261227, 186, 2000


def new_claims() -> tuple[pd.DataFrame, dict]:
    frame, texts = checks.load()
    claims = frame[frame.condition.isin(checks.study.CONDITIONS) & (frame.claim_type != "recommendation")].merge(texts, on="item_id", validate="one_to_one")
    claims["supported"] = claims.final == "yes"
    bad, good = claims[~claims.supported], claims[claims.supported].sample(SUPPORTED, random_state=SEED)
    return pd.concat([bad, good]).reset_index(drop=True), {"claims": len(claims), "unsupported": len(bad), "scored": len(bad) + len(good)}


def similarity(claims: pd.DataFrame) -> np.ndarray:
    """As in scripts/evaluate_support_check_v1.py: the claim against each cited line with the app's sentence model, highest value."""
    from sentence_transformers import SentenceTransformer

    config = load_retrieval_config()
    encoder = SentenceTransformer(config["embedding_model"], revision=config.get("embedding_model_revision"), local_files_only=True, device="cpu")
    lines = [[part.split(": ", 1)[1] if ": " in part else part for part in str(c).split(" || ")] for c in claims.cited_evidence_text]
    flat = sorted({line for group in lines for line in group})
    vectors = dict(zip(flat, encoder.encode(flat, normalize_embeddings=True, show_progress_bar=False)))
    texts = encoder.encode(list(claims.claim_text.astype(str)), normalize_embeddings=True, show_progress_bar=False)
    return np.array([max(float(vectors[line] @ t) for line in group) for group, t in zip(lines, texts)])


def gain(studies: list[pd.DataFrame], column: str) -> dict:
    """Weighted mean AUC over the studies of the model and of the similarity, and the interval of their difference."""
    rng, weights = np.random.default_rng(SEED), np.array([(~s.supported).sum() for s in studies], float)

    def auc(rows: list[pd.DataFrame], name: str) -> float:
        return float(np.average([roc_auc_score(~r.supported, -r[name]) for r in rows], weights=weights))

    draws = []
    for _ in range(DRAWS):
        rows = [pd.concat([part.iloc[rng.integers(0, len(part), len(part))] for part in (s[s.supported], s[~s.supported])]) for s in studies]
        draws.append(auc(rows, column) - auc(rows, "similarity"))
    return {"auc": auc(studies, column), "auc_similarity": auc(studies, "similarity"), "gain": auc(studies, column) - auc(studies, "similarity"),
            "gain_ci97_5": np.percentile(draws, [1.25, 98.75]).tolist()}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    import torch

    torch.set_num_threads(8)  # half of the processor, so that the computer stays usable
    claims, sizes = new_claims()
    claims["similarity"] = similarity(claims)
    first = pd.read_csv(ROUND2)
    pairs, results = [(premise(c), str(t)) for c, t in zip(claims.cited_evidence_text, claims.claim_text)], {}
    for key, name in MODELS.items():
        column = f"p_entailment_{key}"
        claims[column], claims[f"answer_{key}"], _, seconds = entailment_scores(name, pairs)
        new, both = gain([claims], column), gain([claims, first], column)
        said = claims[f"answer_{key}"] != "entailment"
        results[key] = {"model": name, "new_claims": new, "both_studies": both, "seconds_per_claim": seconds / len(claims),
                        "flags_on_new_claims": {"unsupported_flagged": [int(said[~claims.supported].sum()), int((~claims.supported).sum())],
                                                "supported_flagged": [int(said[claims.supported].sum()), int(claims.supported.sum())]},
                        "passes_the_rule": bool(new["auc"] >= 0.80 and both["gain_ci97_5"][0] > 0)}
        print(key, json.dumps(results[key]), flush=True)
    passing = [k for k in MODELS if results[k]["passes_the_rule"]]
    summary = {"experiment": "nli_support_v3", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "new_claims": sizes,
               "first_study_claims": {"claims": len(first), "unsupported": int((~first.supported).sum())}, "models": results,
               "adopted": max(passing, key=lambda k: results[k]["new_claims"]["auc"]) if passing else None}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    claims[["item_id", "condition", "claim_type", "supported", "similarity", *(f"{c}_{k}" for k in MODELS for c in ("p_entailment", "answer"))]].to_csv(OUT / "per_claim.csv", index=False)
    print("adopted:", summary["adopted"])


if __name__ == "__main__":
    main()
