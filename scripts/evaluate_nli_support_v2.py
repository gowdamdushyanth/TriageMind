"""Bigger entailment (NLI) models as the semantic support check (23 Dec 2026).

Asked by the project guide (point 39). Round 1 (results/nli_support_v1) used the smallest model, nli-deberta-v3-xsmall: AUC 0.72,
below the Sentence-BERT similarity (0.77), so it was not adopted. Round 2 asks whether a bigger model changes that. Two models are
fixed here, before any is run:

  base   cross-encoder/nli-deberta-v3-base                         (about 184 million parameters; SNLI and MultiNLI; Apache 2.0)
  large  MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli  (about 435 million parameters; five NLI datasets, so it is
                                                                    meant for text unlike its training data; MIT licence)

Data     exactly as round 1: the 882 claims among the 1,133 judged statements, 15 of them unsupported; premise = the cited lines,
         hypothesis = the claim; the processor only.
Measures as round 1: AUC of 1 - P(entailment) for "unsupported"; paired bootstrap of the gain over the similarity (2,000 draws,
         seed 20261223); flags at the model's own answer; the same for "mention check or NLI"; time per claim.
Adoption as round 1 (AUC at least 0.80 and the gain over the similarity above 0), but because two models are tried the gain's
         interval is 97.5% (Bonferroni: 1.25 and 98.75 percentiles). If both pass, the one with the higher AUC is named. An
         adopted model joins the verifier as a review flag only; it never rejects an answer on its own.

Usage: python -I scripts/evaluate_nli_support_v2.py   -> results/nli_support_v2/summary.json, per_claim.csv
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from evaluate_nli_support_v1 import premise  # noqa: E402
from evaluate_support_check_v1 import labelled  # noqa: E402

OUT = ROOT / "results/nli_support_v2"
SAVED = ROOT / "results/support_check_v1/per_statement.csv"
ROUND1 = ROOT / "results/nli_support_v1/per_claim.csv"
MODELS = {"base": "cross-encoder/nli-deberta-v3-base", "large": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"}
SEED, DRAWS = 20261223, 2000


def entailment_scores(name: str, pairs: list[tuple[str, str]]) -> tuple[np.ndarray, list[str], list[str], float]:
    """P(entailment) and the model's own answer per pair, its label names, and the seconds taken."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval()
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    labels = ["entailment" if l.startswith("entail") else "contradiction" if l.startswith("contra") else
              "neutral" if l.startswith("neutral") or l.startswith("not_entail") else l for l in labels]
    if "entailment" not in labels:
        raise SystemExit(f"{name}: no entailment label in {labels}")
    started, chances = time.perf_counter(), []
    with torch.no_grad():
        for start in range(0, len(pairs), 16):
            batch = pairs[start:start + 16]
            encoded = tokenizer([p for p, _ in batch], [h for _, h in batch], truncation="only_first", max_length=512,
                                padding=True, return_tensors="pt")
            chances.append(torch.softmax(model(**encoded).logits, dim=-1).numpy())
    chances = np.concatenate(chances)
    answers = [labels[i] for i in chances.argmax(axis=1)]
    return chances[:, labels.index("entailment")], answers, labels, time.perf_counter() - started


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    frame = labelled()
    saved = pd.read_csv(SAVED).set_index("item_id").loc[frame["item_id"]]
    if (saved["supported"].to_numpy() != frame["supported"].to_numpy()).any():
        raise SystemExit("The labels differ from results/support_check_v1")
    frame["similarity"], frame["mention_flag"] = saved["similarity"].to_numpy(), saved["flagged"].to_numpy()
    claims = frame[~frame["action"]].reset_index(drop=True)
    first = pd.read_csv(ROUND1)
    if list(first["item_id"]) != list(claims["item_id"]):
        raise SystemExit("The claims differ from round 1")
    claims["p_entailment_xsmall"] = first["p_entailment"].to_numpy()
    pairs = [(premise(c), str(t)) for c, t in zip(claims["cited_evidence_text"], claims["claim_text"])]
    bad = (~claims["supported"]).to_numpy()
    rng = np.random.default_rng(SEED)
    picks = [p for p in (rng.integers(0, len(claims), len(claims)) for _ in range(DRAWS)) if bad[p].any() and not bad[p].all()]

    def flags(column: pd.Series) -> dict:
        return {"unsupported_flagged": int(column[bad].sum()), "unsupported": int(bad.sum()),
                "supported_flagged": int(column[~bad].sum()), "supported": int((~bad).sum()),
                "recall": float(column[bad].mean()), "false_flag_rate": float(column[~bad].mean()),
                "precision": float(bad[column.to_numpy()].mean()) if column.any() else None}

    similarity = -claims["similarity"].to_numpy()
    results = {}
    for key, name in MODELS.items():
        p, answers, labels, seconds = entailment_scores(name, pairs)
        claims[f"p_entailment_{key}"], claims[f"answer_{key}"] = p, answers
        flag = claims[f"answer_{key}"] != "entailment"
        gains = [roc_auc_score(bad[i], 1 - p[i]) - roc_auc_score(bad[i], similarity[i]) for i in picks]
        auc = float(roc_auc_score(bad, 1 - p))
        interval = np.percentile(gains, [1.25, 98.75]).tolist()
        results[key] = {"model": name, "labels": labels, "auc_unsupported": auc,
                        "gain_over_similarity": {"mean": float(np.mean(gains)), "ci97_5": interval, "draws": len(gains)},
                        "flags": {"nli": flags(flag), "mention_or_nli": flags(flag | claims["mention_flag"])},
                        "answers": pd.Series(answers).value_counts().to_dict(),
                        "seconds_for_all_claims": round(seconds, 1), "milliseconds_per_claim": round(1000 * seconds / len(claims), 1),
                        "passes_the_rule": bool(auc >= 0.80 and interval[0] > 0)}
    passing = [k for k in MODELS if results[k]["passes_the_rule"]]
    summary = {"experiment": "nli_support_v2", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "claims": len(claims), "unsupported_claims": int(bad.sum()),
               "auc_similarity": float(roc_auc_score(bad, similarity)),
               "auc_round1_xsmall": float(roc_auc_score(bad, 1 - claims["p_entailment_xsmall"])),
               "mention_check_flags": flags(claims["mention_flag"]), "models": results,
               "adopted": max(passing, key=lambda k: results[k]["auc_unsupported"]) if passing else None}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    keep = ["item_id", "condition", "claim_type", "supported", "similarity", "mention_flag", "p_entailment_xsmall"]
    claims[keep + [f"{c}_{k}" for k in MODELS for c in ("p_entailment", "answer")]].to_csv(OUT / "per_claim.csv", index=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1))


if __name__ == "__main__":
    main()
