"""Does the cited evidence entail the statement? An entailment (NLI) model as a semantic support check (22 Dec 2026).

Asked by the project guide (point 39): the verifier should check whether the cited evidence supports a statement, not only that
the citation exists. The mention check (src/ai/support_check.py) finds named items that are missing from the cited lines; the
Sentence-BERT similarity separates supported from unsupported claims with an AUC of 0.77 (results/support_check_v1). Here a
model trained for natural language inference reads each claim with its cited lines and says whether they entail it.

Data     the same 1,133 judged statements as results/support_check_v1 (labels: the reviewers' common answer, or the third
         person's). Only the 882 claims are scored: an action ("review the logs") is not a statement that evidence can entail.
Model    cross-encoder/nli-deberta-v3-xsmall (Apache 2.0, about 70 million parameters, a classifier, not a language model that
         writes text), on the processor. Premise: the cited lines; hypothesis: the claim.
Measures AUC of 1 - P(entailment) for "unsupported", against the similarity of results/support_check_v1, with a paired bootstrap
         over claims (2,000 draws, seed 20261222). Flag at the model's own answer (not "entailment"): unsupported claims
         flagged, supported claims flagged, and the same for "mention check or NLI".
Adoption the NLI flag joins the verifier as a review flag if its AUC is at least 0.80 and the AUC gain over the similarity has a
         95% interval above 0. It never rejects an answer on its own: there are only 15 unsupported claims.

Usage: python scripts/evaluate_nli_support_v1.py   -> results/nli_support_v1/summary.json, per_claim.csv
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
from evaluate_support_check_v1 import labelled  # noqa: E402

OUT = ROOT / "results/nli_support_v1"
SAVED = ROOT / "results/support_check_v1/per_statement.csv"
MODEL = "cross-encoder/nli-deberta-v3-xsmall"
SEED, DRAWS = 20261222, 2000


def premise(cited: object) -> str:
    if not isinstance(cited, str):
        return ""
    return " ".join(part.split(": ", 1)[1] if ": " in part else part for part in cited.split(" || "))


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    from sentence_transformers import CrossEncoder

    frame = labelled()
    saved = pd.read_csv(SAVED).set_index("item_id").loc[frame["item_id"]]
    if (saved["supported"].to_numpy() != frame["supported"].to_numpy()).any():
        raise SystemExit("The labels differ from results/support_check_v1")
    frame["similarity"], frame["mention_flag"] = saved["similarity"].to_numpy(), saved["flagged"].to_numpy()
    claims = frame[~frame["action"]].reset_index(drop=True)
    model = CrossEncoder(MODEL, device="cpu")
    labels = [model.config.id2label[i].lower() for i in range(len(model.config.id2label))]
    started = time.perf_counter()
    logits = model.predict([(premise(c), str(t)) for c, t in zip(claims["cited_evidence_text"], claims["claim_text"])],
                           batch_size=32, show_progress_bar=False)
    seconds = time.perf_counter() - started
    chances = np.exp(logits - logits.max(axis=1, keepdims=True))
    chances /= chances.sum(axis=1, keepdims=True)
    claims["p_entailment"] = chances[:, labels.index("entailment")]
    claims["nli_answer"] = [labels[i] for i in chances.argmax(axis=1)]
    claims["nli_flag"] = claims["nli_answer"] != "entailment"

    bad = (~claims["supported"]).to_numpy()
    auc_nli = float(roc_auc_score(bad, 1 - claims["p_entailment"]))
    auc_sim = float(roc_auc_score(bad, -claims["similarity"]))
    rng = np.random.default_rng(SEED)
    gains = []
    for _ in range(DRAWS):
        pick = rng.integers(0, len(claims), len(claims))
        if bad[pick].all() or not bad[pick].any():
            continue
        gains.append(roc_auc_score(bad[pick], 1 - claims["p_entailment"].to_numpy()[pick]) - roc_auc_score(bad[pick], -claims["similarity"].to_numpy()[pick]))
    gain = {"mean": float(np.mean(gains)), "ci95": np.percentile(gains, [2.5, 97.5]).tolist(), "draws": len(gains)}

    def flags(column: pd.Series) -> dict:
        return {"unsupported_flagged": int(column[bad].sum()), "unsupported": int(bad.sum()),
                "supported_flagged": int(column[~bad].sum()), "supported": int((~bad).sum()),
                "recall": float(column[bad].mean()), "false_flag_rate": float(column[~bad].mean()),
                "precision": float(bad[column.to_numpy()].mean()) if column.any() else None}

    adopt = auc_nli >= 0.80 and gain["ci95"][0] > 0
    summary = {"experiment": "nli_support_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__, "model": MODEL,
               "labels": labels, "claims": len(claims), "unsupported_claims": int(bad.sum()),
               "auc_unsupported": {"nli": auc_nli, "similarity": auc_sim, "gain_nli_minus_similarity": gain},
               "flags": {"nli": flags(claims["nli_flag"]), "mention_check": flags(claims["mention_flag"]),
                         "mention_or_nli": flags(claims["nli_flag"] | claims["mention_flag"])},
               "nli_answers": claims["nli_answer"].value_counts().to_dict(),
               "seconds_for_all_claims": round(seconds, 1), "milliseconds_per_claim": round(1000 * seconds / len(claims), 1),
               "adopted_by_the_rule": bool(adopt)}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    claims[["item_id", "condition", "claim_type", "supported", "similarity", "mention_flag", "p_entailment", "nli_answer"]].to_csv(OUT / "per_claim.csv", index=False)
    print(json.dumps({k: summary[k] for k in ("claims", "unsupported_claims", "auc_unsupported", "flags", "nli_answers", "milliseconds_per_claim", "adopted_by_the_rule")}, indent=1))


if __name__ == "__main__":
    main()
