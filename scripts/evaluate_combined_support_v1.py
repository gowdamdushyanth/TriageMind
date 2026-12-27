"""Can the three support checks together find unsupported claims better than the entailment model alone? (plan of 27 Dec 2026)

Why       The entailment model marks 12 of 14 unsupported new claims, and also 37 of 186 supported ones. Two other checks exist: the word
          check (support_check.py) and the similarity of the claim to its cited lines. Learned together, they may make fewer false marks.
Learn     On the FIRST study only (882 claims, 15 unsupported): logistic regression, balanced classes, C = 1, on three standardised values:
          the logit of P(entailment) of the base model, the similarity, and whether the word check marks the claim. Nothing is tuned.
Test      Once on the claims of the SECOND study (14 unsupported, 186 supported; results/nli_support_v3). All scores were saved before.
Measures  AUC of the combination and of the entailment model alone; interval of the gain from 2,000 paired bootstrap draws within each answer.
          With the cut-off below which 15% of the supported claims of the first study lie: how many claims of each kind are marked.
Adoption  The app uses the combination only if the whole 95% interval of the gain lies above 0. Otherwise it keeps the entailment model.
Limit     15 unsupported claims are few to learn from. A small gain cannot be seen with this data.

Usage: python scripts/evaluate_combined_support_v1.py   -> results/combined_support_v1/summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

OUT = ROOT / "results/combined_support_v1/summary.json"
SEED, DRAWS, SHARE = 20261227, 2000, 0.15


def values(claims: pd.DataFrame) -> np.ndarray:
    p = claims["p_entailment_base"].clip(1e-7, 1 - 1e-7)
    return np.column_stack([np.log(p / (1 - p)), claims["similarity"], claims["mention_flag"].astype(float)])


def test(first: pd.DataFrame, second: pd.DataFrame) -> dict:
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)).fit(values(first), ~first.supported)
    learned, new = (model.predict_proba(values(f))[:, 1] for f in (first, second))
    bad, alone = (~second.supported).to_numpy(), -second["p_entailment_base"].to_numpy()
    rng, gains = np.random.default_rng(SEED), []
    for _ in range(DRAWS):
        rows = np.concatenate([rng.choice(np.flatnonzero(kind), kind.sum()) for kind in (bad, ~bad)])
        gains.append(roc_auc_score(bad[rows], new[rows]) - roc_auc_score(bad[rows], alone[rows]))
    marks = {}
    for name, before, now in (("combination", learned, new), ("entailment_alone", -first["p_entailment_base"].to_numpy(), alone)):
        marked = now > np.quantile(before[first.supported.to_numpy()], 1 - SHARE)
        marks[name] = {"unsupported_marked": [int(marked[bad].sum()), int(bad.sum())], "supported_marked": [int(marked[~bad].sum()), int((~bad).sum())]}
    interval = np.percentile(gains, [2.5, 97.5]).tolist()
    return {"weights": dict(zip(("logit_p_entailment", "similarity", "word_check"), model[-1].coef_[0].tolist())),
            "auc_combination": float(roc_auc_score(bad, new)), "auc_entailment_alone": float(roc_auc_score(bad, alone)),
            "gain": float(roc_auc_score(bad, new) - roc_auc_score(bad, alone)), "gain_ci95": interval, "marks_on_new_claims": marks, "adopted": interval[0] > 0}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    import grounding_strict_checks_v1 as second_study
    from src.ai.support_check import unsupported_mentions

    first, second = pd.read_csv(ROOT / "results/nli_support_v2/per_claim.csv"), pd.read_csv(ROOT / "results/nli_support_v3/per_claim.csv")
    texts = second_study.load()[1].set_index("item_id").loc[second.item_id]
    second["mention_flag"] = [bool(unsupported_mentions(t, str(e).replace(" || ", "\n"))) for t, e in zip(texts.claim_text, texts.cited_evidence_text)]
    result = {"experiment": "combined_support_v1", "plan": __doc__, **test(first, second)}
    OUT.parent.mkdir(parents=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "plan"}, indent=1))


if __name__ == "__main__":
    main()
