"""Fewer false marks on Gemini's claims: checkers made for this task, and evidence in plain words (plan of 27 Dec 2026, guide's point 39).

Weak point  The app marks claims that may not follow from their cited lines. On the second study it marks 12 of the 14 unsupported claims, but
            also 37 of the 186 supported ones. One wrong mark in five good claims costs the analyst's trust.
Two reasons (from the first study only): the present model was trained on general sentence pairs, and it reads raw lines such as "dpkts: 0".
Candidates  model    base  cross-encoder/nli-deberta-v3-base, as in the app
                     hhem  vectara/hallucination_evaluation_model (HHEM-2.1-open, a fine-tuned FLAN-T5-base), made to find claims a text does not support
                     mini  lytang/MiniCheck-RoBERTa-Large (Tang, Laban and Durrett, EMNLP 2024), made to check claims against a text
            evidence raw   the cited lines as they are
                     plain the same lines as sentences (src/ai/plain_evidence.py); every value is copied
            base with raw lines is the present check.
Choice      on the FIRST study (882 claims, 15 unsupported) alone: the pair with the highest AUC. Its cut-off is the score below which 10% of the
            supported claims of the first study lie (the present cut-off was made with 15%).
Test        once, on the same 200 claims of the second study as in results/nli_support_v3 (14 unsupported, 186 supported).
Adoption    the chosen pair replaces the present check if it marks at least 12 of the 14 unsupported claims, and fewer supported claims than the
            present check, with an exact McNemar test at p < 0.05. If the present pair is chosen, nothing changes.
Limit       14 and 15 unsupported claims are few. The two studies have the same kind of alerts and the same reviewers.

Usage: python -I scripts/evaluate_fact_checkers_v1.py score MODEL FOLDER [FIRST LAST]   scores of the first study, in parts if wanted
       python -I scripts/evaluate_fact_checkers_v1.py choose                -> results/fact_checkers_v1/choice.json
       python -I scripts/evaluate_fact_checkers_v1.py test FOLDER           once -> summary.json, per_claim.csv
FOLDER holds the model files: hf_hhem (revision de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8), hf_t5 (config and tokenizer of google/flan-t5-base) and
hf_mini (revision 74c8919647e61ed0f71bc177d94f10930f090068). No code from the model pages is run.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.ai.plain_evidence import plain_evidence  # noqa: E402

OUT = ROOT / "results/fact_checkers_v1"
FIRST, SECOND = ROOT / "results/nli_support_v2/per_claim.csv", ROOT / "results/nli_support_v3/per_claim.csv"
PRESENT = json.loads((ROOT / "results/nli_support_v3/cutoff.json").read_text(encoding="utf-8"))["cutoff"]
MODELS, EVIDENCE = ("base", "hhem", "mini"), ("raw", "plain")
SHARE, THREADS, BATCH = 0.10, 5, 16
HHEM_PROMPT = "<pad> Determine if the hypothesis is true given the premise?\n\nPremise: {text1}\n\nHypothesis: {text2}"


def lines_of(cited: object) -> list[str]:
    return [part.split(": ", 1)[1] if ": " in part else part for part in cited.split(" || ")] if isinstance(cited, str) else []


def premise(cited: object, evidence: str) -> str:
    return " ".join(lines_of(cited)) if evidence == "raw" else plain_evidence(lines_of(cited))


def load(name: str, folder: Path):
    """A function from pairs of (evidence, claim) to the chance that the evidence supports the claim."""
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, T5ForTokenClassification

    torch.set_num_threads(THREADS)
    if name == "base":
        source = {"pretrained_model_name_or_path": "cross-encoder/nli-deberta-v3-base", "revision": "6c749ce3425cd33b46d187e45b92bbf96ee12ec7", "local_files_only": True}
        tokenizer, model = AutoTokenizer.from_pretrained(**source), AutoModelForSequenceClassification.from_pretrained(**source).eval()
        column = next(int(i) for i, label in model.config.id2label.items() if label.lower().startswith("entail"))
        encode = lambda pairs: tokenizer([a for a, _ in pairs], [b for _, b in pairs], truncation="only_first", max_length=512, padding=True, return_tensors="pt")  # noqa: E731
        answer = lambda batch: model(**batch).logits  # noqa: E731
    elif name == "hhem":
        from safetensors.torch import load_file

        tokenizer = AutoTokenizer.from_pretrained(folder / "hf_t5", local_files_only=True)
        config = AutoConfig.from_pretrained(folder / "hf_t5", local_files_only=True)
        model = T5ForTokenClassification(config)
        weights = {k.removeprefix("t5."): v for k, v in load_file(folder / "hf_hhem/model.safetensors").items()}
        left = model.load_state_dict(weights, strict=False)
        if left.unexpected_keys or [k for k in left.missing_keys if "embed_tokens" not in k]:
            raise SystemExit(f"HHEM weights do not fit: {left}")
        model.eval()
        column = 1
        encode = lambda pairs: tokenizer([HHEM_PROMPT.format(text1=a, text2=b) for a, b in pairs], padding=True, return_tensors="pt")  # noqa: E731
        answer = lambda batch: model(**batch).logits[:, 0, :]  # noqa: E731
    else:
        tokenizer = AutoTokenizer.from_pretrained(folder / "hf_mini", local_files_only=True)
        config = AutoConfig.from_pretrained(folder / "hf_mini", local_files_only=True)
        with torch.device("meta"):
            model = AutoModelForSequenceClassification.from_config(config)
        weights = torch.load(folder / "hf_mini/pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True)
        left = model.load_state_dict(weights, strict=False, assign=True)
        if left.missing_keys:
            raise SystemExit(f"MiniCheck weights do not fit: {left}")
        embeddings = model.roberta.embeddings  # buffers without saved values
        embeddings.position_ids = torch.arange(config.max_position_embeddings).expand((1, -1))
        embeddings.token_type_ids = torch.zeros(embeddings.position_ids.size(), dtype=torch.long)
        model.eval()
        column = 1
        encode = lambda pairs: tokenizer([a + tokenizer.eos_token + b for a, b in pairs], truncation=True, max_length=512, padding=True, return_tensors="pt")  # noqa: E731
        answer = lambda batch: model(**batch).logits  # noqa: E731

    def score(pairs: list[tuple[str, str]]) -> np.ndarray:
        order, values = np.argsort([len(a) + len(b) for a, b in pairs]), np.zeros(len(pairs))
        with torch.no_grad():
            for start in range(0, len(pairs), BATCH):  # pairs of similar length together, for speed
                part = order[start:start + BATCH]
                values[part] = torch.softmax(answer(encode([pairs[i] for i in part])), dim=-1)[:, column].numpy()
        return values

    return score


def first_study() -> pd.DataFrame:
    from evaluate_support_check_v1 import labelled

    frame = labelled()
    claims, saved = frame[~frame["action"]].reset_index(drop=True), pd.read_csv(FIRST)
    if list(saved.item_id) != list(claims.item_id) or list(saved.supported) != list(claims.supported):
        raise SystemExit("The claims differ from results/nli_support_v2")
    return claims.assign(saved_base=saved.p_entailment_base)


def score_first(name: str, folder: str, start: str = "0", stop: str = "882") -> None:
    began, claims = time.perf_counter(), first_study().iloc[int(start):int(stop)]
    model = load(name, Path(folder))
    rows = pd.DataFrame({"item_id": claims.item_id, "supported": claims.supported})
    for evidence in EVIDENCE:
        rows[f"{name}_{evidence}"] = model([(premise(c, evidence), str(t)) for c, t in zip(claims.cited_evidence_text, claims.claim_text)])
    if name == "base" and np.abs(rows.base_raw - claims.saved_base).max() > 1e-3:
        raise SystemExit("The present model does not repeat its saved scores")
    parts = OUT / "first_study_parts"
    parts.mkdir(parents=True, exist_ok=True)
    rows.to_csv(parts / f"{name}_{int(start):04d}.csv", index=False)
    print(name, len(rows), "claims", round(time.perf_counter() - began), "s")


def choose() -> None:
    if (OUT / "choice.json").exists():
        raise SystemExit("Already chosen.")
    tables = [pd.concat([pd.read_csv(p) for p in sorted((OUT / "first_study_parts").glob(f"{m}_*.csv"))]).set_index("item_id") for m in MODELS]
    frame = pd.concat([tables[0], *(t.drop(columns="supported") for t in tables[1:])], axis=1)
    if len(frame) != 882 or frame.isna().any().any() or frame.index.duplicated().any():
        raise SystemExit("Some scores are missing")
    pairs = {f"{m}_{e}": float(roc_auc_score(~frame.supported, -frame[f"{m}_{e}"])) for m in MODELS for e in EVIDENCE}
    chosen = max(pairs, key=pairs.get)
    cut = float(np.quantile(frame.loc[frame.supported, chosen], SHARE))
    marked = frame[chosen] < cut
    frame.round(8).to_csv(OUT / "first_study.csv")
    result = {"plan": __doc__, "auc_on_the_first_study": pairs, "chosen": chosen, "cutoff": cut,
              "first_study_where_it_was_chosen": {"unsupported_marked": [int((marked & ~frame.supported).sum()), int((~frame.supported).sum())],
                                                  "supported_marked": [int((marked & frame.supported).sum()), int(frame.supported.sum())]}}
    (OUT / "choice.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "plan"}, indent=1))


def test(folder: str) -> None:
    if (OUT / "summary.json").exists():
        raise SystemExit("Already run.")
    from evaluate_nli_support_v3 import new_claims

    choice, (claims, _), saved = json.loads((OUT / "choice.json").read_text(encoding="utf-8")), new_claims(), pd.read_csv(SECOND)
    if choice["chosen"] == "base_raw":
        raise SystemExit("The present check was chosen again; nothing to test.")
    if list(saved.item_id) != list(claims.item_id):
        raise SystemExit("The claims differ from results/nli_support_v3")
    name, evidence = choice["chosen"].split("_")
    began = time.perf_counter()
    new = load(name, Path(folder))([(premise(c, evidence), str(t)) for c, t in zip(claims.cited_evidence_text, claims.claim_text)])
    seconds, good = time.perf_counter() - began, claims.supported.to_numpy(bool)
    marked, present = new < choice["cutoff"], saved.p_entailment_base.to_numpy() < PRESENT
    fewer, more = int((present & ~marked & good).sum()), int((marked & ~present & good).sum())
    p = float(binomtest(fewer, fewer + more).pvalue) if fewer + more else 1.0
    count = lambda m: {"unsupported_marked": [int((m & ~good).sum()), int((~good).sum())], "supported_marked": [int((m & good).sum()), int(good.sum())]}  # noqa: E731
    rules = {"at_least_12_of_14_unsupported": count(marked)["unsupported_marked"][0] >= 12, "fewer_wrong_marks": fewer > more and p < 0.05}
    summary = {"experiment": "fact_checkers_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__, "chosen": choice["chosen"], "cutoff": choice["cutoff"],
               "auc_on_the_second_study": {"chosen": float(roc_auc_score(~good, -new)), "present": float(roc_auc_score(~good, -saved.p_entailment_base))},
               "chosen_check": count(marked), "present_check": count(present), "wrong_marks_only_present": fewer, "wrong_marks_only_new": more, "mcnemar_exact_p": p,
               "seconds_per_claim": seconds / len(claims), "adoption": {"rules": rules, "adopted": all(rules.values())}}
    pd.DataFrame({"item_id": claims.item_id, "supported": good, "score": new.round(8), "marked": marked, "marked_by_present_check": present}).to_csv(OUT / "per_claim.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1))


if __name__ == "__main__":
    {"score": score_first, "choose": choose, "test": test}[sys.argv[1]](*sys.argv[2:])
