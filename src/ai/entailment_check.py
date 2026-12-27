"""An entailment model as a second support check for Gemini's claims (adopted 27 Dec 2026, guide's point 39).

A small classifier for natural language inference reads a claim with its cited lines and says how likely it is that the lines entail
the claim. It writes no text and runs on this computer. On claims that were judged by people after the model had been fixed, it
separates unsupported from supported claims with an AUC of 0.89 (word similarity 0.64; scripts/evaluate_nli_support_v3.py). With the
cut-off chosen on the first study it marks 12 of the 14 unsupported new claims and 37 of 186 supported ones
(scripts/choose_entailment_cutoff_v1.py). Since pipeline v10 it reads the lines as sentences (src/ai/plain_evidence.py): it still marks 12
of the 14, but only 12 of the 186 (scripts/evaluate_fact_checkers_v1.py). It is a mark for the analyst: it never accepts or rejects an answer.

The model (about 700 MB) is optional. If it is not on this computer, the check is skipped and the app says so.
Download once: python -m src.ai.entailment_check
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from src.ai.plain_evidence import plain_evidence

CLAIM_FIELDS = ("summary_claims", "observed_facts", "hypotheses")  # as in the evaluation; recommended steps have their own mark
FLAG = "weak_support_by_entailment"
MODEL, REVISION = "cross-encoder/nli-deberta-v3-base", "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"


class EntailmentCheck:
    def __init__(self, score: Callable[[Sequence[tuple[str, str]]], Sequence[float]], cutoff: float, plain: bool = False):
        """``score`` gives P(entailment) for pairs of (cited lines, claim). ``plain``: the lines are first turned into sentences."""
        self.score, self.cutoff, self.plain = score, float(cutoff), plain

    @classmethod
    def load(cls, settings: Mapping[str, Any]) -> "EntailmentCheck | None":
        """The check with the model saved on this computer, or None if the model is not there. Never downloads."""
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        source = {"pretrained_model_name_or_path": settings["model"], "revision": settings["revision"], "local_files_only": True}
        try:
            tokenizer, model = AutoTokenizer.from_pretrained(**source), AutoModelForSequenceClassification.from_pretrained(**source).eval()
        except (OSError, ValueError):
            return None
        entails = next(i for i, name in model.config.id2label.items() if name.lower().startswith("entail"))

        def score(pairs: Sequence[tuple[str, str]]) -> list[float]:
            with torch.no_grad():
                encoded = tokenizer([a for a, _ in pairs], [b for _, b in pairs], truncation="only_first", max_length=512, padding=True, return_tensors="pt")
                return torch.softmax(model(**encoded).logits, dim=-1)[:, int(entails)].tolist()

        return cls(score, settings["cutoff"], settings.get("evidence") == "plain sentences")

    def flags(self, answer: Mapping[str, Any], evidence: Mapping[str, str]) -> list[str]:
        """One flag for every claim that its cited lines hardly entail, e.g. 'weak_support_by_entailment:hypotheses[0]'."""
        places, pairs = [], []
        for field in CLAIM_FIELDS:
            for index, item in enumerate(answer.get(field) or []):
                cited = [str(evidence[ref]) for ref in item.get("evidence_refs") or [] if ref in evidence]
                if cited and str(item.get("text", "")).strip():
                    places.append(f"{field}[{index}]")
                    pairs.append((plain_evidence(cited) if self.plain else " ".join(cited), str(item["text"])))
        if not pairs:
            return []
        return [f"{FLAG}:{place}" for place, chance in zip(places, self.score(pairs)) if chance < self.cutoff]


if __name__ == "__main__":
    from huggingface_hub import snapshot_download

    print("saved in", snapshot_download(MODEL, revision=REVISION, allow_patterns=["*.json", "*.model", "*.safetensors", "*.txt"]))
