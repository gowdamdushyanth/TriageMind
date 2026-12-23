"""Can unsupported statements of the LLM be found automatically, and how long does verification take? (22 Dec 2026)

Asked by the project guide: a semantic-support check, the significance of the lower grounded-claim rate with RAG, and the time
of the verification step. No LLM is called; nothing in the app is chosen from these numbers.

Data    the 1,133 statements of the Gemini run gemini_20261213_102830 that two reviewers judged against their cited lines
        (data/human_study_v1/grounding/...): the label is the reviewers' common answer, or the third person's where they
        differed. Claims (summary, observed facts, hypotheses) are judged "supported by the cited evidence"; recommended
        actions "supported". The rates must equal results/human_study_v1/grounding/run_20261220_095937.
Checks
  1 mention check   src/ai/support_check.py: fields, numbers, attack categories and ATT&CK identifiers in a statement that its
                    cited lines do not contain. Its rules were written AFTER the unsupported statements had been read, so
                    its score here is optimistic; it needs a fresh set of judged statements.
  2 similarity      Sentence-BERT (the app's model) between the statement and each cited line, highest value; how well a low
                    value points to an unsupported statement (area under the ROC curve).
  3 significance    Fisher's exact test of unsupported claims and actions, RAG against LLM only.
  4 time            the verifier (src/ai/grounding_verifier_v2.py, with the mention check) on the 120 saved answers:
                    median and 95th percentile of 20 repetitions each.
Usage: python scripts/evaluate_support_check_v1.py   -> results/support_check_v1/summary.json
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ai.grounding_verifier_v2 import verify_grounded_response_v2  # noqa: E402
from src.ai.prompt_builder_v2 import build_grounded_prompt_v2  # noqa: E402
from src.ai.support_check import unsupported_mentions  # noqa: E402
from src.triage.mitre_retrieval import MitreRetriever, load_retrieval_config  # noqa: E402

RUN = "gemini_20261213_102830"
FORMS = ROOT / "data/human_study_v1/grounding" / RUN
ANSWERS = ROOT / "results/generation_evaluation_v1" / RUN
RECORDED = ROOT / "results/human_study_v1/grounding/run_20261220_095937/summary.json"
OUT = ROOT / "results/support_check_v1"
REPEATS = 20


def labelled() -> pd.DataFrame:
    r1, r2 = (pd.read_csv(FORMS / f"reviewer_{i}_claims.csv") for i in (1, 2))
    adjudicated = pd.read_csv(FORMS / "adjudication.csv").set_index("item_id")["final_judgement"]
    frame = r1.merge(r2[["item_id", "supported_by_cited_evidence", "recommendation_supported"]], on="item_id", suffixes=("_1", "_2"))
    frame = frame.merge(pd.read_csv(FORMS / "PRIVATE_conditions.csv"), on="item_id")
    action = frame["claim_type"] == "recommendation"
    first = np.where(action, frame["recommendation_supported_1"], frame["supported_by_cited_evidence_1"])
    second = np.where(action, frame["recommendation_supported_2"], frame["supported_by_cited_evidence_2"])
    final = np.where(first == second, first, frame["item_id"].map(adjudicated))
    if pd.isna(final).any() or not set(final) <= {"yes", "no"}:
        raise SystemExit("A statement has no final label.")
    return frame.assign(action=action, supported=final == "yes")


def rates(frame: pd.DataFrame) -> dict:
    out = {}
    for condition, part in frame.groupby("condition"):
        claims, actions = part[~part.action], part[part.action]
        out[condition] = {"claims": len(claims), "grounded_claim_rate_percent": 100 * claims.supported.mean(),
                          "recommendations": len(actions), "unsupported_action_rate_percent": 100 * (~actions.supported).mean()}
    return out


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    frame = labelled()
    recorded = json.loads(RECORDED.read_text(encoding="utf-8"))["rates"]
    now = rates(frame)
    for condition, values in now.items():
        for key, value in values.items():
            if abs(value - recorded[condition][key]) > 1e-9:
                raise SystemExit(f"{condition} {key}: {value} differs from the recorded {recorded[condition][key]}")

    # 1 Mention check
    frame["mentions"] = [unsupported_mentions(t, c) for t, c in zip(frame["claim_text"], frame["cited_evidence_text"].fillna(""))]
    frame["flagged"] = frame["mentions"].str.len() > 0

    def table(part: pd.DataFrame) -> dict:
        unsupported, supported = part[~part.supported], part[part.supported]
        return {"statements": len(part), "unsupported": len(unsupported), "flagged": int(part.flagged.sum()),
                "unsupported_flagged": int(unsupported.flagged.sum()), "supported_flagged": int(supported.flagged.sum()),
                "recall": float(unsupported.flagged.mean()) if len(unsupported) else None,
                "precision": float((~part[part.flagged].supported).mean()) if part.flagged.any() else None,
                "false_flag_rate": float(supported.flagged.mean()) if len(supported) else None}

    mention = {"all": table(frame), "claims": table(frame[~frame.action]), "actions": table(frame[frame.action]),
               **{f"claims_{c}": table(p[~p.action]) for c, p in frame.groupby("condition")}}
    kinds = pd.Series([m.split(":")[0] for ms in frame["mentions"] for m in ms]).value_counts().to_dict()
    unsupported_rows = frame[~frame.supported][["item_id", "condition", "claim_type", "claim_text", "mentions"]]

    # 2 Similarity
    config = load_retrieval_config()
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(config["embedding_model"], revision=config.get("embedding_model_revision"),
                                  local_files_only=bool(config.get("local_files_only", True)), device="cpu")
    lines = [[part.split(": ", 1)[1] if ": " in part else part for part in str(c).split(" || ")] if isinstance(c, str) else [""]
             for c in frame["cited_evidence_text"]]
    flat = sorted({line for group in lines for line in group})
    vectors = dict(zip(flat, encoder.encode(flat, normalize_embeddings=True, show_progress_bar=False)))
    statements = encoder.encode(list(frame["claim_text"].astype(str)), normalize_embeddings=True, show_progress_bar=False)
    frame["similarity"] = [max(float(vectors[line] @ s) for line in group) for group, s in zip(lines, statements)]
    similarity = {}
    for name, part in (("claims", frame[~frame.action]), ("actions", frame[frame.action]), ("all", frame)):
        if part.supported.nunique() == 2:
            similarity[name] = {"auc_low_similarity_means_unsupported": float(roc_auc_score(~part.supported, -part.similarity)),
                                "median_supported": float(part[part.supported].similarity.median()),
                                "median_unsupported": float(part[~part.supported].similarity.median())}

    # 3 Significance
    significance = {}
    for name, part in (("claims", frame[~frame.action]), ("actions", frame[frame.action])):
        counts = part.groupby("condition").supported.agg(["sum", "count"])
        grid = [[int(counts.loc[c, "count"] - counts.loc[c, "sum"]), int(counts.loc[c, "sum"])] for c in ("rag", "llm_only")]
        odds, p = fisher_exact(grid)
        significance[name] = {"rag_unsupported_supported": grid[0], "llm_only_unsupported_supported": grid[1], "odds_ratio": float(odds), "p_two_sided": float(p)}

    # 4 Time of verification on the saved answers
    techniques, _ = MitreRetriever._load_corpus()
    corpus_ids = {t["id"] for t in techniques}
    timing, reproduced, answer_flags = [], 0, []
    for condition in ("rag", "llm_only"):
        for line in (ANSWERS / f"generations_{condition}.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            card = [item["text"] for item in record["evidence"]["flow_evidence_card"]]
            candidates = [{"id": c["technique_id"], "name": c["name"], "tactics": c.get("tactics", []), "score": c["retrieval_score"],
                           "rank": c["rank"], "description": ""} for c in record["mitre_candidates"]]
            bundle = build_grounded_prompt_v2(title=f"Network flow {record['flow_id'] or ''}".strip(), category="network-flow",
                                              log_source="UNSW-NB15-compatible flow record", logs="\n".join(card),
                                              retrieved_techniques=candidates, allow_unretrieved_mappings=condition == "llm_only")
            reproduced += hashlib.sha256(bundle["prompt"].encode("utf-8")).hexdigest() == record["generation"]["prompt_sha256"]
            text = record["generation"]["response_text"]
            ids = corpus_ids if condition == "rag" else None
            seconds = []
            for _ in range(REPEATS):
                started = time.perf_counter()
                verdict = verify_grounded_response_v2(text, log_evidence=bundle["log_evidence"], retrieved_candidates=bundle["retrieved_candidates"],
                                                      local_corpus_ids=ids)
                seconds.append(time.perf_counter() - started)
            timing.append({"condition": condition, "median_seconds": float(np.median(seconds)), "status": verdict["status"],
                           "saved_status": record["generation"]["status"]})
            answer_flags.append(sum(f.startswith(("field_", "value_", "category_", "technique_")) for f in verdict["flags"]))
    times = pd.DataFrame(timing)
    summary = {"experiment": "support_check_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "rates_reproduced": now, "mention_check": mention, "mention_kinds": kinds,
               "unsupported_statements": unsupported_rows.assign(mentions=unsupported_rows["mentions"].map("; ".join)).to_dict(orient="records"),
               "similarity": similarity, "significance": significance,
               "verification_time": {"answers": len(times), "prompts_reproduced": int(reproduced),
                                     "same_status_as_saved": int((times.status == times.saved_status).sum()),
                                     "median_ms": 1000 * float(times.median_seconds.median()),
                                     "p95_ms": 1000 * float(times.median_seconds.quantile(0.95)),
                                     "max_ms": 1000 * float(times.median_seconds.max()),
                                     "answers_with_a_mention_flag": int(sum(f > 0 for f in answer_flags))}}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    frame[["item_id", "condition", "claim_type", "supported", "flagged", "similarity"]].assign(
        mentions=frame["mentions"].map("; ".join)).to_csv(OUT / "per_statement.csv", index=False)
    print(json.dumps({k: summary[k] for k in ("mention_check", "mention_kinds", "similarity", "significance", "verification_time")}, indent=1))
    for row in summary["unsupported_statements"]:
        print(row["item_id"], row["condition"], row["claim_type"], "|", row["mentions"] or "-", "|", row["claim_text"][:110])


if __name__ == "__main__":
    main()
