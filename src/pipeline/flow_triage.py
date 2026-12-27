"""Integrated TriageMind flow pipeline (synopsis section 33).

    flow record
      -> input validation (feature contract, finite numerics)
      -> calibrated classifier                                   P(c | x)   (v5: two forests and XGBoost, averaged, with balanced attack categories)
      -> P_A, C_A, E_X, I_P, T_I -> R(x) -> severity band        (section 14; risk config from the pipeline config)
      -> severity level learned from people's ratings            (v4; R(x) and its band stay in the report)
      -> evidence-preserving flow evidence card                 (section 16)
      -> ATT&CK retrieval (shared code; method from the config)  (section 19; v2: Sentence-BERT)
      -> ATT&CK identifier verification                         (section 21)
      -> what people accepted for earlier alerts of the type    (v10; a second look at the ranking, not at Gemini's list)
      -> mapping confidence C(x) and abstention                 (section 22)
      -> optional evidence-grounded generation + verifier       (section 20/21; offline by default)
      -> analyst-facing report with trace                       (section 34)

The pipeline never calls an external API itself. Generation happens only when
the caller injects a ``generator`` callable (prompt -> JSON text); the
Streamlit app injects one only after the user approves that run.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from src.ai.citation_completion import complete_citations
from src.ai.grounding_verifier_v2 import decode_model_response, verify_grounded_response_v2
from src.ai.prompt_builder_v2 import build_grounded_prompt_v2
from src.ai.number_check import unknown_numbers
from src.ai.second_reader import second_reading
from src.ai.support_check import without_false_marks_on_guesses
from src.model_file import file_sha256, load_recorded_model
from src.pipeline.all_names import AllNames
from src.pipeline.category_list import load_limits, possible_categories
from src.retrieval.feedback_ranking import load as load_technique_feedback
from src.retrieval.feedback_ranking import may_recommend, rank as rank_by_ratings
from src.retrieval.mapping_confidence import MappingConfidenceEstimator, features_for
from src.risk.abstention import ABSTENTION_MESSAGE
from src.risk.flow_components import FlowRiskScorer, load_bounds, load_flow_risk_config
from src.risk.priority import success_signs
from src.risk.severity_model import CriticalRule, LearnedSeverity

PIPELINE_VERSION = "flow_triage_v12"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
NO_OWN_LIMIT = "own decisions: no limit keeps the errors low enough"
PORT_FIELDS = ("dsport", "dport", "dst_port", "id.resp_p")  # UNSW-NB15, common tools, Zeek
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "flow_pipeline_v12.json"
# Pipeline v3 made the evidence cards and ATT&CK candidates that people rated and that Gemini answered. Scripts that use
# those ratings or answers load this file, so their results can be repeated.
STUDY_CONFIG = PROJECT_ROOT / "configs" / "flow_pipeline_v3.json"
EXCLUDED_COLUMNS = {"id", "label", "attack_cat"}
LARGEST_NUMBER = float(np.finfo(np.float32).max)  # the models store numbers as float32
# proto, service and state hold short codes in UNSW-NB15 (longest 11 characters, e.g. "tp++", "a/n", "ftp-data").
CATEGORY_VALUE_RE = re.compile(r"[A-Za-z0-9_.+/\-]{1,32}")

DECISION_RECOMMEND = "Recommendation"
DECISION_NO_ATTACK = "No attack indicated"
OTHER_NETWORK = "the file does not look like the network that the classifier learned from, so its answer closes and recommends nothing here"
# Optional, off by default: a confident alert of a listed category whose technique is uncertain reports the category without a
# technique instead of going to review (setting "confident_category_without_technique"; results/review_reduction_v1).
DECISION_CATEGORY_ONLY = "Attack confirmed; technique not verified"


class FlowInputError(ValueError):
    """Raised when a flow record cannot be scored safely."""


def _plain(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def set_forest_threads(model: Any, threads: int, depth: int = 0) -> int:
    """Set ``n_jobs`` on every fitted forest inside ``model``; returns how many were set. Predictions do not change."""
    if depth > 8:
        return 0
    if hasattr(model, "set_threads"):  # BlendedFlowClassifier
        return model.set_threads(threads)
    changed = 0
    if hasattr(model, "estimators_") and hasattr(model, "n_jobs"):
        model.n_jobs = threads
        changed = 1
    for name in ("estimator", "calibrated_classifiers_", "steps"):
        child = getattr(model, name, None)
        for item in child if isinstance(child, list) else [] if child is None else [child]:
            changed += set_forest_threads(item[1] if isinstance(item, tuple) else item, threads, depth + 1)
    return changed


def destination_port(row: Mapping[str, Any]) -> int | None:
    """The destination port of a flow, if the record has it under one of the usual names."""
    for name in PORT_FIELDS:
        number = pd.to_numeric(row.get(name), errors="coerce") if name in row else None
        if number is not None and not isinstance(number, (list, tuple)) and pd.notna(number) and float(number).is_integer() and 0 <= number <= 65535:
            return int(number)
    return None


def load_pipeline_config(path: Path | None = None) -> dict[str, Any]:
    return json.loads(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8"))


def format_flow_evidence_card(
    row: Mapping[str, Any],
    feature_names: list[str],
    predicted_category: str | None = None,
    attack_probability: float | None = None,
) -> list[str]:
    """Value-preserving evidence lines (synopsis section 16). Classifier lines are optional (A2/A3 ablation)."""
    lines = ["Source: UNSW-NB15-compatible network-flow record"]
    if predicted_category is not None:
        lines.append(f"Predicted attack category: {predicted_category}")
    if attack_probability is not None:
        lines.append(f"Attack probability: {attack_probability:.4f}")
    for name in feature_names:
        if name in row:
            lines.append(f"{name}: {_plain(row[name])}")
    return lines


@dataclass
class GenerationOutcome:
    status: str
    response_text: str | None
    verifier: dict[str, Any] | None
    llm_self_reported_confidence: float | None
    latency_seconds: float | None
    prompt_sha256: str | None
    prompt_version: str | None = None
    error_detail: str | None = None
    citations_added: list[dict[str, Any]] | None = None  # by a rule, after the answer; without them the text is as the model wrote it


_SECRET_PATTERNS = (
    (re.compile(r"AIza[0-9A-Za-z_\-]{10,}"), "[redacted]"),
    (re.compile(r"(?i)\bbearer\s+\S+"), "Bearer [redacted]"),
    (re.compile(r"(?i)\b(key|api_key|token|access_token|authorization)(\s*[=:]\s*)(\S+)"), r"\1\2[redacted]"),
)


def safe_error_detail(error: BaseException, limit: int = 300) -> str:
    """Short, single-line error text for the report, with anything that looks like a credential removed."""
    text = " ".join(f"{type(error).__name__}: {error}".split())
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text[:limit]


GENERATION_MODES = ("rag", "llm_only_baseline")


class FlowTriagePipeline:
    """Load all artifacts once; call :meth:`triage` per flow."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        retriever: Any | None = None,
        classifier: Any | None = None,
        model_metadata: dict[str, Any] | None = None,
        risk_scorer: FlowRiskScorer | None = None,
        mapping_estimator: MappingConfidenceEstimator | None = None,
        mitigation_index: dict[str, list[dict[str, str]]] | None = None,
        severity_model: LearnedSeverity | None = None,
    ):
        self.config = config if config is not None else load_pipeline_config()
        paths = {k: PROJECT_ROOT / v for k, v in self.config["artifacts"].items()}
        if classifier is None:
            model_metadata = json.loads(paths["classifier_metadata"].read_text(encoding="utf-8"))
            classifier = load_recorded_model(paths["calibrated_classifier"], model_metadata)
            if self.config.get("classifier_threads"):
                set_forest_threads(classifier, int(self.config["classifier_threads"]))
        self.classifier = classifier
        self.model_metadata = model_metadata or {}
        self.feature_names = list(self.model_metadata.get("feature_columns") or getattr(classifier, "feature_names_in_", []))
        if not self.feature_names:
            raise ValueError("Classifier feature contract is unavailable.")
        self.classes = [str(c) for c in self.model_metadata.get("classes") or list(classifier.classes_)]
        self.tau_classifier = float(self.model_metadata.get("abstention_threshold", self.config.get("fallback_classifier_threshold", 1.0)))
        self.categorical = set(self.model_metadata.get("categorical_columns", ["proto", "service", "state"]))
        self.risk_scorer = risk_scorer or FlowRiskScorer(load_bounds(paths["component_bounds"]), load_flow_risk_config(paths["risk_config"]))
        level = self.risk_scorer.config.get("severity_level")
        self.severity_model = severity_model or (LearnedSeverity.load(PROJECT_ROOT / level["model_dir"]) if level else None)
        self.severity_status = (level or {}).get("validation_status", "Not validated")
        rule_dir = (level or {}).get("critical_rule_dir")
        self.critical_rule = CriticalRule.load(PROJECT_ROOT / rule_dir) if rule_dir else None  # None: R(x) cut-off, as in v5
        self.pipeline_version = str(self.config.get("pipeline_version", PIPELINE_VERSION))
        self.entailment_check: Any = None  # loaded with the first Gemini answer; False if the model is not on this computer
        self.category_only = frozenset(str(c) for c in self.config.get("confident_category_without_technique") or [])
        unknown = sorted(self.category_only - set(self.classes))
        if unknown or "Normal" in self.category_only:
            raise ValueError(f"confident_category_without_technique lists categories the classifier cannot use: {unknown or ['Normal']}")
        self.category_limits = load_limits(paths["category_limits"], self.classes) if "category_limits" in paths else None  # since v7
        names = self.config.get("all_names")  # since v11; optional, without the model the short list stays
        self.all_names = AllNames.load(PROJECT_ROOT / names) if names else None
        self.retriever = retriever
        self.retrieval_method = self.config.get("retrieval_method")
        if retriever is not None and self.retrieval_method is None:
            self.retrieval_method = (getattr(retriever, "config", None) or {}).get("default_method", "hybrid")
        self.mapping_estimator = mapping_estimator
        estimator_method = getattr(mapping_estimator, "retrieval_method", None)
        if mapping_estimator is not None and retriever is not None and estimator_method not in (None, self.retrieval_method):
            raise ValueError(f"The mapping-confidence estimator describes {estimator_method} rankings, "
                             f"but the pipeline ranks with {self.retrieval_method}.")
        if mitigation_index is None:
            from src.triage.attack_mitigations import load_mitigation_index

            mitigation_index = load_mitigation_index()
        self.mitigation_index = mitigation_index
        self.top_k = int(self.config.get("top_k", 5))
        self.more_candidates = int(self.config.get("more_candidates", 0))  # since v8: shown to the analyst only
        accepted = self.config.get("accepted_techniques")  # also for the analyst only: what reviewers accepted for alerts of the same type
        self.accepted_before = json.loads((PROJECT_ROOT / accepted).read_text(encoding="utf-8"))["categories"] if accepted else {}
        feedback = self.config.get("technique_feedback")  # since v10: what people accepted for earlier alerts moves a technique up or down
        self.technique_feedback = load_technique_feedback(PROJECT_ROOT / feedback) if feedback else None
        self.artifact_hashes = {k: file_sha256(p) for k, p in paths.items() if p.exists()}

    # ------------------------------------------------------------------
    @classmethod
    def from_defaults(cls, load_retriever: bool = True, config_path: Path | None = None, retriever: Any = None) -> "FlowTriagePipeline":
        """``retriever``: an already loaded MitreRetriever to share; otherwise one is loaded when needed."""
        config = load_pipeline_config(config_path)
        estimator = None
        if load_retriever:
            from src.triage.mitre_retrieval import MitreRetriever

            retriever = retriever or MitreRetriever()
            directory = config.get("mapping_confidence_dir")
            estimator = MappingConfidenceEstimator(PROJECT_ROOT / directory if directory else None)
        return cls(config=config, retriever=retriever, mapping_estimator=estimator)

    # ------------------------------------------------------------------
    def validate_row(self, row: Mapping[str, Any]) -> pd.DataFrame:
        if isinstance(row, pd.Series):
            row = row.to_dict()
        if not isinstance(row, Mapping):
            raise FlowInputError("A flow record must be a mapping or pandas Series.")
        missing = [name for name in self.feature_names if name not in row]
        if missing:
            raise FlowInputError(f"Flow is missing {len(missing)} required feature(s): {', '.join(missing[:8])}")
        values = {}
        for name in self.feature_names:
            value = row[name]
            if name in self.categorical:
                if value is None or (isinstance(value, float) and math.isnan(value)) or not str(value).strip():
                    raise FlowInputError(f"Categorical feature {name} is empty.")
                text = str(value).strip()
                if not CATEGORY_VALUE_RE.fullmatch(text):  # short codes only: free text here would reach the LLM's prompt
                    raise FlowInputError(f"Categorical feature {name} must be a short code such as tcp, http or FIN "
                                         f"(letters, digits and _ . + / - only, at most 32).")
                values[name] = text if name == "state" else text.lower()  # the dataset writes "tcp", some tools write "TCP"
            else:
                try:
                    if not isinstance(value, (str, int, float, np.number, np.bool_)):  # float(b"1") works, the scoring then fails
                        raise TypeError("not a number")
                    if isinstance(value, str):  # one bad cell makes pandas read a whole CSV column as text
                        value = pd.to_numeric(value.strip())
                    number = float(value)
                except (TypeError, ValueError) as error:
                    raise FlowInputError(f"Feature {name} is not numeric: {value!r}") from error
                if not math.isfinite(number):
                    raise FlowInputError(f"Feature {name} must be finite.")
                if number > LARGEST_NUMBER:
                    raise FlowInputError(f"Feature {name} is too large.")
                if number < 0:
                    raise FlowInputError(f"Feature {name} must be non-negative in UNSW-NB15 flows.")
                values[name] = value
        return pd.DataFrame([values], columns=self.feature_names)

    @staticmethod
    def input_fingerprint(frame: pd.DataFrame) -> str:
        payload = json.dumps({k: _plain(v) for k, v in frame.iloc[0].items()}, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------
    def triage(
        self,
        row: Mapping[str, Any],
        flow_id: str | None = None,
        generator: Callable[[str], str] | None = None,
        include_classifier_in_query: bool = True,
        generation_mode: str = "rag",
        strict_evidence: bool | None = None,
        reasoned_actions: bool | None = None,
        other_network: bool = False,
        own_limit: float | None = None,
    ) -> dict[str, Any]:
        """Triage one flow. ``generation_mode="llm_only_baseline"`` is for the generation
        study only: it needs a pipeline without a retriever and lets the model name ATT&CK
        techniques from its own knowledge (see prompt_builder_v2.LLM_ONLY_PROMPT_VERSION).
        ``strict_evidence`` adds STRICT_EVIDENCE_RULES to the prompt (judged in results/human_study_v1/grounding_strict_v1);
        ``reasoned_actions`` adds REASONED_ACTION_RULES after them (judged in results/human_study_v1/grounding_actions_v1). None:
        as the settings of the pipeline say. Both are used since v9; earlier pipelines name neither and use neither.
        ``other_network``: the network check warned about the file of this flow (src/pipeline/network_check.py). Then the flow always goes to a
        person: without this the classifier would have closed 99.9% of the attacks of a network it never saw (results/genis_v1).
        ``own_limit``: the limit from the organisation's own decisions (src/pipeline/own_limit.py). It can send more alerts to a person, never fewer."""
        if strict_evidence is None:
            strict_evidence = bool(self.config.get("strict_evidence"))
        if reasoned_actions is None:  # these rules exist only for the prompt with retrieved techniques, after the strict rules
            reasoned_actions = bool(self.config.get("reasoned_actions")) and strict_evidence and generation_mode == "rag"
        if generation_mode not in GENERATION_MODES:
            raise ValueError(f"generation_mode must be one of {GENERATION_MODES}")
        if generation_mode == "llm_only_baseline" and self.retriever is not None:
            raise ValueError("The LLM-only baseline must run without a retriever.")
        timings: dict[str, float] = {}
        started = time.perf_counter()
        frame = self.validate_row(row)
        features = frame.iloc[0].to_dict()
        timings["validation"] = time.perf_counter() - started

        t = time.perf_counter()
        probabilities = self.classifier.predict_proba(frame)[0]
        class_probabilities = {c: float(p) for c, p in zip(self.classes, probabilities)}
        order = np.argsort(probabilities)[::-1]
        predicted = self.classes[int(order[0])]
        classifier_confidence = float(probabilities[order[0]])
        timings["classification"] = time.perf_counter() - t

        t = time.perf_counter()
        risk = self.risk_scorer.assess(features, class_probabilities)
        severity = risk.as_dict()
        if self.severity_model is not None:
            severity |= {"formula_severity": risk.severity, "validation_status": self.severity_status,
                         **self.severity_model.assess(features, class_probabilities, risk.components, risk.score, risk.thresholds[2],
                                                     critical_rule=self.critical_rule)}
        severity["success_signs"] = success_signs(features)  # shown to the analyst; signs, not proof (point 18)
        timings["risk"] = time.perf_counter() - t

        card = format_flow_evidence_card(
            features, self.feature_names,
            predicted_category=predicted if include_classifier_in_query else None,
            attack_probability=risk.components["P_A"] if include_classifier_in_query else None,
        )

        candidates: list[dict[str, Any]] = []
        more: list[dict[str, Any]] = []
        rejected_ids: list[str] = []
        mapping_confidence = None
        mapping_features_used = None
        retrieval_status = "NOT_RUN_NO_RETRIEVER"
        if self.retriever is not None:
            t = time.perf_counter()
            query = "\n".join(card)
            forget = getattr(self.retriever, "forget_last_query", None)
            if forget is not None:  # each call measures and computes its own retrieval
                forget()
            raw = self.retriever.retrieve(query, top_k=self.top_k + self.more_candidates, method=self.retrieval_method)
            for position, item in enumerate(raw):
                if not self.retriever.verify_technique_id(item["id"]):
                    rejected_ids.append(item["id"])
                elif position < self.top_k:  # only these reach the decision and the language model
                    candidates.append(item)
                else:
                    more.append(item)
            retrieval_status = "OK" if candidates else "NO_CANDIDATES"
            timings["retrieval"] = time.perf_counter() - t
            if self.mapping_estimator is not None and candidates:
                t = time.perf_counter()
                mapping_features_used, top1_id = features_for(self.retriever, query, self.retrieval_method)
                if top1_id != candidates[0]["id"]:
                    raise RuntimeError("Mapping-confidence features do not describe the reported top-1 candidate.")
                mapping_confidence = self.mapping_estimator.confidence(mapping_features_used)
                timings["mapping_confidence"] = time.perf_counter() - t

        ranking = self._ranking_with_ratings(predicted, candidates + more) if candidates else []
        decision, reasons, selected = self._decide(predicted, classifier_confidence, candidates, mapping_confidence, ranking)
        if other_network and decision != ABSTENTION_MESSAGE:
            decision, reasons, selected = ABSTENTION_MESSAGE, [OTHER_NETWORK], None
        if own_limit is not None and classifier_confidence < own_limit and decision != ABSTENTION_MESSAGE:
            decision, selected = ABSTENTION_MESSAGE, None
            reasons = [NO_OWN_LIMIT if own_limit > 1 else f"classifier confidence {classifier_confidence:.3f} < own limit {own_limit:.3f}"]

        recommendation = self._recommendation(decision, selected)
        generation = (self._generate(generator, card, candidates, flow_id,
                                     llm_only_baseline=generation_mode == "llm_only_baseline", strict_evidence=strict_evidence,
                                     reasoned_actions=reasoned_actions)
                      if generator is not None else None)
        timings["total"] = time.perf_counter() - started

        ranked_probabilities = [
            {"category": self.classes[int(i)], "probability": round(float(probabilities[int(i)]), 6)}
            for i in order[:3]
        ]
        possible = ({} if getattr(self, "category_limits", None) is None  # tests may pass a minimal stand-in
                    else {"possible": possible_categories(class_probabilities, self.category_limits)})
        if getattr(self, "all_names", None) is not None and predicted != "Normal":
            port = destination_port(row) if self.all_names.uses_port else None  # since v12: a flow recorder knows it, the official files leave it out
            possible = {"possible": self.all_names.names(frame, predicted, class_probabilities, port), "possible_from": "all names", "destination_port_used": port}
        return {
            "pipeline_version": self.pipeline_version,
            "flow_id": flow_id,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "attack_category": {
                "predicted": predicted,
                "probability": round(classifier_confidence, 6),
                "top3": ranked_probabilities,
                **possible,
                "probability_source": self.config.get("classifier_description", "isotonic-calibrated Random Forest (validation-fold calibration)"),
            },
            "severity": severity,
            "supporting_features": self._supporting_features(risk),
            "mitre_candidates": [
                {"rank": c["rank"], "technique_id": c["id"], "name": c["name"], "tactics": c.get("tactics", []),
                 "retrieval_score": c["score"], "retrieval_method": c["retrieval_method"], "alpha": c.get("alpha"),
                 "reference_url": c.get("reference_url", ""), "evidence_ref": f"ATTACK-CAND-{c['rank']:03d}"}
                for c in candidates
            ],
            "more_candidates": [{"rank": c["rank"], "technique_id": c["id"], "name": c["name"], "tactics": c.get("tactics", []),
                                 "retrieval_score": c["score"], "reference_url": c.get("reference_url", "")} for c in more],
            "accepted_before": getattr(self, "accepted_before", {}).get(predicted),
            **({"technique_ranking": ranking[: self.top_k]} if ranking else {}),
            "rejected_technique_ids": rejected_ids,
            "selected_technique": selected,
            "evidence": {"flow_evidence_card": [{"ref": f"LOG-L{i:06d}", "text": line} for i, line in enumerate(card, start=1)],
                         "retrieval_status": retrieval_status},
            "recommendation": recommendation,
            "confidence": {
                "classifier_confidence": round(classifier_confidence, 6),
                "classifier_threshold": self.tau_classifier,
                "classifier_threshold_source": self.config.get("classifier_threshold_source", "validation fold (v2 protocol, coverage >= 0.80)"),
                "mapping_confidence": None if mapping_confidence is None else round(mapping_confidence, 6),
                "mapping_threshold": None if self.mapping_estimator is None else self.mapping_estimator.tau_map,
                "mapping_confidence_status": None if self.mapping_estimator is None else self.mapping_estimator.metadata.get("status"),
                "llm_self_reported_confidence": None if generation is None else generation.llm_self_reported_confidence,
                "llm_confidence_used_for_decision": False,
            },
            "decision": {"outcome": decision, "reasons": reasons},
            "generation": None if generation is None else generation.__dict__,
            "explanation": self._extractive_explanation(predicted, classifier_confidence, severity, selected, decision),
            "trace": {
                "input_sha256": self.input_fingerprint(frame),
                "artifact_sha256": self.artifact_hashes,
                "retrieval_config": None if self.retriever is None else {
                    "method": self.retrieval_method,
                    **{k: self.retriever.config.get(k) for k in ("hybrid_alpha", "bm25_k1", "bm25_b", "embedding_model_revision")}},
                "corpus_version": getattr(self.retriever, "corpus_version", None),
                "classifier_line_in_query": include_classifier_in_query,
                "timings_seconds": {k: round(v, 6) for k, v in timings.items()},
            },
        }

    # ------------------------------------------------------------------
    def _ranking_with_ratings(self, predicted: str, listed: list[dict]) -> list[dict[str, Any]]:
        """The search's techniques and those that people accepted for this attack type, best chance first (since v10; otherwise empty)."""
        feedback = getattr(self, "technique_feedback", None)  # tests may pass a minimal stand-in
        if feedback is None or predicted == "Normal":
            return []
        known = {t["id"]: t for t in [*getattr(self.retriever, "techniques", []), *listed]}
        rows = [r for r in rank_by_ratings(feedback, predicted, [c["id"] for c in listed]) if self.retriever.verify_technique_id(r["technique_id"]) and r["technique_id"] in known]
        return [{"rank": i, **r, "chance": round(r["chance"], 6), "name": known[r["technique_id"]]["name"], "tactics": known[r["technique_id"]].get("tactics", []),
                 "reference_url": known[r["technique_id"]].get("reference_url", "")} for i, r in enumerate(rows, start=1)]

    def _decide(self, predicted: str, classifier_confidence: float, candidates: list[dict], mapping_confidence: float | None,
                ranking: list[dict] | None = None):
        reasons: list[str] = []
        if not math.isfinite(classifier_confidence):
            return ABSTENTION_MESSAGE, ["classifier confidence missing or invalid"], None
        if classifier_confidence < self.tau_classifier:
            reasons.append(f"classifier confidence {classifier_confidence:.3f} < validated threshold {self.tau_classifier:.3f}")
            return ABSTENTION_MESSAGE, reasons, None
        if predicted == "Normal":
            return DECISION_NO_ATTACK, [f"classifier predicts Normal with confidence {classifier_confidence:.3f} >= {self.tau_classifier:.3f}"], None

        def technique_uncertain(reason: str):
            if predicted in getattr(self, "category_only", ()):  # tests may pass a minimal stand-in
                return DECISION_CATEGORY_ONLY, [f"classifier {classifier_confidence:.3f} >= {self.tau_classifier:.3f}", reason,
                                                f"setting: confident {predicted} alerts are reported without a technique"], None
            return ABSTENTION_MESSAGE, [reason], None

        if not candidates:
            return technique_uncertain("no verified ATT&CK candidate was retrieved")
        if ranking:
            return self._decide_with_ratings(predicted, classifier_confidence, candidates, mapping_confidence, ranking[0], technique_uncertain)
        if mapping_confidence is None or not math.isfinite(mapping_confidence):
            return technique_uncertain("mapping confidence unavailable (missing confidence is never treated as high)")
        tau_map = self.mapping_estimator.tau_map
        if mapping_confidence < tau_map:
            return technique_uncertain(f"mapping confidence {mapping_confidence:.3f} < threshold {tau_map:.3f}")
        top = candidates[0]
        selected = {"technique_id": top["id"], "name": top["name"], "evidence_ref": "ATTACK-CAND-001",
                    "mapping_confidence": round(mapping_confidence, 6)}
        return DECISION_RECOMMEND, [f"classifier {classifier_confidence:.3f} >= {self.tau_classifier:.3f}",
                                    f"mapping {mapping_confidence:.3f} >= {tau_map:.3f}", "technique ID verified in local corpus"], selected

    def _decide_with_ratings(self, predicted: str, classifier_confidence: float, candidates: list[dict], mapping_confidence: float | None,
                             top: dict, technique_uncertain: Callable[[str], tuple]):
        """Since v10: recommend what people accepted often enough for this attack type, or what C(x) supports and the ratings also put first."""
        least, tau_map = float(self.technique_feedback["least_chance"]), getattr(self.mapping_estimator, "tau_map", None)
        passes = mapping_confidence is not None and math.isfinite(mapping_confidence) and tau_map is not None and mapping_confidence >= tau_map
        known = predicted in self.technique_feedback["techniques"]  # was any alert of this type ever rated?
        why = may_recommend(top, candidates[0]["id"], passes, least, known)
        ratings = f"accepted for {top['accepted']} of {top['rated']} rated {predicted} alerts" if top["rated"] else f"not rated yet for {predicted} alerts"
        if not known:
            return technique_uncertain(f"nobody has rated a technique for {predicted} alerts yet")
        if why is None:
            shown = "unavailable (missing confidence is never treated as high)" if mapping_confidence is None or tau_map is None else f"{mapping_confidence:.3f}, threshold {tau_map:.3f}"
            return technique_uncertain(f"{top['technique_id']} was {ratings}: chance {top['chance']:.3f} < {least:.3f}; mapping confidence {shown}")
        listed = next((c["rank"] for c in candidates if c["id"] == top["technique_id"]), None)
        selected = {"technique_id": top["technique_id"], "name": top["name"], "chosen_by": why, "chance": top["chance"], "accepted": top["accepted"], "rated": top["rated"],
                    "evidence_ref": f"ATTACK-CAND-{listed:03d}" if listed else f"ATTACK-CORPUS-{top['technique_id']}",
                    "mapping_confidence": None if mapping_confidence is None else round(mapping_confidence, 6)}
        reason = (f"{top['technique_id']} was {ratings}: chance {top['chance']:.3f} >= {least:.3f}" if why == "ratings"
                  else f"mapping {mapping_confidence:.3f} >= {tau_map:.3f}")
        return DECISION_RECOMMEND, [f"classifier {classifier_confidence:.3f} >= {self.tau_classifier:.3f}", reason, "technique ID verified in local corpus"], selected

    def _recommendation(self, decision: str, selected: dict | None) -> dict[str, Any]:
        if decision == ABSTENTION_MESSAGE:
            return {"text": ABSTENTION_MESSAGE, "actions": [], "source": "abstention policy"}
        if decision == DECISION_NO_ATTACK:
            return {"text": "No action recommended by the model; retain the record for routine monitoring.", "actions": [],
                    "source": "classifier output (Normal)"}
        if decision == DECISION_CATEGORY_ONLY:
            return {"text": "The classifier is confident of the attack category, but no ATT&CK technique passed the mapping check, "
                            "so none is proposed. Handle the alert as an attack of this category; actions require analyst approval.",
                    "actions": [], "source": "classifier output (setting: confident_category_without_technique)"}
        mitigations = self.mitigation_index.get(selected["technique_id"], [])
        return {
            "text": f"Review ATT&CK mitigations linked to {selected['technique_id']} ({selected['name']}). Actions require analyst approval.",
            "actions": [{"mitigation_id": m["mitigation_id"], "name": m["name"], "evidence_ref": f"ATTACK-MITIGATION-{m['mitigation_id']}",
                         "supported_by": f"MITRE ATT&CK 'mitigates' relationship to {selected['technique_id']}"} for m in mitigations],
            "source": "MITRE ATT&CK course-of-action objects (local corpus)",
            "note": "No mitigation is linked in the corpus." if not mitigations else None,
        }

    @staticmethod
    def _supporting_features(risk) -> list[dict[str, Any]]:
        items = []
        for component, evidence in risk.feature_evidence.items():
            for item in evidence:
                if item["normalised"] > 0:
                    items.append({"component": component, **item})
        return sorted(items, key=lambda x: -x["normalised"])[:8]

    @staticmethod
    def _extractive_explanation(predicted, confidence, severity, selected, decision) -> dict[str, Any]:
        parts = [f"The calibrated classifier assigns '{predicted}' with probability {confidence:.3f}.",
                 f"{'' if 'formula_severity' in severity else 'Provisional risk score '}R(x) = {severity['risk_score']:.3f} "
                 f"({severity.get('formula_severity', severity['severity'])}); components: "
                 + ", ".join(f"{k}={v:.2f}" for k, v in severity["components"].items()) + "."]
        if "level_probabilities" in severity:
            chance = severity["level_probabilities"].get(severity["severity"], severity["level_probabilities"]["High"])
            parts.insert(1, f"Severity {severity['severity']}: the model trained on people's ratings gives this level {chance:.0%}.")
        if selected:
            if selected.get("chosen_by") == "ratings":
                parts.append(f"Recommended ATT&CK technique: {selected['technique_id']} {selected['name']}, which people accepted for {selected['accepted']} of "
                             f"{selected['rated']} rated {predicted} alerts.")
            else:
                parts.append(f"Top verified ATT&CK candidate: {selected['technique_id']} {selected['name']} "
                             f"(mapping confidence {selected['mapping_confidence']:.3f}).")
        parts.append(f"Decision: {decision}.")
        return {"text": " ".join(parts), "type": "extractive template (no language model)",
                "note": "Every statement is copied from pipeline outputs; this is not RAG generation."}

    def _generate(self, generator: Callable[[str], str], card: list[str], candidates: list[dict], flow_id: str | None,
                  llm_only_baseline: bool = False, strict_evidence: bool = False, reasoned_actions: bool = False) -> GenerationOutcome:
        bundle = build_grounded_prompt_v2(
            title=f"Network flow {flow_id or ''}".strip(),
            category="network-flow",
            log_source="UNSW-NB15-compatible flow record",
            logs="\n".join(card),
            retrieved_techniques=[{**c, "description": c.get("description", "")} for c in candidates],
            allow_unretrieved_mappings=llm_only_baseline,
            strict_evidence=strict_evidence,
            reasoned_actions=reasoned_actions,
        )
        version = bundle["prompt_version"]
        prompt_hash = hashlib.sha256(bundle["prompt"].encode("utf-8")).hexdigest()
        t = time.perf_counter()
        try:
            text = generator(bundle["prompt"])
        except Exception as error:  # generation failure must not break triage
            return GenerationOutcome(f"GENERATION_FAILED:{type(error).__name__}", None, None, None, time.perf_counter() - t,
                                     prompt_hash, version, safe_error_detail(error))
        latency = time.perf_counter() - t
        added = None
        if self.config.get("complete_citations"):  # since v8; adds evidence lines that a statement names, never changes its words
            text, added = self._completed(text, bundle["log_evidence"])
        corpus_ids = set(self.retriever.technique_ids) if self.retriever is not None else None
        try:
            verdict = verify_grounded_response_v2(text, log_evidence=bundle["log_evidence"],
                                                  retrieved_candidates=bundle["retrieved_candidates"], local_corpus_ids=corpus_ids)
        except Exception as error:  # an answer that breaks the check is never shown as checked
            verdict = {"status": "REJECTED", "issues": [f"verifier_error:{type(error).__name__}"], "flags": [],
                       "semantic_entailment_verified": False, "user_facing_accepted": False}
        if self.config.get("refuse_unknown_numbers") and corpus_ids and verdict["status"] != "REJECTED":  # since v12: also inside the sentences
            invented = unknown_numbers(decode_model_response(text), corpus_ids, "\n".join(str(line["text"]) for line in bundle["log_evidence"]))
            if invented:
                verdict = {**verdict, "status": "REJECTED", "issues": [*verdict["issues"], *invented], "validated_response": None}
        if self.config.get("entailment_check") and verdict["status"] != "REJECTED":
            verdict = {**verdict, **self._entailment_marks(text, bundle["log_evidence"], verdict.get("flags") or [])}
        if self.config.get("second_reader") and verdict["status"] != "REJECTED":  # since v11: one more request
            verdict = {**verdict, **self._second_reading(generator, text, bundle["log_evidence"], verdict.get("flags") or [])}
        llm_conf = None
        if verdict.get("validated_response"):
            value = verdict["validated_response"].get("confidence_score")
            llm_conf = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
        return GenerationOutcome(verdict["status"], text, {k: v for k, v in verdict.items() if k != "validated_response"},
                                 llm_conf, latency, prompt_hash, version, citations_added=added)

    def _entailment_marks(self, text: str, log_evidence: list[dict[str, Any]], flags: list[str]) -> dict[str, Any]:
        """Marks for claims that their cited lines hardly entail (since v8). Advisory: the status of the answer never changes."""
        try:
            if self.entailment_check is None:
                from src.ai.entailment_check import EntailmentCheck
                self.entailment_check = EntailmentCheck.load(self.config["entailment_check"]) or False
            if self.entailment_check is False:
                return {"entailment_check": "MODEL_NOT_ON_THIS_COMPUTER"}
            found = self.entailment_check.flags(decode_model_response(text) or {}, {item["ref"]: item["text"] for item in log_evidence})
            return {"entailment_check": "DONE", "flags": [*flags, *found]}
        except Exception as error:  # noqa: BLE001 - an advisory check must not break triage
            return {"entailment_check": f"FAILED:{type(error).__name__}"}

    def _second_reading(self, generator: Callable[[str], str], text: str, log_evidence: list[dict[str, Any]], flags: list[str]) -> dict[str, Any]:
        """Marks for statements that a second request finds unsupported by their lines (since v11). Advisory, like the other marks."""
        try:
            answer, evidence = decode_model_response(text) or {}, {item["ref"]: item["text"] for item in log_evidence}
            state, found = second_reading(generator, answer, evidence)
            marks = [*flags, *found]
            if state == "DONE" and self.config.get("clear_category_guesses"):  # since v12; only after a second reading
                marks = without_false_marks_on_guesses(answer, evidence, marks)
            return {"second_reader": state, "flags": marks}
        except Exception as error:  # noqa: BLE001 - an advisory check must not break triage
            return {"second_reader": f"FAILED:{type(error).__name__}"}

    @staticmethod
    def _completed(text: str, log_evidence: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        """The answer with its citations completed, and what was added. An answer that cannot be read stays as it is."""
        answer = decode_model_response(text)
        if answer is None:
            return text, []
        try:
            completed, added = complete_citations(answer, {item["ref"]: item["text"] for item in log_evidence})
        except Exception:  # noqa: BLE001 - the verifier judges the original answer
            return text, []
        return (json.dumps(completed, ensure_ascii=False), added) if added else (text, [])
