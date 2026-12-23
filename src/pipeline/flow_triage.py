"""Integrated TriageMind flow pipeline (synopsis section 33).

    flow record
      -> input validation (feature contract, finite numerics)
      -> calibrated classifier                                   P(c | x)   (v5: two forests and XGBoost, averaged, with balanced attack categories)
      -> P_A, C_A, E_X, I_P, T_I -> R(x) -> severity band        (section 14; risk config from the pipeline config)
      -> severity level learned from people's ratings            (v4; R(x) and its band stay in the report)
      -> evidence-preserving flow evidence card                 (section 16)
      -> ATT&CK retrieval (shared code; method from the config)  (section 19; v2: Sentence-BERT)
      -> ATT&CK identifier verification                         (section 21)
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

from src.ai.grounding_verifier_v2 import verify_grounded_response_v2
from src.ai.prompt_builder_v2 import build_grounded_prompt_v2
from src.model_file import file_sha256, load_recorded_model
from src.retrieval.mapping_confidence import MappingConfidenceEstimator, features_for
from src.risk.abstention import ABSTENTION_MESSAGE
from src.risk.flow_components import FlowRiskScorer, load_bounds, load_flow_risk_config
from src.risk.priority import success_signs
from src.risk.severity_model import CriticalRule, LearnedSeverity

PIPELINE_VERSION = "flow_triage_v6"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "flow_pipeline_v6.json"
# Pipeline v3 made the evidence cards and ATT&CK candidates that people rated and that Gemini answered. Scripts that use
# those ratings or answers load this file, so their results can be repeated.
STUDY_CONFIG = PROJECT_ROOT / "configs" / "flow_pipeline_v3.json"
EXCLUDED_COLUMNS = {"id", "label", "attack_cat"}
LARGEST_NUMBER = float(np.finfo(np.float32).max)  # the models store numbers as float32
# proto, service and state hold short codes in UNSW-NB15 (longest 11 characters, e.g. "tp++", "a/n", "ftp-data").
CATEGORY_VALUE_RE = re.compile(r"[A-Za-z0-9_.+/\-]{1,32}")

DECISION_RECOMMEND = "Recommendation"
DECISION_NO_ATTACK = "No attack indicated"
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
        self.category_only = frozenset(str(c) for c in self.config.get("confident_category_without_technique") or [])
        unknown = sorted(self.category_only - set(self.classes))
        if unknown or "Normal" in self.category_only:
            raise ValueError(f"confident_category_without_technique lists categories the classifier cannot use: {unknown or ['Normal']}")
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
        strict_evidence: bool = False,
    ) -> dict[str, Any]:
        """Triage one flow. ``generation_mode="llm_only_baseline"`` is for the generation
        study only: it needs a pipeline without a retriever and lets the model name ATT&CK
        techniques from its own knowledge (see prompt_builder_v2.LLM_ONLY_PROMPT_VERSION).
        ``strict_evidence`` adds the optional, not yet measured STRICT_EVIDENCE_RULES to the prompt."""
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
            raw = self.retriever.retrieve(query, top_k=self.top_k, method=self.retrieval_method)
            for item in raw:
                if self.retriever.verify_technique_id(item["id"]):
                    candidates.append(item)
                else:
                    rejected_ids.append(item["id"])
            retrieval_status = "OK" if candidates else "NO_CANDIDATES"
            timings["retrieval"] = time.perf_counter() - t
            if self.mapping_estimator is not None and candidates:
                t = time.perf_counter()
                mapping_features_used, top1_id = features_for(self.retriever, query, self.retrieval_method)
                if top1_id != candidates[0]["id"]:
                    raise RuntimeError("Mapping-confidence features do not describe the reported top-1 candidate.")
                mapping_confidence = self.mapping_estimator.confidence(mapping_features_used)
                timings["mapping_confidence"] = time.perf_counter() - t

        decision, reasons, selected = self._decide(predicted, classifier_confidence, candidates, mapping_confidence)

        recommendation = self._recommendation(decision, selected)
        generation = (self._generate(generator, card, candidates, flow_id,
                                     llm_only_baseline=generation_mode == "llm_only_baseline", strict_evidence=strict_evidence)
                      if generator is not None else None)
        timings["total"] = time.perf_counter() - started

        ranked_probabilities = [
            {"category": self.classes[int(i)], "probability": round(float(probabilities[int(i)]), 6)}
            for i in order[:3]
        ]
        return {
            "pipeline_version": self.pipeline_version,
            "flow_id": flow_id,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "attack_category": {
                "predicted": predicted,
                "probability": round(classifier_confidence, 6),
                "top3": ranked_probabilities,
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
    def _decide(self, predicted: str, classifier_confidence: float, candidates: list[dict], mapping_confidence: float | None):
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
            parts.append(f"Top verified ATT&CK candidate: {selected['technique_id']} {selected['name']} "
                         f"(mapping confidence {selected['mapping_confidence']:.3f}).")
        parts.append(f"Decision: {decision}.")
        return {"text": " ".join(parts), "type": "extractive template (no language model)",
                "note": "Every statement is copied from pipeline outputs; this is not RAG generation."}

    def _generate(self, generator: Callable[[str], str], card: list[str], candidates: list[dict], flow_id: str | None,
                  llm_only_baseline: bool = False, strict_evidence: bool = False) -> GenerationOutcome:
        bundle = build_grounded_prompt_v2(
            title=f"Network flow {flow_id or ''}".strip(),
            category="network-flow",
            log_source="UNSW-NB15-compatible flow record",
            logs="\n".join(card),
            retrieved_techniques=[{**c, "description": c.get("description", "")} for c in candidates],
            allow_unretrieved_mappings=llm_only_baseline,
            strict_evidence=strict_evidence,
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
        corpus_ids = set(self.retriever.technique_ids) if self.retriever is not None else None
        verdict = verify_grounded_response_v2(text, log_evidence=bundle["log_evidence"],
                                              retrieved_candidates=bundle["retrieved_candidates"], local_corpus_ids=corpus_ids)
        llm_conf = None
        if verdict.get("validated_response"):
            value = verdict["validated_response"].get("confidence_score")
            llm_conf = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
        return GenerationOutcome(verdict["status"], text, {k: v for k, v in verdict.items() if k != "validated_response"},
                                 llm_conf, latency, prompt_hash, version)
