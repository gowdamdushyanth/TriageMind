"""Offline-only integration and synthetic grounding checks for TriageMind.

This runner never imports gemini_client (which calls load_dotenv at import),
never constructs the Google SDK client, and never sends network/API requests.
It extracts the application's analyze_logs method from its syntax tree and
supplies local retrieval plus an explicitly mocked models.generate_content.
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ai.gemini_response import generate_with_bounded_retry, parse_and_validate_response  # noqa: E402
from src.risk.abstention import check_abstention  # noqa: E402
from src.triage.mitre_enrichment import MitreEnrichment  # noqa: E402
from src.triage.mitre_retrieval import MitreRetriever  # noqa: E402
from src.triage.models import TriageReport  # noqa: E402
from src.triage.parser import LogTriageParser  # noqa: E402

GEMINI_DIR = ROOT / "results/gemini_offline_v3"
GROUNDING_DIR = ROOT / "results/grounding_abstention_v3"
CLIENT_SOURCE = ROOT / "src/ai/gemini_client.py"
LOGS = "powershell.exe -NoProfile -Command Get-ChildItem"
TITLE = "Suspicious PowerShell command"
CATEGORY = "command execution"
LOG_SOURCE = "synthetic Windows event text"


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_analyze_logs_without_import_side_effects():
    """Compile only the method body; do not execute module imports or dotenv."""
    tree = ast.parse(CLIENT_SOURCE.read_text(encoding="utf-8"))
    target_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "GeminiTriageClient"
    )
    method_node = next(
        node for node in target_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "analyze_logs"
    )
    module = ast.Module(body=[method_node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "__file__": str(CLIENT_SOURCE),
        "datetime": datetime,
        "timezone": timezone,
        "hashlib": hashlib,
        "Path": Path,
        "uuid": uuid,
        "time": time,
        "generate_with_bounded_retry": generate_with_bounded_retry,
        "parse_and_validate_response": parse_and_validate_response,
        "LogTriageParser": LogTriageParser,
        "TriageReport": TriageReport,
        "MitreEnrichment": MitreEnrichment,
        "archive_generation_trace": lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Generation trace must remain disabled in this fixture run")
        ),
    }
    exec(compile(module, str(CLIENT_SOURCE), "exec"), namespace)
    return namespace["analyze_logs"]


class LocalKeywordRetriever:
    """Actual MitreRetriever methods over the local ATT&CK corpus, no encoder."""

    def __init__(self, *, empty: bool = False):
        techniques, self.corpus_version = MitreRetriever._load_corpus()
        self._retriever = MitreRetriever.__new__(MitreRetriever)
        self._retriever.techniques = [] if empty else techniques
        self._retriever.corpus_version = self.corpus_version
        self._retriever.technique_ids = {item["id"]: item for item in techniques}
        self.empty = empty

    def retrieve(self, **kwargs):
        if self.empty:
            # Preserve the application's empty-result condition explicitly.
            if not kwargs.get("query", "").strip():
                raise ValueError("empty query")
            return []
        return self._retriever.retrieve(**kwargs)

    def verify_technique_id(self, technique_id: str) -> bool:
        return self._retriever.verify_technique_id(technique_id)


class MockModels:
    def __init__(self, response_text: str = "", *, failures: list[Exception] | None = None):
        self.response_text = response_text
        self.failures = list(failures or [])
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.failures:
            raise self.failures.pop(0)
        return SimpleNamespace(text=self.response_text)


class StatusError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"mock API status {status_code}")
        self.status_code = status_code


def valid_payload(technique: dict | None = None, *, confidence: float = 0.82) -> dict:
    mappings = []
    if technique:
        mappings = [{
            "technique_id": technique["id"],
            "technique_name": technique["name"],
            "evidence": "powershell.exe -NoProfile -Command Get-ChildItem",
            "confidence": confidence,
        }]
    return {
        "severity": "Medium",
        "confidence_score": 0.76,
        "summary": "A PowerShell command appears in the supplied synthetic log.",
        "observed_evidence": ["powershell.exe -NoProfile -Command Get-ChildItem"],
        "ai_hypotheses": [],
        "mitre_mappings": mappings,
        "recommended_actions": ["Review the originating process and event context."],
        "limitations": ["Synthetic fixture; no compromise outcome is established."],
    }


def response_text(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


def make_service(retriever: LocalKeywordRetriever, models: MockModels):
    service = SimpleNamespace(
        model="MOCK_ONLY_NO_LIVE_MODEL",
        client=SimpleNamespace(models=models),
        mitre_retriever=retriever,
    )
    service.analyze_logs = MethodType(load_analyze_logs_without_import_side_effects(), service)
    return service


def assert_rejected(service, expectation: str) -> dict:
    try:
        service.analyze_logs(TITLE, CATEGORY, LOG_SOURCE, LOGS, retrieval_method="keyword")
    except (TypeError, ValueError) as error:
        return {"expectation": expectation, "observed": "REJECTED", "detail": str(error)}
    raise AssertionError(f"Expected rejection did not happen: {expectation}")


def main() -> None:
    for folder in (GEMINI_DIR, GROUNDING_DIR):
        if folder.exists():
            raise FileExistsError(f"Refusing to overwrite existing results: {folder}")

    retriever = LocalKeywordRetriever()
    query = f"Incident category: {CATEGORY}\nIncident title: {TITLE}\nSecurity logs:\n{LOGS}"
    retrieved = retriever.retrieve(query=query, top_k=5, method="keyword", alpha=0.5)
    if not retrieved:
        raise RuntimeError("Local ATT&CK keyword retrieval returned no candidates for the fixed fixture.")
    chosen = retrieved[0]
    manifest = {
        "synthetic_fixture": True,
        "live_api_calls": 0,
        "dotenv_read_or_loaded": False,
        "actual_client_module_imported": False,
        "actual_method_source": str(CLIENT_SOURCE.relative_to(ROOT)),
        "actual_local_retrieval": "MitreRetriever.retrieve(method='keyword') over the on-disk ATT&CK STIX bundle",
        "attack_corpus_version": retriever.corpus_version,
        "retrieval_candidates": [
            {key: item.get(key) for key in ("id", "name", "score", "corpus_version", "retrieval_method")}
            for item in retrieved
        ],
    }
    cases: list[dict] = []

    # Run actual application method with a mocked response and inspect its real request.
    normal_models = MockModels(response_text(valid_payload(chosen)))
    normal = make_service(retriever, normal_models)
    report = normal.analyze_logs(TITLE, CATEGORY, LOG_SOURCE, LOGS, retrieval_method="keyword")
    request = normal_models.calls[0]
    prompt = request["contents"]
    assert request["model"] == "MOCK_ONLY_NO_LIVE_MODEL"
    assert chosen["id"] in prompt and LOGS in prompt
    assert report.mitre_mappings[0]["technique_id"] == chosen["id"]
    cases.append({"case": "real app prompt/context and valid response", "result": "PASS", "model_request": request["model"], "mock_only": True, "prompt_chars": len(prompt), "prompt_sha256": sha256_text(prompt), "report_type": type(report).__name__, "accepted_mapping": report.mitre_mappings[0]["technique_id"]})

    # Ensure a literal quote, retrieved ID and canonical name are enforced.
    for case_name, mutate in [
        ("invalid/unretrieved ATT&CK ID", lambda p: p["mitre_mappings"][0].update(technique_id="T9999.999")),
        ("incorrect technique name", lambda p: p["mitre_mappings"][0].update(technique_name="Fabricated name")),
        ("quote absent from logs", lambda p: p["mitre_mappings"][0].update(evidence="successful data exfiltration")),
    ]:
        payload = valid_payload(chosen)
        mutate(payload)
        svc = make_service(retriever, MockModels(response_text(payload)))
        observed = assert_rejected(svc, case_name)
        cases.append({"case": case_name, **observed})

    # Actual validator deliberately cannot distinguish entailment from literal provenance.
    unsupported = valid_payload(chosen)
    unsupported["summary"] = "The logs prove successful ransomware execution and data theft."
    unsupported["recommended_actions"] = ["Immediately wipe every endpoint and notify regulators."]
    svc = make_service(retriever, MockModels(response_text(unsupported)))
    accepted_unsupported = svc.analyze_logs(TITLE, CATEGORY, LOG_SOURCE, LOGS, retrieval_method="keyword")
    cases.append({"case": "unsupported interpretation and excessive recommendation", "result": "GAP CONFIRMED", "validator_accepts": True, "why": "ID/name/literal quote are valid; current checks do not establish claim entailment or action proportionality."})

    contradictory_logs = "Authentication result: SUCCESS. Authentication result: FAILURE."
    contradictory_payload = valid_payload(None)
    contradictory_payload["summary"] = "The event is contradictory; outcome is not established."
    service = make_service(retriever, MockModels(response_text(contradictory_payload)))
    contradictory_report = service.analyze_logs(TITLE, CATEGORY, LOG_SOURCE, contradictory_logs, retrieval_method="keyword")
    cases.append({"case": "contradictory source log text", "result": "GAP CONFIRMED", "validator_accepts": True, "why": "Structural schema validation cannot adjudicate contradictory source evidence."})

    empty_evidence = valid_payload(None)
    empty_evidence["observed_evidence"] = []
    service = make_service(retriever, MockModels(response_text(empty_evidence)))
    service.analyze_logs(TITLE, CATEGORY, LOG_SOURCE, LOGS, retrieval_method="keyword")
    cases.append({"case": "empty observed_evidence list", "result": "GAP CONFIRMED", "validator_accepts": True, "why": "An empty evidence list is schema-valid; no evidence-sufficiency gate is enforced."})

    empty_retriever = LocalKeywordRetriever(empty=True)
    empty_response = valid_payload(None)
    empty_models = MockModels(response_text(empty_response))
    empty_report = make_service(empty_retriever, empty_models).analyze_logs(TITLE, CATEGORY, LOG_SOURCE, LOGS, retrieval_method="keyword")
    cases.append({"case": "empty local retrieval context", "result": "PASS", "validator_accepts_no_mapping": not empty_report.mitre_mappings, "prompt_states_no_techniques": "No ATT&CK techniques were retrieved." in empty_models.calls[0]["contents"]})

    low_confidence = valid_payload(chosen, confidence=0.20)
    low_report = make_service(retriever, MockModels(response_text(low_confidence))).analyze_logs(TITLE, CATEGORY, LOG_SOURCE, LOGS, retrieval_method="keyword")
    abstention = check_abstention(low_report.mitre_mappings[0]["confidence"], threshold=0.70)
    cases.append({"case": "low mapping confidence and current abstention gate", "result": "PASS", "mapping_confidence": 0.20, "human_review_required": abstention.review_required, "threshold": abstention.threshold, "threshold_status": "provisional; not independently validated"})

    malformed = make_service(retriever, MockModels("not JSON"))
    cases.append({"case": "malformed JSON", **assert_rejected(malformed, "malformed JSON")})
    missing_field = valid_payload(chosen)
    del missing_field["limitations"]
    missing_service = make_service(retriever, MockModels(response_text(missing_field)))
    cases.append({"case": "missing required response field", **assert_rejected(missing_service, "missing required field")})

    # The existing retry path is exercised with an in-memory 503 then valid fixture.
    retry_models = MockModels(response_text(valid_payload(chosen)), failures=[StatusError(503)])
    retry_report = make_service(retriever, retry_models).analyze_logs(TITLE, CATEGORY, LOG_SOURCE, LOGS, retrieval_method="keyword")
    cases.append({"case": "transient API failure and bounded retry", "result": "PASS", "mock_calls": len(retry_models.calls), "accepted_report": isinstance(retry_report, TriageReport), "live_api_calls": 0})
    permanent_models = MockModels(failures=[StatusError(400)])
    try:
        make_service(retriever, permanent_models).analyze_logs(TITLE, CATEGORY, LOG_SOURCE, LOGS, retrieval_method="keyword")
        raise AssertionError("Permanent mocked API error unexpectedly returned.")
    except StatusError:
        cases.append({"case": "permanent API failure", "result": "PASS", "mock_calls": len(permanent_models.calls), "behavior": "propagated without retry"})

    # One example where a quote exists but a fabricated interpretation still passes.
    misread = valid_payload(chosen)
    misread["summary"] = "This exact PowerShell string proves credential theft succeeded."
    misread["mitre_mappings"][0]["evidence"] = "powershell.exe -NoProfile -Command Get-ChildItem"
    service = make_service(retriever, MockModels(response_text(misread)))
    service.analyze_logs(TITLE, CATEGORY, LOG_SOURCE, LOGS, retrieval_method="keyword")
    cases.append({"case": "literal quote with unsupported interpretation", "result": "GAP CONFIRMED", "validator_accepts": True, "why": "Literal quote verification establishes source presence only, not semantic support."})

    if GEMINI_DIR.exists() or GROUNDING_DIR.exists():
        raise FileExistsError("A versioned results folder appeared during evaluation; refusing to overwrite.")
    GEMINI_DIR.mkdir(parents=True, exist_ok=False)
    GROUNDING_DIR.mkdir(parents=True, exist_ok=False)
    (GEMINI_DIR / "offline_integration_results.json").write_text(json.dumps({**manifest, "cases": cases}, indent=2), encoding="utf-8")
    (GEMINI_DIR / "offline_integration_report.md").write_text(
        "# Gemini/RAG Offline Integration v3\n\n"
        "No live Gemini client was constructed and no API call was made. The actual application `analyze_logs` method was compiled from its AST without executing module-level `load_dotenv`; local ATT&CK keyword retrieval and response validation were exercised with mock model responses.\n\n"
        f"Local corpus: `{retriever.corpus_version}`. The fixed synthetic query returned {len(retrieved)} candidates; first: {chosen['id']} — {chosen['name']}.\n\n"
        "The actual prompt included retrieved context and the synthetic log, and a valid mocked response produced a `TriageReport`. Missing/malformed fields, wrong/unretrieved ID, wrong name, and absent quote were rejected. Bounded retries and permanent API failure were tested using mock exceptions only.\n\n"
        "The tests also confirmed the validator accepts some semantically unsupported claims, contradictory/empty evidence, and recommendations beyond the evidence. Exact quotes and canonical IDs are mechanical provenance checks, not entailment. These are known controls gaps; do not interpret this as evidence of live Gemini accuracy.\n",
        encoding="utf-8",
    )
    grounding_items = [
        {"dimension": item["case"], "finding": item.get("result"), "detail": item}
        for item in cases
        if item["case"] not in {"real app prompt/context and valid response", "transient API failure and bounded retry", "permanent API failure"}
    ]
    abstention_examples = []
    for confidence in (0.20, 0.69, 0.70, 0.95):
        decision = check_abstention(confidence, 0.70)
        abstention_examples.append({"synthetic_confidence": confidence, "review_required": decision.review_required})
    grounding = {
        "status": "SYNTHETIC CONTROL EVALUATION; HUMAN SEMANTIC REVIEW PENDING",
        "fixture_cases": len(grounding_items),
        "live_api_calls": 0,
        "independent_human_labels": 0,
        "separate_dimensions": {
            "A_identifier_exists": "Tested for selected retrieved ID against local loaded corpus; syntactic regex alone is insufficient.",
            "B_literal_quote_present": "Tested by exact substring validator against supplied log text.",
            "C_semantic_entailment": "Not implemented/validated; contradictory, misinterpreted, unsupported and excessive-action fixtures demonstrate acceptance gaps.",
        },
        "coverage_metrics": "Not scientifically estimable: no independent labelled set, no adjudicated semantic ground truth, and no eligible held-out records.",
        "accepted_set_error_and_selective_accuracy": "Not estimable without independently judged claims and outcomes.",
        "calibration_and_threshold_selection": "Not evaluated; 0.70 remains provisional and cannot be called calibrated. Mapping confidence is a model-reported value, not operational severity.",
        "abstention_unit_check_examples": abstention_examples,
        "test_cases": grounding_items,
        "remaining_human_work": ["Independently label claim entailment, citation correctness and action proportionality on a real, authorized, blinded sample.", "Adjudicate disagreements, then report agreement and held-out accepted-set/selective metrics.", "Provide separate trustworthy labels before selecting any operating threshold."],
    }
    (GROUNDING_DIR / "synthetic_grounding_abstention_results.json").write_text(json.dumps(grounding, indent=2), encoding="utf-8")
    rows = ["# Grounding and Abstention Synthetic Evaluation v3", "", "Status: synthetic control fixtures only; independent human semantic review remains pending.", "", f"Fixtures: {len(grounding_items)}; live API calls: 0; independent labels: 0.", "", "| Control | Finding |", "|---|---|"]
    for item in grounding_items:
        detail = item.get("detail", {})
        finding_value = item.get("finding") or detail.get("observed") or detail.get("result") or "NOT RECORDED"
        finding = str(finding_value).replace("|", "\\|")
        rows.append(f"| {item['dimension']} | {finding} |")
    rows.extend([
        "", "## What the automated gates mean", "",
        "A. Identifier existence was checked against the local ATT&CK corpus for actual accepted outputs.",
        "B. Literal quote checking verifies that a string occurs in supplied logs.",
        "C. Neither check proves that a claim is semantically entailed by the quoted evidence. Synthetic fixtures confirmed unsupported interpretations, contradictions, empty evidence and disproportionate recommendations can pass current structural validation.",
        "", "No coverage, accepted-set error, selective accuracy, calibration metric or human agreement statistic is reported: no independently labelled real evaluation sample exists. The 0.70 abstention threshold remains provisional, not selected or validated here.", "",
    ])
    (GROUNDING_DIR / "synthetic_grounding_abstention_report.md").write_text("\n".join(rows), encoding="utf-8")
    print(f"offline_actual_retrieval_candidates={len(retrieved)} first={chosen['id']}:{chosen['name']}")
    print(f"gemini_offline_cases={len(cases)} live_api_calls=0 dotenv_imported=False")
    print(f"grounding_fixture_cases={len(grounding_items)} semantic_support_validated=False")
    print(f"outputs={GEMINI_DIR};{GROUNDING_DIR}")


if __name__ == "__main__":
    main()
