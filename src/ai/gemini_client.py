import hashlib
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from google import genai
from google.genai import types

from src.ai.generation_trace import archive_shadow_generation_trace
from src.ai.gemini_response import generate_with_bounded_retry
from src.ai.grounding_verifier_v2 import decode_model_response, verify_grounded_response_v2
from src.ai.live_generator import DEFAULT_TIMEOUT_SECONDS
from src.ai.number_check import unknown_numbers
from src.ai.prompt_builder_v2 import build_grounded_prompt_v2
from src.security.redaction import mask_identifiers
from src.triage.models import TriageReport
from src.triage.parser import LogTriageParser
from src.retrieval.line_search import search_by_line
from src.triage.mitre_retrieval import MitreRetriever, incident_query


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class GeminiTriageClient:
    """Generate evidence-grounded security incident triage reports."""

    def __init__(self, retriever: MitreRetriever | None = None):
        # Load local credentials only when a user explicitly constructs the
        # online client. Importing the module for offline tests/UI does not
        # inspect the .env file.
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is missing. Check your project's .env file."
            )

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=DEFAULT_TIMEOUT_SECONDS * 1000),  # milliseconds; a stuck call must end
        )
        self.model = "gemini-3.8-flash"

        # Load the local ATT&CK corpus and build the retrieval index.
        self.mitre_retriever = retriever or MitreRetriever()

    def analyze_logs(
        self,
        title: str,
        category: str,
        log_source: str,
        logs: str,
        retrieval_method: str = "examples",
        retrieval_alpha: float = 0.5,
        archive_research_trace: bool = False,
        mask_before_sending: bool = True,
    ) -> TriageReport:
        """Analyze logs using Gemini with retrieved ATT&CK evidence."""

        if not logs or not logs.strip():
            raise ValueError("Security logs cannot be empty.")

        # Extract candidate indicators locally.
        iocs = LogTriageParser.extract_iocs(logs)

        # Retrieve relevant ATT&CK techniques from the local corpus.
        # Title and log lines without labels: words such as "Security logs"
        # pull in techniques about logs (results/example_search_sigma_v1).
        # Line by line, so that one planted line cannot steer the candidates (results/search_injection_v2).
        if retrieval_method == "examples":
            retrieved_techniques = search_by_line(self.mitre_retriever, title, logs, top_k=5)
        else:
            retrieved_techniques = self.mitre_retriever.retrieve(
                query=incident_query(title, logs),
                top_k=5,
                method=retrieval_method,
                alpha=retrieval_alpha,
            )

        # Only the prompt leaves the computer: IP, MAC and e-mail addresses and user and host names are masked in it
        # (src/security/redaction.py). Retrieval above ran locally on the original logs.
        prompt_logs, masked = mask_identifiers(logs) if mask_before_sending else (logs, {})
        prompt_bundle = build_grounded_prompt_v2(
            title=title,
            category=category,
            log_source=log_source,
            logs=prompt_logs,
            retrieved_techniques=retrieved_techniques,
        )
        prompt = prompt_bundle["prompt"]
        log_evidence = prompt_bundle["log_evidence"]
        retrieved_candidates = prompt_bundle["retrieved_candidates"]
        candidates_by_ref = {item["ref"]: item for item in retrieved_candidates}
        log_by_ref = {item["ref"]: item for item in log_evidence}

        response_started = datetime.now(timezone.utc).isoformat()
        response = generate_with_bounded_retry(
            self.client.models,
            model=self.model,
            contents=prompt,
            max_attempts=2,
        )

        raw_response_text = getattr(response, "text", None)
        trace_base = {
            "request_started_at_utc": response_started,
            "model_id": self.model,
            "retrieval_method": retrieval_method,
            "retrieval_alpha": retrieval_alpha if retrieval_method == "hybrid" else None,
            "attack_corpus_version": self.mitre_retriever.corpus_version,
            "gemini_client_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "masked_before_sending": masked,
            "source_log_sha256": hashlib.sha256(logs.encode("utf-8")).hexdigest(),
            "source_evidence": {
                "title": title, "category": category, "log_source": log_source,
                "logs": logs,
            },
            "prompt": prompt,
            "retrieved_passages": retrieved_techniques,
            "raw_response_text": raw_response_text,
            "generation_configuration": {
                "temperature": "SDK default; not explicitly set",
                "response_mime_type": "SDK default; JSON checked by local validator",
                "application_retry_limit": 2,
            },
        }

        def save_trace(status: str, *, error: str | None = None,
                       parsed_output: dict | None = None,
                       candidate_mappings: list[dict] | None = None,
                       incident_id: str | None = None) -> None:
            if not archive_research_trace:
                return
            payload = dict(trace_base)
            payload["validation_status"] = status
            if error is not None:
                payload["validation_error"] = error
            if parsed_output is not None:
                payload["parsed_model_output"] = parsed_output
            if candidate_mappings is not None:
                payload["user_facing_candidate_mappings"] = candidate_mappings
            if incident_id is not None:
                payload["triagemind_incident_id"] = incident_id
            payload["user_facing_accepted"] = False
            archive_shadow_generation_trace(payload)

        verification = verify_grounded_response_v2(
            raw_response_text,
            log_evidence=log_evidence,
            retrieved_candidates=retrieved_candidates,
            local_corpus_ids=set(self.mitre_retriever.technique_ids),
        )
        if verification["status"] != "REJECTED":  # a number that does not exist refuses the answer, wherever it stands
            invented = unknown_numbers(decode_model_response(raw_response_text), set(self.mitre_retriever.technique_ids), "\n".join([title, logs]))
            if invented:
                verification = {"status": "REJECTED", "issues": invented}
        if verification["status"] == "REJECTED":
            details = "; ".join(verification["issues"])
            save_trace("rejected_v2", error=details, parsed_output=None)
            raise ValueError(f"Grounding verification rejected the response: {details}")

        result = verification["validated_response"]

        def render_cited(item: dict, *, default: str = "") -> str:
            refs = item.get("evidence_refs", [])
            line_numbers = [
                f"{ref} (line {log_by_ref[ref]['line_number']})"
                for ref in refs
                if ref in log_by_ref
            ]
            text = str(item.get("text", default)).strip()
            return text + (f" [Source: {', '.join(line_numbers)}]" if line_numbers else "")

        severity = result["severity"]
        confidence = float(result["confidence_score"])
        summary_claims = [render_cited(item) for item in result["summary_claims"]]
        summary = " ".join(summary_claims) or (
            "No source-cited summary claim was provided; analyst review is required."
        )
        evidence = [render_cited(item) for item in result["observed_facts"]]
        hypotheses = [
            f"{render_cited(item)} (Uncertainty: {item['uncertainty']})"
            for item in result["hypotheses"]
        ]
        actions = [render_cited(item) for item in result["recommended_actions"]]
        limitations = list(result["limitations"])

        limitations.append(
            "AI-generated assessment; findings require human validation."
        )
        limitations.append(
            "Retrieved ATT&CK techniques are candidates, not confirmation "
            "that the corresponding behavior occurred."
        )
        limitations.append(
            f"ATT&CK retrieval method: {retrieval_method}"
            + (
                f" (alpha={retrieval_alpha:.2f})"
                if retrieval_method == "hybrid"
                else ""
            )
            + ". Retrieval scores "
            "are ranking signals, not calibrated mapping probabilities."
        )
        limitations.append(
            "ATT&CK corpus version: "
            f"{self.mitre_retriever.corpus_version}."
        )
        limitations.append(
            "Extracted indicators have not been checked against an "
            "external threat-intelligence service."
        )
        limitations.append(
            "GROUNDING STATUS: REVIEW REQUIRED. Mechanical reference checks "
            "do not prove semantic entailment or real-world truth."
        )
        limitations.append(
            "The model-reported severity and confidence have not been "
            "independently validated or calibrated."
        )
        for flag in verification["flags"]:
            limitations.append(f"Verification flag: {flag}.")

        if iocs.ipv4_addresses:
            evidence.append(
                f"Local extraction found {len(iocs.ipv4_addresses)} "
                "candidate IPv4 address(es)."
            )

        if iocs.domains:
            evidence.append(
                f"Local extraction found {len(iocs.domains)} "
                "candidate domain name(s)."
            )

        if iocs.file_hashes:
            evidence.append(
                f"Local extraction found {len(iocs.file_hashes)} "
                "candidate file hash(es)."
            )

        mitre_mappings = []
        for mapping in result["mitre_mappings"]:
            technique_id = mapping.get("technique_id")
            candidate = candidates_by_ref[mapping["candidate_ref"]]
            refs = mapping["evidence_refs"]
            confidence_value = float(mapping["confidence"])
            mitre_mappings.append(
                {
                    "technique_id": technique_id,
                    "name": candidate["name"],
                    "technique_name": candidate["name"],
                    "technique_description": next(
                        item["description"] for item in retrieved_techniques
                        if item["id"] == technique_id
                    ),
                    "evidence": f"Source reference(s): {', '.join(refs)}",
                    "source_refs": refs,
                    "candidate_ref": mapping["candidate_ref"],
                    "confidence": confidence_value,
                    "retrieval_score": next(
                        item["score"] for item in retrieved_techniques
                        if item["id"] == technique_id
                    ),
                    "similar_example": next(
                        item.get("similar_example") for item in retrieved_techniques
                        if item["id"] == technique_id
                    ),
                    "retrieval_method": retrieval_method,
                    "retrieval_corpus_version": candidate["corpus_version"],
                    **(
                        {"retrieval_alpha": retrieval_alpha}
                        if retrieval_method == "hybrid"
                        else {}
                    ),
                }
            )

        report = TriageReport(
            incident_id=f"TM-{uuid.uuid4().hex[:8].upper()}",
            title=title,
            category=category,
            log_source=log_source,
            severity=severity,
            confidence_score=confidence,
            summary=summary,
            observed_evidence=evidence,
            ai_hypotheses=hypotheses,
            mitre_mappings=mitre_mappings,
            recommended_actions=actions,
            limitations=limitations,
            raw_logs=logs,
            iocs=iocs,
            is_demo_mode=False,
        )
        save_trace(
            "review_required_mechanical_provenance_pass",
            parsed_output={"response_v2": result, "verification": verification},
            candidate_mappings=mitre_mappings,
            incident_id=report.incident_id,
        )
        return report
