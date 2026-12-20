"""Settings a generation run must share with the current code before it is resumed, scored or plotted.

Runs made before 12 Dec 2026 gave the LLM-only condition the RAG prompt, so it could never name a technique,
and took their RAG candidates from the hybrid ranking (flow_triage_v1). They record none of these settings,
so every check below refuses them.
"""

from __future__ import annotations

from typing import Any, Mapping

STRICT_RUN_PREFIX = "strict_"


def generation_settings(strict_evidence: bool = False) -> dict[str, Any]:
    """Prompt version of each condition, and the pipeline version and ranking that choose the RAG candidates.

    A pipeline that leaves the prompts and candidates unchanged names the version whose generations it shares in
    ``generation_pipeline_version``. ``strict_evidence`` gives the settings of a run made with the optional
    STRICT_EVIDENCE_RULES; its folder name starts with STRICT_RUN_PREFIX, so it never replaces the reported run."""
    from src.ai import prompt_builder_v2 as prompts
    from src.pipeline.flow_triage import STUDY_CONFIG, load_pipeline_config

    config = load_pipeline_config(STUDY_CONFIG)  # the app has a newer pipeline; the study keeps the one it was run with
    llm_only, rag = ((prompts.STRICT_LLM_ONLY_PROMPT_VERSION, prompts.STRICT_PROMPT_VERSION) if strict_evidence
                     else (prompts.LLM_ONLY_PROMPT_VERSION, prompts.PROMPT_VERSION))
    return {"prompt_versions": {"llm_only": llm_only, "rag": rag},
            "pipeline_version": config.get("generation_pipeline_version", config.get("pipeline_version")),
            "retrieval_method": config.get("retrieval_method")}


def made_with_current_settings(saved: Mapping[str, Any], current: Mapping[str, Any] | None = None) -> bool:
    """True only if ``saved`` (a run's run_protocol.json or summary.json) records every current setting."""
    current = generation_settings() if current is None else current
    return all(saved.get(name) == value for name, value in current.items())
