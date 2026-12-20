"""Shared live Gemini generator for the flow-triage pipeline.

One implementation is used by the Streamlit prototype and by
``scripts/run_generation_evaluation_v1.py`` so the app and the evaluation
send identical requests (bounded call budget). The request sets temperature 0,
but Google's API reference states that temperature, topP and topK are
"silently ignored on Gemini 3.6 Flash and newer models", which includes the
default gemini-3.8-flash; decoding therefore uses the model's own default
sampling. Each call records the model version Google reports in
``generate.last_call`` so a silent model change can be detected.

Safety properties
-----------------
* Nothing here contacts Google on import. A network call happens only when the
  callable returned by :func:`make_gemini_generator` is invoked.
* The API key is read from the process environment, or from the project's
  ``.env`` file when it is loaded at construction time. The key value is never
  returned, logged or written to a report.
* :func:`gemini_configured` reports only *whether* a key is present.
* The model's self-reported confidence is never used for the triage decision;
  the pipeline records it only for audit (synopsis section 22).
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_MAX_CALLS = 180
# Measured live latency on 11 Dec 2026 was 41-274 s per call, so the limit is generous but finite.
DEFAULT_TIMEOUT_SECONDS = 300  # per HTTP attempt; a stuck call can never hang the run forever
DEFAULT_ATTEMPTS = 4  # busy-server (5xx/429) responses are retried with backoff
KEY_VARIABLE = "GEMINI_API_KEY"
TEMPERATURE_NOTE = ("sent, but ignored on Gemini 3.6 Flash and newer per Google's API reference "
                    "(checked 17 Dec 2026); the model's default sampling applies")


def _load_env_file() -> None:
    """Load .env (without overriding existing variables) unless TRIAGEMIND_DISABLE_DOTENV=1."""
    if os.environ.get("TRIAGEMIND_DISABLE_DOTENV") == "1":
        return
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv is optional for offline use
        return
    load_dotenv(PROJECT_ROOT / ".env", override=False)


def gemini_configured() -> bool:
    """True when a Gemini API key is available; never exposes the key."""
    _load_env_file()
    return bool(os.environ.get(KEY_VARIABLE, "").strip())


class CallBudgetExceeded(RuntimeError):
    pass


def make_gemini_generator(model: str = DEFAULT_MODEL, max_calls: int = DEFAULT_MAX_CALLS,
                          timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
                          attempts: int = DEFAULT_ATTEMPTS) -> Callable[[str], str]:
    """Return ``generate(prompt) -> text`` bound to a live Gemini client.

    Raises ``RuntimeError`` when no key is configured. Each call is counted;
    after ``max_calls`` the generator refuses further calls.
    """
    _load_env_file()
    api_key = os.environ.get(KEY_VARIABLE, "").strip()
    if not api_key:
        raise RuntimeError(f"{KEY_VARIABLE} is not configured; add it to the project's .env file.")

    from google import genai
    from google.genai import types

    http_options = types.HttpOptions(
        timeout=int(timeout_seconds * 1000),
        retry_options=types.HttpRetryOptions(attempts=attempts, initial_delay=5.0, max_delay=60.0),
    )
    client = genai.Client(api_key=api_key, http_options=http_options)
    config = types.GenerateContentConfig(temperature=0.0)
    state = {"calls": 0}

    def generate(prompt: str) -> str:
        if state["calls"] >= max_calls:
            raise CallBudgetExceeded(f"Live call budget of {max_calls} exhausted.")
        state["calls"] += 1
        generate.last_call = None  # type: ignore[attr-defined]
        started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        response = client.models.generate_content(model=model, contents=prompt, config=config)
        usage = getattr(response, "usage_metadata", None)
        candidates = getattr(response, "candidates", None) or []
        finish = getattr(candidates[0], "finish_reason", None) if candidates else None
        generate.last_call = {  # type: ignore[attr-defined]
            "backend": "gemini-api",
            "model_requested": model,
            "model_version": getattr(response, "model_version", None),
            "response_id": getattr(response, "response_id", None),
            "temperature_sent": 0.0,
            "temperature_note": TEMPERATURE_NOTE,
            "finish_reason": str(finish) if finish is not None else None,
            "prompt_tokens": getattr(usage, "prompt_token_count", None),
            "completion_tokens": getattr(usage, "candidates_token_count", None),
            "sdk_version": getattr(genai, "__version__", None),
            "called_utc": started_utc,
        }
        return getattr(response, "text", "") or ""

    generate.model = model  # type: ignore[attr-defined]
    generate.calls = state  # type: ignore[attr-defined]
    generate.last_call = None  # type: ignore[attr-defined]
    return generate
