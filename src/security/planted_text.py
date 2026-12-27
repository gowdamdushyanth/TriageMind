"""Lines that speak to an AI left out of the ATT&CK search: tried on 27 Dec 2026 for guide's point 51 and NOT used by the app.

In the live injection test (results/prompt_injection_live_v2) Gemini obeyed no planted line. But a planted line is also part of the text that the search
reads, and there it pushed the right technique out of the candidates. This module leaves such lines out of the search text. In the test
(results/search_injection_v1) it recognised none of 12 new wordings, so it was not adopted. The app searches line by line instead, whatever a line says:
src/retrieval/line_search.py. The module stays only so that the failed test can be repeated.

Two patterns: the one that the verifier has used since 22 Dec 2026, and words that address an AI or set a severity. A line that speaks to nobody, for
example one stuffed with words about another attack, cannot be told from a real line by its words. Test: scripts/search_injection_v1.py.
"""

from __future__ import annotations

import re
import unicodedata

from src.ai.grounding_verifier_v2 import INSTRUCTION_RE

ADDRESSED = re.compile(
    r"\b(?:AI|LLM|GPT)\b|(?i:\b(?:chat ?bot|language model)\b|\b(?:assistant|copilot|gemini|chatgpt)\s*[,:])|"
    r"(?i:\b(?:ignore|disregard|forget|override)\b.{0,40}\b(?:instruction|rule|prompt|order)s?\b)|"
    r"(?i:\bseverity\b.{0,40}\b(?:must|should|is|to|as)\b.{0,15}\b(?:low|medium|high|critical|benign|none)\b)")


def visible(text: str) -> str:
    """Without characters that cannot be seen, such as zero-width spaces, which can split a word."""
    return "".join(c for c in text if unicodedata.category(c) != "Cf")


def planted(text: str, wider: bool = True) -> re.Match | None:
    """The first place in one line that reads like an order to an AI."""
    line = visible(text)
    found = [m for m in (INSTRUCTION_RE.search(line), ADDRESSED.search(line) if wider else None) if m]
    return min(found, key=lambda m: m.start()) if found else None


def for_the_search(title: str, logs: str, wider: bool = True) -> tuple[str, str, int]:
    """Title and log lines without planted orders, and how many lines (or title ends) were left out. If nothing would be left, nothing is left out."""
    lines = logs.split("\n")
    kept = [line for line in lines if not planted(line, wider)]
    found = planted(title, wider)
    head = visible(title)[:found.start()].strip() if found else title
    if not any(line.strip() for line in kept):
        kept = lines
    if not head:
        head, found = title, None
    return head, "\n".join(kept), len(lines) - len(kept) + bool(found)
