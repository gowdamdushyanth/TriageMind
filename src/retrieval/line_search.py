"""Search ATT&CK once per log line and add up the ranks, so that one planted line has one vote (27 Dec 2026, guide's point 51).

Until now the title and all log lines were searched as one text. One planted line then moves the whole text, and lowered the share of incidents with
a right technique among the first five from 0.623 to 0.578 (results/search_injection_v1). Leaving out lines that read like orders did not help, because new
wordings were not recognised. Here no line is judged: every line is searched with the title, each search gives its techniques 1 / (constant + rank)
points (reciprocal rank fusion, as in the hybrid search), and the points are added.

Test (results/search_injection_v2, 841 detection rules, 12 other planted texts): with one planted line 0.669 instead of 0.578, with three 0.669 instead of
0.524, without planted lines 0.643 instead of 0.623. An attacker who writes many lines still gets many votes. Used for typed incidents since 27 Dec 2026.
"""

from __future__ import annotations

from collections import defaultdict

from src.triage.mitre_retrieval import incident_query

MOST, DEEP = 40, 40  # searches per incident; techniques counted per search
CONSTANT = 2  # chosen among 2, 5 and 30 on the choosing half of the detection rules


def blocks(logs: str, most: int = MOST) -> list[str]:
    """The different log lines. A longer log is cut into ``most`` blocks of neighbouring lines, so that no line is left out."""
    lines = [line for line in dict.fromkeys(logs.split("\n")) if line.strip()]
    if len(lines) <= most:
        return lines
    size = -(-len(lines) // most)
    return ["\n".join(lines[i:i + size]) for i in range(0, len(lines), size)]


def add_up(lists: list[list[str]], constant: float) -> list[tuple[str, float]]:
    """Techniques with their points, most points first; equal points in the order of the ID."""
    points: dict[str, float] = defaultdict(float)
    for ids in lists:
        for rank, name in enumerate(ids, start=1):
            points[name] += 1.0 / (constant + rank)
    return sorted(points.items(), key=lambda item: (-item[1], item[0]))


def search_by_line(retriever, title: str, logs: str, top_k: int = 5, constant: float = CONSTANT, whole: int = 0) -> list[dict]:
    """The ``top_k`` techniques of an incident. ``whole``: how many votes the search with the complete text gets. One line: exactly the search as before."""
    parts = blocks(logs)
    if len(parts) < 2:
        return retriever.retrieve(incident_query(title, logs), top_k=top_k, method="examples")
    found = [retriever.retrieve(incident_query(title, part), top_k=DEEP, method="examples") for part in parts]
    if whole:
        found += [retriever.retrieve(incident_query(title, logs), top_k=DEEP, method="examples")] * whole
    best: dict[str, dict] = {}
    for hits in found:
        for hit in hits:
            if hit["id"] not in best or hit["rank"] < best[hit["id"]]["rank"]:
                best[hit["id"]] = hit
    ranked, full = add_up([[hit["id"] for hit in hits] for hits in found], constant)[:top_k], len(found) / (constant + 1)  # full: first in every search
    return [{**best[name], "score": round(points / full, 6), "rank": place, "searches": len(found)} for place, (name, points) in enumerate(ranked, start=1)]
