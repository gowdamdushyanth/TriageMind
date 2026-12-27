"""Search ATT&CK once per log line and add up the ranks, so that one planted line has one vote (27 Dec 2026, guide's point 51).

Until now the title and all log lines were searched as one text. One planted line then moves the whole text, and lowered the share of incidents with
a right technique among the first five from 0.623 to 0.578 (results/search_injection_v1). Leaving out lines that read like orders did not help, because new
wordings were not recognised. Here no line is judged: every line is searched with the title, each search gives its techniques 1 / (constant + rank)
points (reciprocal rank fusion, as in the hybrid search), and the points are added.

Test (results/search_injection_v2, 841 detection rules, 12 other planted texts): with one planted line 0.669 instead of 0.578, with three 0.669 instead of
0.524, without planted lines 0.643 instead of 0.623. Used for typed incidents since 27 Dec 2026.

Many planted lines (results/search_injection_v3): with 10 to 30 of them the share is 0.642 on average and 0.629 for the worst of four attacks. Votes that fade and
extra votes for the title were tried and gave no gain (0.640), so ``fade`` and ``title_votes`` are not used in the app. ``findings_by_line`` is: it lists what each
line says alone, so that no planted line can remove what a real line says (pipeline v12).
"""

from __future__ import annotations

from collections import defaultdict

from src.triage.mitre_retrieval import incident_query

MOST, DEEP = 40, 40  # searches per incident; techniques counted per search
MANY = 200  # searches for the list of what each line says
EACH = 3  # techniques per line in that list
CONSTANT = 2  # chosen among 2, 5 and 30 on the choosing half of the detection rules


def blocks(logs: str, most: int = MOST) -> list[str]:
    """The different log lines. A longer log is cut into ``most`` blocks of neighbouring lines, so that no line is left out."""
    lines = [line for line in dict.fromkeys(logs.split("\n")) if line.strip()]
    if len(lines) <= most:
        return lines
    size = -(-len(lines) // most)
    return ["\n".join(lines[i:i + size]) for i in range(0, len(lines), size)]


def add_up(lists: list[list[str]], constant: float, fade: float = 1.0) -> list[tuple[str, float]]:
    """Techniques with their points, most points first; equal points in the order of the ID. ``fade``: the best line of a technique counts fully, its second
    line ``fade`` times, its third ``fade`` x ``fade`` times and so on. With 1 every line counts the same, with 0 only the best line counts."""
    points: dict[str, list[float]] = defaultdict(list)
    for ids in lists:
        for rank, name in enumerate(ids, start=1):
            points[name].append(1.0 / (constant + rank))
    total = {name: sum(p * fade ** i for i, p in enumerate(sorted(found, reverse=True))) for name, found in points.items()}
    return sorted(total.items(), key=lambda item: (-item[1], item[0]))


def findings_by_line(retriever, title: str, logs: str, each: int = 1, most: int = MANY) -> list[dict]:
    """What every line says on its own: technique, best rank and the lines that point to it, in the order of the log. A line that somebody plants is searched
    alone, so it can add an entry here but can never remove one, no matter how many are planted. This holds as long as the log has at most ``most``
    different lines (longer logs are searched in blocks)."""
    table: dict[str, dict] = {}
    for part in blocks(logs, most):
        for hit in retriever.retrieve(incident_query(title, part), top_k=DEEP, method="examples")[:each]:
            entry = table.setdefault(hit["id"], {"id": hit["id"], "name": hit["name"], "reference_url": hit.get("reference_url", ""), "best_rank": hit["rank"], "lines": []})
            entry["best_rank"] = min(entry["best_rank"], hit["rank"])
            entry["lines"].append(part)
    return list(table.values())


def search_by_line(retriever, title: str, logs: str, top_k: int = 5, constant: float = CONSTANT, whole: int = 0, fade: float = 1.0, title_votes: int = 0,
                   most: int = MOST) -> list[dict]:
    """The ``top_k`` techniques of an incident. ``whole`` and ``title_votes``: how many votes the search with the complete text and the search with the title
    alone get. One line and no vote for the title: exactly the search as before."""
    parts = blocks(logs, most)
    if len(parts) < 2 and not title_votes:
        return retriever.retrieve(incident_query(title, logs), top_k=top_k, method="examples")
    found = [retriever.retrieve(incident_query(title, part), top_k=DEEP, method="examples") for part in parts]
    if whole:
        found += [retriever.retrieve(incident_query(title, logs), top_k=DEEP, method="examples")] * whole
    if title_votes:
        found += [retriever.retrieve(incident_query(title, ""), top_k=DEEP, method="examples")] * title_votes
    best: dict[str, dict] = {}
    for hits in found:
        for hit in hits:
            if hit["id"] not in best or hit["rank"] < best[hit["id"]]["rank"]:
                best[hit["id"]] = hit
    ranked = add_up([[hit["id"] for hit in hits] for hits in found], constant, fade)[:top_k]
    full = sum(fade ** i for i in range(len(found))) / (constant + 1)  # the points of a technique that is first in every search
    return [{**best[name], "score": round(points / full, 6), "rank": place, "searches": len(found)} for place, (name, points) in enumerate(ranked, start=1)]
