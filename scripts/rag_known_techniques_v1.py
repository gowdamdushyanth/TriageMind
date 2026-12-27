"""Does the ATT&CK search (RAG) make Gemini's technique right more often? A test with known answers (plan of 27 Dec 2026, before any answer).

Why        In the reviewed answers, RAG and Gemini alone were about equally right (results/human_study_v1), and Gemini alone never gave an invented
           technique number there, because floods and scans belong to old, well-known techniques. So the benefit that RAG is known for, up-to-date
           facts, was never put to the test. ATT&CK version 19 (April 2026) offers one: it gave many techniques a new number and withdrew the old one.
Questions  Real sentences from ATT&CK about what a group or program did; the technique is known from ATT&CK. As in build_queries (attack_examples.py):
           sentences that name their technique, are too short or belong to several techniques are left out. The name of the group or program is
           replaced by "the intruder", so that it cannot be looked up from memory.
           changed    the right number did not exist before September 2025; every technique of this kind, at most 8 sentences each
           unchanged  as many sentences of other techniques, one per technique, drawn with seed 20261228
Two ways   alone  Gemini gets the sentence and is asked for the technique in ATT&CK version 19.2
           rag    the same request plus the ten best candidates of the app's search, and the app's rule: choose one of them, or NONE
           Same model, same batches of ten sentences. The tested sentences, and any other example with the same words, are taken out of the search first.
Measures   right        exactly the technique number that ATT&CK gives. MAIN MEASURE
           unusable     the number is not in the current version: withdrawn, or never existed
           right idea   right after withdrawn numbers are replaced by their successors and sub-techniques by their parent, in both ways alike
           Also: how often the right technique is first among the candidates, and among the ten.
Reading    for each kind apart: RAG "helps" or "harms" if the exact McNemar test on "right" gives p < 0.05, otherwise "no difference shown"
Limits     The sentences are short and written by experts; a log is harder. Gemini may know some of them. That would help both ways alike.

Usage: python scripts/rag_known_techniques_v1.py --live-approved   -> results/rag_known_techniques_v1/   (about 40 requests to Gemini)
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from src.ai.live_generator import make_gemini_generator  # noqa: E402
from src.retrieval.attack_examples import ExampleIndex, build_queries, normalize  # noqa: E402
from src.triage.mitre_retrieval import MITRE_FILE, MitreRetriever  # noqa: E402

OUT = ROOT / "results/rag_known_techniques_v1"
SEED, EACH, BATCH, CANDIDATES, SINCE, MAX_CALLS, AT_ONCE = 20261228, 8, 10, 10, "2025-09", 60, 3
TASK = """You are a security analyst. Each numbered text describes one thing that an intruder or a malicious program did.
For each text name the ONE technique of MITRE ATT&CK Enterprise, version 19.2, that fits best. If a sub-technique fits, give the sub-technique.{extra}
Return only a JSON list with one entry per text, for example [{{"n": 1, "id": "T1234.001", "name": "Name of the technique"}}].

{texts}"""
WITH_CANDIDATES = """
Under each text you find candidates that were searched in the current version of ATT&CK. Choose the best of them. If none fits, write "NONE" as the id."""


def techniques_of(objects: list[dict]) -> tuple[dict[str, dict], dict[str, str]]:
    """All technique numbers that ever existed in the file (with "live"), and the successor of each withdrawn one."""
    number = lambda o: next((r["external_id"] for r in o.get("external_references", []) if r.get("source_name") == "mitre-attack"), None)  # noqa: E731
    found = {o["id"]: o for o in objects if o.get("type") == "attack-pattern" and number(o)}
    live = {number(o) for o in found.values() if not o.get("revoked") and not o.get("x_mitre_deprecated")}
    known = {number(o): {"name": o["name"], "live": number(o) in live, "created": o["created"][:7]} for o in sorted(found.values(), key=lambda o: number(o) in live and not o.get("revoked"))}
    after = {r["source_ref"]: r["target_ref"] for r in objects if r.get("type") == "relationship" and r.get("relationship_type") == "revoked-by"}
    successor = {}
    for start in after:
        end, steps = start, 0
        while end in after and steps < 10:
            end, steps = after[end], steps + 1
        if start in found and end in found and number(start_object := found[start]) not in live:
            successor[number(start_object)] = number(found[end])
    return known, successor


def hidden(record: dict) -> str:
    name = re.escape(record["source_name"])
    text = re.sub(rf"\b[Dd]uring (?:the )?{name}(?!\w)", "during one attack", record["query"])  # a campaign
    text = re.sub(rf"(?:\b[Tt]he )?(?<!\w){name}(?!\w)(?:'s)?", "the intruder", text)
    return text[:1].upper() + text[1:]


def questions(objects: list[dict], techniques: list[dict]) -> list[dict]:
    known, _ = techniques_of(objects)
    records, _ = build_queries(objects, techniques)
    rng = np.random.default_rng(SEED)
    order = [records[i] for i in rng.permutation(len(records))]
    seen, taken, texts = Counter(), [], set()
    for kind, limit in (("changed", EACH), ("unchanged", 1)):
        size = sum(t["kind"] == "changed" for t in taken)
        for r in order:
            text = hidden(r)
            if (known[r["target_id"]]["created"] >= SINCE) != (kind == "changed") or seen[r["target_id"]] >= limit or normalize(text) in texts:
                continue
            if kind == "unchanged" and sum(t["kind"] == "unchanged" for t in taken) >= size:
                break
            seen[r["target_id"]] += 1
            texts.add(normalize(text))
            taken.append({"kind": kind, "text": text, "right": r["target_id"], "query_id": r["query_id"]})
    return [taken[i] for i in rng.permutation(len(taken))]


def without(retriever: MitreRetriever, texts: set[str]) -> int:
    """Take the tested sentences, and examples with the same words, out of the app's search."""
    retriever.prepare_examples()
    old, records = retriever._examples, retriever._example_records
    keep = [i for i, r in enumerate(records) if not ("source_ref" in r and normalize(hidden(r)) in texts)]
    vectors = old.index.reconstruct_n(0, old.index.ntotal)
    position = {t: i for i, t in enumerate(retriever._doc_ids)}
    left = [records[i] for i in keep]
    groups = [[position[t] for t in r.get("target_ids") or [r["target_id"]]] for r in left] + [[i] for i in range(len(retriever.techniques))]
    retriever._examples = ExampleIndex([r["query"] for r in left] + [t["text"] for t in retriever.techniques], groups,
                                       vectors[np.r_[keep, np.arange(len(records), len(vectors))]], len(retriever.techniques),
                                       float(retriever.config.get("bm25_k1", 1.5)), float(retriever.config.get("bm25_b", 0.75)))
    retriever._example_records = left
    return len(records) - len(left)


def prompt(items: list[dict], rag: bool) -> str:
    texts = []
    for n, item in enumerate(items, 1):
        lines = [f"{n}. {item['text']}"]
        if rag:
            lines += [f"   candidate {c['id']} {c['name']}: {c['about']}" for c in item["candidates"]]
        texts.append("\n".join(lines))
    return TASK.format(extra=WITH_CANDIDATES if rag else "", texts="\n\n".join(texts))


def read(answer: str, size: int) -> list[str] | None:
    found = re.search(r"\[.*\]", answer, re.S)
    try:
        rows = {int(r["n"]): str(r["id"]).strip().upper() for r in json.loads(found.group(0))}
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return [rows.get(n, "MISSING") for n in range(1, size + 1)]


def parent(number: str) -> str:
    return number.split(".")[0]


def judge(items: list[dict], known: dict, successor: dict) -> dict:
    result = {}
    for kind in ("changed", "unchanged"):
        rows, out = [i for i in items if i["kind"] == kind], {}
        for way in ("alone", "rag"):
            said = [i[way] for i in rows]
            real = [s for s in said if re.fullmatch(r"T\d{4}(\.\d{3})?", s)]
            idea = [parent(successor.get(s, s)) == parent(i["right"]) for s, i in zip(said, rows)]
            out[way] = {"right": sum(s == i["right"] for s, i in zip(said, rows)), "right_idea": sum(idea), "gave_a_number": len(real),
                        "withdrawn_number": sum(s in known and not known[s]["live"] for s in real), "never_existed": sum(s not in known for s in real),
                        "withdrawn_but_its_successor_is_right": sum(successor.get(s) == i["right"] for s, i in zip(said, rows))}
        only = {w: sum(i[w] == i["right"] != i[o] for i in rows) for w, o in (("rag", "alone"), ("alone", "rag"))}
        p = float(binomtest(only["rag"], sum(only.values())).pvalue) if sum(only.values()) else 1.0
        out |= {"sentences": len(rows), "techniques": len({i["right"] for i in rows}), "right_only_with": only, "mcnemar_exact_p": p,
                "reading": "no difference shown" if p >= .05 else "RAG helps" if only["rag"] > only["alone"] else "RAG harms",
                "search": {"right_technique_first": sum(i["candidates"][0]["id"] == i["right"] for i in rows),
                           "right_technique_among_ten": sum(i["right"] in [c["id"] for c in i["candidates"]] for i in rows)}}
        result[kind] = out
    return result


def prepare() -> tuple[list[dict], list[dict], int]:
    objects = json.loads(Path(MITRE_FILE).read_text(encoding="utf-8"))["objects"]
    retriever = MitreRetriever()
    items = questions(objects, retriever.techniques)
    removed = without(retriever, {normalize(i["text"]) for i in items})
    for item in items:
        item["candidates"] = [{"id": c["id"], "name": c["name"], "about": " ".join(re.sub(r"\(Citation:[^)]*\)|\[([^\]]*)\]\([^)]*\)", r"\1", c["description"]).split())[:240]}
                              for c in retriever.retrieve(item["text"], top_k=CANDIDATES, method="examples")]
    return objects, items, removed


def main() -> None:
    if (OUT / "summary.json").exists():
        raise SystemExit("Already run.")
    if "--live-approved" not in sys.argv:
        raise SystemExit("This sends about 40 requests to Gemini. Add --live-approved after the owner of the key has agreed.")
    objects, items, removed = prepare()
    OUT.mkdir(parents=True, exist_ok=True)
    saved = OUT / "answers.partial.jsonl"
    done = {(r["way"], r["batch"]): r for r in map(json.loads, saved.read_text(encoding="utf-8").splitlines())} if saved.exists() else {}
    generate = make_gemini_generator(max_calls=MAX_CALLS)
    jobs = [(w, b) for b in range(0, len(items), BATCH) for w in ("alone", "rag") if (w, b) not in done]

    def run(job: tuple[str, int]) -> dict:
        way, start = job
        batch = items[start:start + BATCH]
        for _ in range(2):  # one more try if the answer cannot be read
            raw = generate(prompt(batch, way == "rag"))
            answer = read(raw, len(batch))
            if answer:
                break
        return {"way": way, "batch": start, "answer": answer or ["UNREADABLE"] * len(batch), "raw": raw}

    with ThreadPoolExecutor(AT_ONCE) as pool, saved.open("a", encoding="utf-8") as file:
        for row in pool.map(run, jobs):
            file.write(json.dumps(row) + "\n")
            file.flush()
            done[row["way"], row["batch"]] = row
            print(row["way"], row["batch"], "answered", flush=True)
    for (way, start), row in done.items():
        for item, said in zip(items[start:start + BATCH], row["answer"]):
            item[way] = said
    known, successor = techniques_of(objects)
    result = judge(items, known, successor)
    summary = {"experiment": "rag_known_techniques_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "model": generate.model,
               "attack_version": "19.2", "sentences_taken_out_of_the_search": removed, "requests": generate.calls["calls"], "result": result}
    (OUT / "items.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
