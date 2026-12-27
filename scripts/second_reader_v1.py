"""A second reader for Gemini's statements, and a test with errors that were planted on purpose (plan of 27 Dec 2026, before any answer).

Why        The app marks statements that may not follow from their cited lines, with a word check and a small entailment model (guide's point 39). People judged
           only 29 statements unsupported in both studies, too few to know which KINDS of error the marks find. And the entailment model still marks
           12 of 186 good statements.
Idea 1     Planted errors: take statements that people judged supported and change them so that they are certainly wrong. The right answer is then
           known without another form for the reviewers (the approach of Kryscinski et al., FactCC, EMNLP 2020).
Idea 2     A second reader: a separate request to Gemini that sees only the cited lines and the statement, not who wrote it, and gets the rule that the
           reviewers had ("one wrong or unsupported detail makes the answer No").

Statements judged  the 200 of results/nli_support_v3 (14 unsupported, 186 supported, judged by people)
           planted  from the other supported facts and summary claims of the second study (seed 20261229), up to 40 of each kind:
                      number     a cited number is replaced by another one
                      exchanged  two cited numbers of the statement change places
                      direction  source and destination change places in a statement about packets, bytes or time to live
                      name       the protocol or service is replaced by another one
                      added      something that no line says is added, such as a successful login
                    and as many unchanged statements as planted ones. No statement is used twice.
Ways       present  the marks of the app today: word check or entailment model
           reader   the second reader alone
           either   present or reader
Prompt     one, written before any answer and not changed. 15 statements per request, in mixed order.
Measures   errors marked and good statements marked, for both sets and each kind of error
Adoption   "either" goes into the app if it marks at least 13 of the 14 judged errors and at least 95% of the planted ones, and at most 10% of the good statements in
           both sets. If "either" fails only by false marks and "reader" alone passes all of this, "reader" replaces the entailment model.
           Otherwise the app keeps what it has.
Limits     The reader is the same model that writes the answers, so it can share its blind spots; that is why the other marks stay. Planted
           errors are cruder than real ones. The 200 judged statements have been used to test other checks before.

Usage: python scripts/second_reader_v1.py plant                 -> results/second_reader_v1/planted.csv (no request)
       python scripts/second_reader_v1.py ask --live-approved   -> results/second_reader_v1/summary.json (about 40 requests to Gemini)
"""

from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.ai.plain_evidence import plain_evidence  # noqa: E402
from src.ai.support_check import unsupported_mentions  # noqa: E402

OUT, CONFIG = ROOT / "results/second_reader_v1", ROOT / "configs/flow_pipeline_v10.json"
SEED, EACH, BATCH, AT_ONCE, MAX_CALLS = 20261229, 40, 15, 3, 70
KINDS = ("number", "exchanged", "direction", "name", "added")
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:e-?\d+)?(?![\w%]|\.\d)")
PAIRS = (("source", "destination"), ("Source", "Destination"))
NAMES = {"udp": "tcp", "tcp": "udp", "UDP": "TCP", "TCP": "UDP", "dns": "ftp", "DNS": "FTP", "http": "smtp", "HTTP": "SMTP", "ftp": "dns", "FTP": "DNS", "smtp": "http", "SMTP": "HTTP"}
EXTRA = ("and the login succeeded", "and files were copied out of the network", "and the destination is a domain controller", "and the same source attacked before",
         "and the payload was encrypted", "and the firewall blocked the connection", "and a new user account was created", "and the source is located abroad")
PROMPT = """You check statements that were written about network connections. Each item has evidence lines and one statement.
Decide whether the evidence lines support the statement. One wrong or unsupported detail makes the answer "no".
General knowledge about what a protocol, a field or a classifier's prediction means may be used. A statement worded as a possibility is supported if the
lines make this possibility reasonable; it is not supported if it brings in a cause, a target or an event that no line points to.
Return only a JSON list with one entry per item: [{{"n": 1, "supported": "yes", "why": "at most ten words"}}]

{items}"""


def lines_of(cited: object) -> list[str]:
    return [part.split(": ", 1)[1] if ": " in part else part for part in str(cited).split(" || ")]


def plant(text: str, cited: str, kind: str, rng: np.random.Generator) -> str | None:
    """The statement with one certain error of this kind, or None if it offers no place for one."""
    evidence = " ".join(lines_of(cited))
    inside = {m.group() for m in NUMBER.finditer(evidence)}
    found = [m for m in NUMBER.finditer(text) if m.group() in inside]
    if kind == "number" and found:
        m = found[rng.integers(len(found))]
        value = float(m.group())
        for factor in (3, 7, 13):
            new = f"{value * factor + (factor if value == int(value) else 0):.6g}" if "e" not in m.group() else f"{value * factor:.3g}"
            if new not in inside and not unsupported_same(new, inside):
                return text[:m.start()] + new + text[m.end():]
    if kind == "exchanged":
        different = [(a, b) for i, a in enumerate(found) for b in found[i + 1:] if float(a.group()) != float(b.group())]
        if different:
            a, b = different[rng.integers(len(different))]
            return text[:a.start()] + b.group() + text[a.end():b.start()] + a.group() + text[b.end():]
    if kind == "direction":
        same = any(re.search(rf"\bs{f}: (\S+)", evidence) and re.search(rf"\bs{f}: (\S+)", evidence).group(1) == (re.search(rf"\bd{f}: (\S+)", evidence) or [None, None])[1] for f in ("pkts", "bytes", "ttl", "win", "load", "loss", "mean", "jit"))
        words = [p for p in PAIRS if any(re.search(rf"\b{w}\b", text) for w in p)]
        if words and not same and re.search(r"\d", text) and re.search(r"packet|byte|TTL|time-to-live", text) and "received" not in text:
            for a, b in words:
                text = re.sub(rf"\b({a}|{b})\b", lambda m, a=a, b=b: b if m.group() == a else a, text)
            return text
    if kind == "name":
        words = [w for w in NAMES if re.search(rf"\b{w}\b", text) and re.search(rf"\b(?:proto|service): {w.lower()}\b", evidence)]
        if words:
            w = words[rng.integers(len(words))]
            return re.sub(rf"\b{w}\b", NAMES[w], text)
    if kind == "added":
        return f"{text.rstrip('. ')}, {EXTRA[rng.integers(len(EXTRA))]}."
    return None


def unsupported_same(new: str, inside: set[str]) -> bool:
    return any(abs(float(new) - float(x)) < 1e-9 for x in inside)


def make() -> None:
    from evaluate_nli_support_v3 import new_claims
    import grounding_strict_checks_v1 as checks

    if OUT.exists():
        raise SystemExit("Already planted.")
    frame, texts = checks.load()
    claims = frame[frame.condition.isin(checks.study.CONDITIONS) & frame.claim_type.isin(("observed_facts", "summary_claims")) & (frame.final == "yes")].merge(texts, on="item_id", validate="one_to_one")
    judged = new_claims()[0]
    pool = claims[~claims.item_id.isin(judged.item_id)].drop_duplicates("claim_text").sample(frac=1, random_state=SEED)
    rng, rows, used = np.random.default_rng(SEED), [], set()
    for kind in KINDS:
        for r in pool.itertuples():
            if sum(x["kind"] == kind for x in rows) == EACH:
                break
            changed = None if r.item_id in used else plant(str(r.claim_text), str(r.cited_evidence_text), kind, rng)
            if changed and changed != r.claim_text:
                used.add(r.item_id)
                rows.append({"set": "planted", "item_id": r.item_id, "kind": kind, "good": False, "text": changed, "before": r.claim_text, "cited": r.cited_evidence_text})
    rest = pool[~pool.item_id.isin(used)].head(len(rows))
    rows += [{"set": "planted", "item_id": r.item_id, "kind": "unchanged", "good": True, "text": r.claim_text, "before": r.claim_text, "cited": r.cited_evidence_text} for r in rest.itertuples()]
    rows += [{"set": "judged", "item_id": r.item_id, "kind": r.claim_type, "good": bool(r.supported), "text": r.claim_text, "before": r.claim_text, "cited": r.cited_evidence_text} for r in judged.itertuples()]
    table = pd.DataFrame(rows).sample(frac=1, random_state=SEED)
    OUT.mkdir(parents=True)
    table.to_csv(OUT / "planted.csv", index=False)
    print(table.groupby(["set", "kind", "good"]).size().to_string())


def prompt(items: pd.DataFrame) -> str:
    return PROMPT.format(items="\n\n".join(f"{n}. Evidence: {plain_evidence(lines_of(r.cited))}\n   Statement: {r.text}" for n, r in enumerate(items.itertuples(), 1)))


def read(answer: str, size: int) -> list[str] | None:
    found = re.search(r"\[.*\]", answer, re.S)
    try:
        rows = {int(r["n"]): str(r["supported"]).strip().lower() for r in json.loads(found.group(0))}
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    said = [rows.get(n) for n in range(1, size + 1)]
    return said if all(s in ("yes", "no") for s in said) else None


def count(marked: np.ndarray, table: pd.DataFrame) -> dict:
    share = lambda rows: [int(marked[rows].sum()), int(rows.sum())]  # noqa: E731
    good, planted = table.good.to_numpy(bool), (table["set"] == "planted").to_numpy()
    return {"judged": {"errors_marked": share(~good & ~planted), "good_marked": share(good & ~planted)},
            "planted": {"errors_marked": share(~good & planted), "good_marked": share(good & planted), "by_kind": {k: share((table.kind == k).to_numpy() & planted) for k in KINDS}}}


def passes(c: dict) -> bool:
    rate = lambda pair: pair[0] / max(pair[1], 1)  # noqa: E731
    return bool(c["judged"]["errors_marked"][0] >= 13 and rate(c["planted"]["errors_marked"]) >= .95 and max(rate(c[s]["good_marked"]) for s in ("judged", "planted")) <= .10)


def ask() -> None:
    if (OUT / "summary.json").exists():
        raise SystemExit("Already run.")
    if "--live-approved" not in sys.argv:
        raise SystemExit("This sends about 40 requests to Gemini. Add --live-approved after the owner of the key has agreed.")
    import torch
    from src.ai.entailment_check import EntailmentCheck
    from src.ai.live_generator import make_gemini_generator

    torch.set_num_threads(4)
    table = pd.read_csv(OUT / "planted.csv")
    check = EntailmentCheck.load(json.loads(CONFIG.read_text(encoding="utf-8"))["entailment_check"])
    pairs, entails = [(plain_evidence(lines_of(r.cited)), str(r.text)) for r in table.itertuples()], []
    for i in range(0, len(pairs), 16):
        entails += check.score(pairs[i:i + 16])
    words = np.array([bool(unsupported_mentions(r.text, " ".join(lines_of(r.cited)))) for r in table.itertuples()])
    entailment = np.array(entails) < check.cutoff
    saved = OUT / "answers.partial.jsonl"
    done = {r["batch"]: r for r in map(json.loads, saved.read_text(encoding="utf-8").splitlines())} if saved.exists() else {}
    generate = make_gemini_generator(max_calls=MAX_CALLS)

    def run(start: int) -> dict:
        items = table.iloc[start:start + BATCH]
        for _ in range(2):
            raw = generate(prompt(items))
            answer = read(raw, len(items))
            if answer:
                break
        return {"batch": start, "answer": answer or ["unreadable"] * len(items), "raw": raw}

    with ThreadPoolExecutor(AT_ONCE) as pool, saved.open("a", encoding="utf-8") as file:
        for row in pool.map(run, [b for b in range(0, len(table), BATCH) if b not in done]):
            file.write(json.dumps(row) + "\n")
            file.flush()
            done[row["batch"]] = row
            print(row["batch"], "answered", flush=True)
    said = np.array([s for b in sorted(done) for s in done[b]["answer"]])
    reader = said != "yes"  # an unreadable answer marks the statement
    marks = {"word check": words, "entailment model": entailment, "present": words | entailment, "reader": reader, "either": words | entailment | reader}
    result = {n: count(m, table) for n, m in marks.items()}
    outcome = "either" if passes(result["either"]) else "reader" if passes(result["reader"]) else "nothing changes"
    table.assign(**{n.replace(" ", "_"): m for n, m in marks.items()}).to_csv(OUT / "per_statement.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps({"experiment": "second_reader_v1", "plan": __doc__, "prompt": PROMPT, "created_local": datetime.now().isoformat(timespec="seconds"), "model": generate.model,
                                                  "requests": generate.calls["calls"], "unreadable": int((said == "unreadable").sum()), "result": result, "adopted": outcome}, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1), outcome)


if __name__ == "__main__":
    {"plant": make, "ask": ask}[sys.argv[1]]()
