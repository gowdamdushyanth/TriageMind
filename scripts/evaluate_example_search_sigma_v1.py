"""Does the example search also help on attacks that were not written by ATT&CK? (20 Dec 2026)

The procedure benchmark takes its questions from ATT&CK itself. This test uses Sigma detection rules instead: security
engineers wrote them to catch real attacks in logs, and tagged each one with its ATT&CK technique.

Plan, fixed before the first run:
- Questions: Sigma rules (rules/, rules-emerging-threats/, rules-threat-hunting/) with at least one current technique tag.
  "form" = the rule's title and the strings it looks for, as a person would fill in the New Incident page. "log" = the
  strings only. Strings from filters (normal activity) and all technique IDs are left out.
- Rules that mention Atomic Red Team are left out, because system D searches Atomic Red Team's commands.
- Systems: A Sentence-BERT; B the hybrid used until now; C B plus ATT&CK's real examples (configs/attack_example_search_v1.json);
  D the same as C plus the name and commands of every Atomic Red Team test, as further examples.
- The rules are split in two halves by a hash of their ID. The first half only chooses between C and D (MRR on "form").
  The second half is scored once for all four. No weight is changed.
- A hit is one of the rule's own techniques, exactly. A softer count accepts the same parent technique.
- 95% intervals: 1,000 bootstrap samples of techniques (rules of one technique stay together).

Added after the first run: --wording compares, on the choosing half only, two ways to write the app's search text: the title
and log lines as tested above, and the same with the labels the app used to add ("Incident title:", "Security logs:").

Usage: python scripts/evaluate_example_search_sigma_v1.py [--download] [--wording]    -> results/example_search_sigma_v1/
Sources at fixed versions: SigmaHQ/sigma (Detection Rule License) and redcanaryco/atomic-red-team (MIT).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval import ranking  # noqa: E402
from src.retrieval.attack_examples import ExampleIndex, atomic_commands, sigma_questions  # noqa: E402
from src.triage.mitre_retrieval import MitreRetriever  # noqa: E402

OUT = ROOT / "results/example_search_sigma_v1"
SIGMA = (ROOT / "data/datasets/sigma/sigma-5ba74f214919.zip", "629375dc7ec4601a468ac15cd44695c833498abd8ee32cda94277b04ebf30108",
         "https://codeload.github.com/SigmaHQ/sigma/zip/5ba74f214919cf937f1f1c37ea0044940913eca0")
ATOMIC = (ROOT / "data/datasets/atomic_red_team/index-a0e3f9bc69fe.yaml", "afa92a2c9b95b77d6ff0a318ae8000d9df04fc63101f87a7ac9fc6feb1fdf6f6",
          "https://raw.githubusercontent.com/redcanaryco/atomic-red-team/a0e3f9bc69fed2fd711bd1f1aa87a40c33482fe6/atomics/Indexes/index.yaml")
SEARCH_SETTINGS = ROOT / "configs/attack_example_search_v1.json"  # the app has newer ones since 20 Dec 2026
SYSTEMS = {"A": "Sentence-BERT", "B": "Hybrid (used until now)", "C": "Hybrid + ATT&CK examples", "D": "Hybrid + ATT&CK examples + attack commands"}
KS = (1, 3, 5, 10)


def source(item: tuple[Path, str, str], download: bool) -> Path:
    path, expected, url = item
    if not path.is_file():
        if not download:
            raise SystemExit(f"{path.relative_to(ROOT)} is missing. Run again with --download.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{path.name} is not the fixed version")
    return path


def first_hit(order: np.ndarray, wanted: set[int]) -> int:
    return next(i for i, d in enumerate(order.tolist(), 1) if d in wanted)


def summary(ranks: np.ndarray) -> dict[str, float]:
    return {**{f"recall_at_{k}": float((ranks <= k).mean()) for k in KS}, "mrr": float((1 / ranks).mean())}


def mrr_difference(a: np.ndarray, b: np.ndarray, groups: list[str], samples: int = 1000, seed: int = 20261220) -> dict[str, float]:
    """Mean of 1/rank for b minus a, with an interval from resampling whole techniques."""
    names, where = np.unique(groups, return_inverse=True)
    gain = 1 / b - 1 / a
    total, count = np.bincount(where, gain), np.bincount(where)
    draw = np.random.default_rng(seed).integers(0, len(names), (samples, len(names)))
    values = total[draw].sum(1) / count[draw].sum(1)
    return {"difference": float(gain.mean()), "low": float(np.quantile(values, .025)), "high": float(np.quantile(values, .975))}


def compare_wording() -> None:
    target = OUT / "wording.json"
    if target.exists():
        raise SystemExit(f"Refusing to overwrite {target}")
    retriever = MitreRetriever()
    retriever.example_config_file = SEARCH_SETTINGS
    questions = [q for q in sigma_questions(source(SIGMA, False), {t["id"] for t in retriever.techniques}) if in_choosing_half(q["id"])]
    texts = {"title_and_log": lambda q: q["form"], "with_labels": lambda q: f"Incident title: {q['form'].partition(chr(10))[0]}\nSecurity logs:\n{q['log']}"}
    result = {}
    for method in ("hybrid", "examples"):
        for name, text in texts.items():
            found = [[r["id"] for r in retriever.retrieve(text(q), top_k=len(retriever.techniques), method=method)] for q in questions]
            ranks = np.array([next((i for i, t in enumerate(order, 1) if t in q["techniques"]), 10**6) for order, q in zip(found, questions)])
            result[f"{method}, {name}"] = summary(ranks)
    target.write_text(json.dumps({"rules": len(questions), "half": "choosing", "results": result}, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))


def in_choosing_half(rule_id: str) -> bool:
    return int(hashlib.sha256(rule_id.encode()).hexdigest(), 16) % 2 == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--wording", action="store_true")
    args = parser.parse_args()
    download = args.download
    if args.wording:
        return compare_wording()
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite {OUT}")
    started = time.perf_counter()
    sigma, atomic = source(SIGMA, download), source(ATOMIC, download)
    retriever = MitreRetriever()
    retriever.example_config_file = SEARCH_SETTINGS
    retriever.prepare_examples()
    ids, n = retriever._doc_ids, len(retriever._doc_ids)
    position = {t: i for i, t in enumerate(ids)}
    questions = sigma_questions(sigma, set(ids))
    commands = atomic_commands(atomic, set(ids))
    weights = retriever._example_config

    attack = [r for r in retriever._example_records if "source_ref" in r]  # without the commands, which the app now loads too
    base = [r["query"] for r in attack]
    command_texts = [text for _, text in commands]
    with_commands = ExampleIndex(
        base + command_texts + [t["text"] for t in retriever.techniques],
        np.asarray([position[r["target_id"]] for r in attack] + [position[t] for t, _ in commands] + list(range(n))),
        np.vstack([retriever._encode_documents(base), retriever._encode_documents(command_texts), retriever.embeddings]), n)
    techniques = np.asarray([position[r["target_id"]] for r in attack] + list(range(n)))
    without = ExampleIndex(base + [t["text"] for t in retriever.techniques], techniques,
                           np.vstack([retriever._encode_documents(base), retriever.embeddings]), n)
    indexes = {"C": without, "D": with_commands}

    ranks = {form: {s: np.empty(len(questions), int) for s in SYSTEMS} for form in ("form", "log")}
    parents = {form: {s: np.empty(len(questions), int) for s in SYSTEMS} for form in ("form", "log")}
    for form in ranks:
        vectors = retriever.encoder.encode([q[form] for q in questions], normalize_embeddings=True, convert_to_numpy=True,
                                           show_progress_bar=False, batch_size=64).astype(np.float32)
        for i, (q, vector) in enumerate(zip(questions, vectors)):
            semantic = ranking.ranks_from_scores(retriever.embeddings @ vector)
            lexical = ranking.ranks_from_scores(retriever._bm25_scores(q[form]), positive_only=True)
            orders = {"A": np.argsort(semantic, kind="stable"), "B": ranking.hybrid_order(semantic, lexical, weights["semantic_weight"], ids)}
            description = np.empty(n, dtype=np.uint16)
            description[orders["B"]] = np.arange(n, dtype=np.uint16)
            for name, index in indexes.items():
                best, words, _, _ = index.search(q[form], vector)
                score = ranking.example_search_scores(description, best, words, weights["semantic_weight"], weights["example_weight"], ids)
                orders[name] = np.lexsort((np.asarray(ids), -score))
            exact = {position[t] for t in q["techniques"]}
            family = {t.split(".")[0] for t in q["techniques"]}
            same_parent = {i for i, t in enumerate(ids) if t.split(".")[0] in family}
            for name, order in orders.items():
                ranks[form][name][i], parents[form][name][i] = first_hit(order, exact), first_hit(order, same_parent)

    choosing = np.asarray([in_choosing_half(q["id"]) for q in questions])
    groups = np.asarray([q["techniques"][0] for q in questions])
    chosen = max(("C", "D"), key=lambda s: (1 / ranks["form"][s][choosing]).mean())
    report = {
        "experiment": "example_search_sigma_v1", "plan": __doc__, "systems": SYSTEMS, "techniques": n,
        "rules": {"all": len(questions), "choosing_half": int(choosing.sum()), "test_half": int((~choosing).sum()),
                  "different_techniques": len({t for q in questions for t in q["techniques"]})},
        "attack_examples": len(base), "attack_commands": len(commands),
        "choosing_half": {form: {s: summary(r[choosing]) for s, r in block.items()} for form, block in ranks.items()},
        "chosen": chosen,
        "test_half": {form: {s: summary(r[~choosing]) for s, r in block.items()} for form, block in ranks.items()},
        "test_half_same_parent": {form: {s: summary(r[~choosing]) for s, r in block.items()} for form, block in parents.items()},
        "test_half_differences": {form: {f"{b} - {a}": mrr_difference(block[a][~choosing], block[b][~choosing], groups[~choosing])
                                         for a, b in (("B", "C"), ("B", "D"), ("C", "D"), ("A", "C"))} for form, block in ranks.items()},
        "sources": {name: {"file": item[0].relative_to(ROOT).as_posix(), "sha256": item[1], "url": item[2]} for name, item in (("sigma", SIGMA), ("atomic", ATOMIC))},
        "seconds": round(time.perf_counter() - started)}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (OUT / "per_rule.csv").open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("rule_id,techniques,half," + ",".join(f"{form}_{s}" for form in ranks for s in SYSTEMS) + "\n")
        for i, q in enumerate(questions):
            stream.write(",".join([q["id"], " ".join(q["techniques"]), "choosing" if choosing[i] else "test",
                                   *(str(ranks[form][s][i]) for form in ranks for s in SYSTEMS)]) + "\n")
    print(json.dumps({k: report[k] for k in ("rules", "attack_examples", "attack_commands", "chosen", "choosing_half", "test_half", "test_half_differences")}, indent=1))


if __name__ == "__main__":
    main()
