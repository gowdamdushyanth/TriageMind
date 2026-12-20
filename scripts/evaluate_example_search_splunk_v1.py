"""Do Sigma's detection rules, used as examples, improve the ATT&CK search for typed incidents? (20 Dec 2026)

The earlier test (evaluate_example_search_sigma_v1.py) asked Sigma rules as questions. Here they become examples for the app,
so the questions must come from somewhere else: Splunk's public detection rules, each tagged with its ATT&CK technique.

Plan
- Questions: rules in detections/ (not deprecated) with at least one current technique and at least one text they look for.
  "form" = title and texts, as a person would fill in the New Incident page. "log" = the texts only.
- Rules that mention Sigma or Atomic Red Team are left out, because the app searches those two.
- Systems: A Sentence-BERT; B the hybrid; D the app until now (ATT&CK's examples and Atomic Red Team's commands);
  E = D plus the Sigma rules as further examples; F = E with equal weight for words and meaning (until now 0.3 and 0.7);
  G and H = E and F with a simpler sum: the four rankings (meaning and words, of descriptions and of examples) are added
  up directly instead of being ranked again in between.
- The rules are split in two halves by a hash of their ID. The first half chooses between D, E, F, G and H (MRR on "form").
  The second half is scored once.
- Known before this plan: on the first half only, I had also tried two other language models, other weights, score mixes and
  a trained classifier. Sigma's rules gave most of the gain (MRR 0.41 to 0.46). A second language model added at most 0.03
  and would be another download of 130 MB or more, so it is not part of the plan. The second half had not been scored.
- A hit is one of the rule's own techniques, exactly. A softer count accepts the same parent technique.
- Close copies: the second half is also scored without questions whose meaning is nearly the same as a Sigma rule's
  (cosine similarity 0.8 or more), in case two teams wrote the same rule.
- 95% intervals: 1,000 bootstrap samples of techniques (rules of one technique stay together).

Usage: python scripts/evaluate_example_search_splunk_v1.py [--download]    -> results/example_search_splunk_v1/
Source at a fixed version: splunk/security_content (Apache-2.0).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import evaluate_example_search_sigma_v1 as earlier  # noqa: E402
from src.retrieval import ranking  # noqa: E402
from src.retrieval.attack_examples import TECHNIQUE_ID, ExampleIndex, atomic_commands, sigma_questions  # noqa: E402
from src.triage.mitre_retrieval import MitreRetriever  # noqa: E402

OUT = ROOT / "results/example_search_splunk_v1"
SPLUNK = (ROOT / "data/datasets/splunk/security_content-1d523b347980.zip", "a2577e43d689c3b0ca9bc3c984e91fb347e6420b44f66c1e46955a68d05ceb8b",
          "https://codeload.github.com/splunk/security_content/zip/1d523b347980a00e43745917f99547c0a5b14911")
SYSTEMS = {"A": "Sentence-BERT", "B": "Hybrid", "D": "App until now: ATT&CK examples + attack commands",
           "E": "D + Sigma detection rules", "F": "E, words and meaning weighted equally", "G": "E, simple sum", "H": "F, simple sum"}
CANDIDATES = {"D": ("without", 0.7, False), "E": ("with", 0.7, False), "F": ("with", 0.5, False),
              "G": ("with", 0.7, True), "H": ("with", 0.5, True)}  # examples searched, weight of meaning, simple sum
EXAMPLE_WEIGHT, CLOSE = 0.9, 0.8
QUOTED = re.compile(r'"([^"\n]{3,200})"')
PROGRAM = re.compile(r'(?<![\w$"])([\w\\/:.*-]*\*[\w\\/:.*-]{3,}|[\w-]+\.(?:exe|dll|ps1|bat|vbs|js|sh|py|sys))(?![\w"])')


def splunk_questions(path: Path, known: set[str]) -> tuple[list[dict], dict[str, int]]:
    questions, left_out = [], {"no current technique": 0, "mentions Sigma or Atomic Red Team": 0, "looks for no text": 0}
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            parts = name.split("/")
            if not name.endswith(".yml") or parts[1] != "detections" or parts[2] == "deprecated":
                continue
            text = archive.read(name).decode("utf-8")
            rule = yaml.load(text, yaml.CSafeLoader)
            techniques = {str(t).upper() for t in rule.get("mitre_attack_id") or []} & known
            if not techniques:
                left_out["no current technique"] += 1
                continue
            if "sigma" in text.lower() or "atomic" in text.lower():
                left_out["mentions Sigma or Atomic Red Team"] += 1
                continue
            search = rule.get("search") or ""
            found = [s.strip() for s in QUOTED.findall(search)] + PROGRAM.findall(search)
            found = [TECHNIQUE_ID.sub(" ", s).strip() for s in dict.fromkeys(found)
                     if not re.fullmatch(r"%[\w%:/ .-]+|\$[\w.$]+\$?", s) and re.search(r"[A-Za-z]{3}", s)]
            if not found:
                left_out["looks for no text"] += 1
                continue
            title = re.sub(r"^(Detect|Detection of)\s+", "", TECHNIQUE_ID.sub(" ", rule["name"])).strip()
            log = "\n".join(found)
            questions.append({"id": rule["id"], "title": title, "techniques": sorted(techniques), "log": log, "form": f"{title}\n{log}"})
    return questions, left_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--download", action="store_true")
    download = parser.parse_args().download
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite {OUT}")
    started = time.perf_counter()
    splunk, sigma, atomic = (earlier.source(item, download) for item in (SPLUNK, earlier.SIGMA, earlier.ATOMIC))
    retriever = MitreRetriever()
    retriever.example_config_file = earlier.SEARCH_SETTINGS
    retriever.prepare_examples()
    if not retriever.has_attack_commands:
        raise SystemExit("The attack commands are missing.")
    ids, n = retriever._doc_ids, len(retriever._doc_ids)
    position = {t: i for i, t in enumerate(ids)}
    questions, left_out = splunk_questions(splunk, set(ids))
    rules = sigma_questions(sigma, set(ids))
    attack = [r for r in retriever._example_records if "source_ref" in r]
    commands = atomic_commands(atomic, set(ids))
    descriptions = [t["text"] for t in retriever.techniques]
    batches = [[r["query"] for r in attack], [text for _, text in commands], [r["form"] for r in rules]]
    vectors = [retriever._encode_documents(b) for b in batches]
    owners = [[[position[r["target_id"]]] for r in attack], [[position[t]] for t, _ in commands], [[position[t] for t in r["techniques"]] for r in rules]]
    indexes = {name: ExampleIndex([text for b in batches[:parts] for text in b] + descriptions, [o for group in owners[:parts] for o in group] + [[i] for i in range(n)],
                                  np.vstack([*vectors[:parts], retriever.embeddings]), n) for name, parts in (("without", 2), ("with", 3))}

    exact = {form: {s: np.empty(len(questions), int) for s in SYSTEMS} for form in ("form", "log")}
    parent = {form: {s: np.empty(len(questions), int) for s in SYSTEMS} for form in ("form", "log")}
    closest = np.empty(len(questions))
    for form in exact:
        encoded = retriever.encoder.encode([q[form] for q in questions], normalize_embeddings=True, convert_to_numpy=True,
                                           show_progress_bar=False, batch_size=64).astype(np.float32)
        if form == "form":
            closest = (encoded @ vectors[2].T).max(axis=1)
        for i, (q, vector) in enumerate(zip(questions, encoded)):
            meaning, words = retriever.embeddings @ vector, retriever._bm25_scores(q[form])
            semantic, lexical = ranking.ranks_from_scores(meaning), ranking.ranks_from_scores(words, positive_only=True)
            orders = {"A": np.argsort(semantic, kind="stable"), "B": ranking.hybrid_order(semantic, lexical, 0.7, ids)}
            found = {name: index.search(q[form], vector)[:2] for name, index in indexes.items()}
            for name, (examples, weight, simple) in CANDIDATES.items():
                if simple:
                    score = ranking.example_search_sum(meaning, words, *found[examples], weight, EXAMPLE_WEIGHT)
                else:
                    described = np.empty(n, dtype=np.uint16)
                    described[ranking.hybrid_order(semantic, lexical, weight, ids)] = np.arange(n, dtype=np.uint16)
                    score = ranking.example_search_scores(described, *found[examples], weight, EXAMPLE_WEIGHT, ids)
                orders[name] = np.lexsort((np.asarray(ids), -score))
            own = {position[t] for t in q["techniques"]}
            family = {t.split(".")[0] for t in q["techniques"]}
            same_parent = {i for i, t in enumerate(ids) if t.split(".")[0] in family}
            for name, order in orders.items():
                exact[form][name][i], parent[form][name][i] = earlier.first_hit(order, own), earlier.first_hit(order, same_parent)

    choosing = np.asarray([earlier.in_choosing_half(q["id"]) for q in questions])
    groups = np.asarray([q["techniques"][0] for q in questions])
    chosen = max(CANDIDATES, key=lambda s: (1 / exact["form"][s][choosing]).mean())
    test, fresh = ~choosing, ~choosing & (closest < CLOSE)

    def scores(block: dict, rows: np.ndarray) -> dict:
        return {form: {s: earlier.summary(r[rows]) for s, r in systems.items()} for form, systems in block.items()}

    top_five = {form: {s: (r <= 5).astype(float) for s, r in systems.items()} for form, systems in exact.items()}
    report = {
        "experiment": "example_search_splunk_v1", "plan": __doc__, "systems": SYSTEMS, "techniques": n,
        "rules": {"all": len(questions), "choosing_half": int(choosing.sum()), "test_half": int(test.sum()), "left_out": left_out,
                  "different_techniques": len({t for q in questions for t in q["techniques"]})},
        "examples": {"attack": len(attack), "commands": len(commands), "sigma_rules": len(rules)},
        "choosing_half": scores(exact, choosing), "chosen": chosen,
        "test_half": scores(exact, test), "test_half_same_parent": scores(parent, test),
        "test_half_without_close_copies": {"rules": int(fresh.sum()), **scores(exact, fresh)},
        "test_half_mrr_differences": {form: {f"{b} - {a}": earlier.mrr_difference(block[a][test], block[b][test], groups[test])
                                             for a, b in (("B", chosen), ("D", "E"), ("D", chosen), ("E", chosen)) if a != b} for form, block in exact.items()},
        # the same bootstrap on "found in the top five": 1/x is 1 for a hit and 0 for a miss when x is 1 or infinite
        "test_half_top_five_differences": {form: {f"{chosen} - {a}": earlier.mrr_difference(np.where(block[a][test] > 0, 1, np.inf), np.where(block[chosen][test] > 0, 1, np.inf), groups[test])
                                                  for a in ("B", "D") if a != chosen} for form, block in top_five.items()},
        "sources": {name: {"file": item[0].relative_to(ROOT).as_posix(), "sha256": item[1], "url": item[2]}
                    for name, item in (("splunk", SPLUNK), ("sigma", earlier.SIGMA), ("atomic", earlier.ATOMIC))},
        "seconds": round(time.perf_counter() - started)}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (OUT / "per_rule.csv").open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("rule_id,techniques,half,closest_sigma_rule," + ",".join(f"{form}_{s}" for form in exact for s in SYSTEMS) + "\n")
        for i, q in enumerate(questions):
            stream.write(",".join([q["id"], " ".join(q["techniques"]), "choosing" if choosing[i] else "test", f"{closest[i]:.3f}",
                                   *(str(exact[form][s][i]) for form in exact for s in SYSTEMS)]) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("plan", "sources", "systems")}, indent=1))


if __name__ == "__main__":
    main()
