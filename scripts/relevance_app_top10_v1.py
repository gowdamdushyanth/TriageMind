"""ATT&CK relevance of the app's current technique lists, down to rank 10 (23 Dec 2026).

Why: the relevance study (data/human_study_v1/relevance) rated the top 5 techniques of the study pipeline (v3 cards) for 60
flows. Two numbers could therefore not be measured: Recall@10 for network alerts (nobody rated ranks 6 to 10), and the
retrieval of the app's current pipeline (v6, the blended classifier's cards), whose lists contain techniques nobody rated;
those count as wrong today.

build     the app's pipeline (configs/flow_pipeline_v6.json) ranks the ATT&CK techniques for the same 60 flows, top 10, with
          its own evidence card and ranking (checked: the first 5 equal the candidates the app shows). Every (flow,
          technique) pair that the relevance study did not rate goes into a blank form, in the format of that study (same
          cases file, scale 0 not relevant, 1 partly, 2 clearly relevant). The lists are saved before any rating.
check     problems in returned/reviewer_N_relevance.csv
evaluate  (once) with the study's ratings and the new ones: for the app's lists, Recall@1, @3, @5, @10 and MRR, both over the
          flows with a relevant technique and over all 60, for "relevant" = both reviewers at least 1 (strict) or either
          (lenient); 95% bootstrap intervals over flows (2,000 draws, seed 20261223). Agreement: Cohen's kappa on the new items.

Usage: python scripts/relevance_app_top10_v1.py build | check | evaluate
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from evaluate_flow_retrieval_queries_v1 import CORPUS, FORM_FIELDS, KEY, RULES, STUDY, TEST, clean_definition  # noqa: E402
from src.evaluation.agreement import cohen_kappa  # noqa: E402
from src.evaluation.flow_studies import parse_relevance_form, read_csv  # noqa: E402

PACK, OUT = ROOT / "data/human_study_v1/relevance_app_top10_v1", ROOT / "results/human_study_v1/relevance_app_top10_v1"
APP_CONFIG = ROOT / "configs/flow_pipeline_v6.json"
TOP, SEED, DRAWS = 10, 20261223, 2000


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def app_rankings() -> tuple[list[str], dict[str, list[str]], dict[str, str]]:
    from src.pipeline.flow_triage import FlowTriagePipeline, format_flow_evidence_card

    key = pd.read_csv(KEY).set_index("case_id")
    cases = [row["case_id"] for row in read_csv(STUDY / "relevance_cases.csv")]
    test = pd.read_csv(TEST, low_memory=False).set_index("id")
    pipeline = FlowTriagePipeline.from_defaults(config_path=APP_CONFIG)
    retriever = pipeline.retriever
    names = {t["id"]: t["name"] for t in retriever.techniques}
    rankings = {}
    for case in cases:
        row = test.loc[int(key.loc[case, "official_test_id"])].drop(["label", "attack_cat"]).to_dict()
        report = pipeline.triage(row, flow_id=case)
        frame = pipeline.validate_row(row)
        probabilities = dict(zip(pipeline.classes, pipeline.classifier.predict_proba(frame)[0]))
        card = format_flow_evidence_card(frame.iloc[0].to_dict(), pipeline.feature_names, report["attack_category"]["predicted"],
                                         report["severity"]["components"]["P_A"])
        ranked = [r["id"] for r in retriever.retrieve("\n".join(card), top_k=TOP + 5, method=pipeline.retrieval_method)
                  if retriever.verify_technique_id(r["id"])][:TOP]
        shown = [c["technique_id"] for c in report["mitre_candidates"]]
        if ranked[:len(shown)] != shown or abs(1 - probabilities["Normal"] - report["severity"]["components"]["P_A"]) > 1e-5:  # the report rounds to 6 decimals
            raise RuntimeError(f"{case}: the top-10 list does not start with the app's own candidates")
        rankings[case] = ranked
    return cases, rankings, names


def study_ratings() -> tuple[dict, dict]:
    return (parse_relevance_form(read_csv(STUDY / "reviewer_1_relevance.csv"), "reviewer 1"),
            parse_relevance_form(read_csv(STUDY / "reviewer_2_relevance.csv"), "reviewer 2"))


def build() -> None:
    if PACK.exists():
        raise FileExistsError(f"Refusing to overwrite {PACK}")
    cases, rankings, names = app_rankings()
    r1, _ = study_ratings()
    pairs = sorted({(c, t) for c in cases for t in rankings[c] if (c, t) not in r1})
    random.Random(SEED).shuffle(pairs)
    rows = [{"item_id": f"T10-{i + 1:05d}", "case_id": c, "technique_id": t, "technique_name": names[t], "reviewer_id": "",
             "relevance": "", "comment": ""} for i, (c, t) in enumerate(pairs)]
    PACK.mkdir(parents=True)
    (PACK / "returned").mkdir()
    for reviewer in (1, 2):
        with (PACK / f"reviewer_{reviewer}_relevance.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FORM_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    (PACK / "relevance_cases.csv").write_bytes((STUDY / "relevance_cases.csv").read_bytes())
    wanted, texts = sorted({t for _, t in pairs}), {}
    for obj in json.loads(CORPUS.read_text(encoding="utf-8"))["objects"]:
        if obj.get("type") != "attack-pattern" or obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        for ref in obj.get("external_references", []):
            if ref.get("source_name") == "mitre-attack" and ref.get("external_id") in wanted:
                texts.setdefault(ref["external_id"], (obj.get("name", ""), obj.get("description", ""), ref.get("url", "")))
    lines = ["# ATT&CK technique definitions for this relevance form", "",
             f"Official MITRE ATT&CK Enterprise text for the {len(wanted)} techniques in this form, copied from the local copy of ATT&CK.", ""]
    for t in wanted:
        name, text, url = texts.get(t, (names[t], "", ""))
        lines += [f"## {t} {name}", "", clean_definition(text), "", url, ""]
    (PACK / "TECHNIQUE_DEFINITIONS.md").write_text("\n".join(lines), encoding="utf-8")
    (PACK / "PRIVATE_app_rankings.json").write_text(json.dumps(rankings, indent=1), encoding="utf-8")
    (PACK / "COORDINATOR_README.md").write_text(
        "# ATT&CK relevance, app lists to rank 10 (coordinator)\n\n"
        f"{len(rows)} (flow, technique) pairs that nobody has rated yet. Same task and scale as the first relevance form.\n\n"
        "1. Give each reviewer their CSV file, `relevance_cases.csv` (what each flow shows) and `TECHNIQUE_DEFINITIONS.md`.\n"
        "   Best: the two reviewers of the first relevance form. They work alone.\n"
        "2. For each row: reviewer_id, and relevance 0 (not relevant), 1 (partly) or 2 (clearly relevant) to that flow; a comment if useful.\n"
        "3. Save the files, unchanged, as `returned/reviewer_1_relevance.csv` and `returned/reviewer_2_relevance.csv`.\n"
        "4. `python scripts/relevance_app_top10_v1.py check`, then `python scripts/relevance_app_top10_v1.py evaluate` (runs once).\n\n"
        "Do not tell the reviewers the rank of a technique or which system proposed it. Never send `PRIVATE_app_rankings.json`.\n",
        encoding="utf-8")
    manifest = {"created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__, "items": len(rows),
                "app_config_sha256": sha256(APP_CONFIG), "rankings_sha256": sha256(PACK / "PRIVATE_app_rankings.json"),
                "form_sha256": sha256(PACK / "reviewer_1_relevance.csv")}
    (PACK / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    per_rank = [sum((c, rankings[c][k]) in set(pairs) for c in cases if len(rankings[c]) > k) for k in range(TOP)]
    print(f"built {PACK}: {len(rows)} pairs to rate, {len(wanted)} techniques; unrated per rank 1-10: {per_rank}")


def returned(slot: int) -> Path:
    return PACK / "returned" / f"reviewer_{slot}_relevance.csv"


def new_ratings(slot: int) -> dict:
    expected = {(r["case_id"], r["technique_id"]) for r in read_csv(PACK / "reviewer_1_relevance.csv")}
    rows = read_csv(returned(slot))
    if {(r["case_id"], r["technique_id"]) for r in rows} != expected or len(rows) != len(expected):
        raise SystemExit(f"Reviewer {slot}: the rows are not the form's rows")
    return parse_relevance_form(rows, f"reviewer {slot}")


def check() -> None:
    for slot in (1, 2):
        if not returned(slot).exists():
            print(f"reviewer {slot}: not returned yet")
            continue
        try:
            print(f"reviewer {slot}: complete, {len(new_ratings(slot))} items")
        except Exception as error:  # noqa: BLE001
            print(f"reviewer {slot}: {error}")


def evaluate() -> dict:
    if OUT.exists():
        raise SystemExit(f"Already evaluated: {OUT}")
    manifest = json.loads((PACK / "manifest.json").read_text(encoding="utf-8"))
    if sha256(PACK / "PRIVATE_app_rankings.json") != manifest["rankings_sha256"]:
        raise SystemExit("The saved lists changed after the form was built")
    n1, n2 = new_ratings(1), new_ratings(2)
    s1, s2 = study_ratings()
    one, two = {**s1, **n1}, {**s2, **n2}
    rankings = json.loads((PACK / "PRIVATE_app_rankings.json").read_text(encoding="utf-8"))
    cases = list(rankings)
    rng = np.random.default_rng(SEED)
    sample = rng.integers(0, len(cases), (DRAWS, len(cases)))
    results = {}
    for rule, test in RULES.items():
        relevant = {c: {t for (case, t) in set(one) & set(two) if case == c and test(one[(case, t)], two[(case, t)])} for c in cases}
        hit = {k: np.asarray([bool(set(rankings[c][:k]) & relevant[c]) for c in cases], float) for k in (1, 3, 5, 10)}
        rr = np.asarray([next((1 / (i + 1) for i, t in enumerate(rankings[c]) if t in relevant[c]), 0.0) for c in cases])
        has = np.asarray([bool(relevant[c]) for c in cases])
        block = {"flows_with_a_relevant_technique": int(has.sum())}
        for name, values in [*((f"recall_at_{k}", v) for k, v in hit.items()), ("mrr", rr)]:
            conditional = [float(values[s][has[s]].mean()) for s in sample if has[s].any()]
            overall = values[sample].mean(axis=1)
            block[name] = {"over_flows_with_a_relevant_technique": float(values[has].mean()) if has.any() else None,
                           "ci95": [float(np.percentile(conditional, 2.5)), float(np.percentile(conditional, 97.5))],
                           "over_all_flows": float(values.mean()), "over_all_ci95": [float(np.percentile(overall, 2.5)), float(np.percentile(overall, 97.5))]}
        results[rule] = block
    keys = sorted(n1)
    summary = {"experiment": "relevance_app_top10_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__,
               "flows": len(cases), "new_items": len(keys), "kappa_new_items": cohen_kappa([str(n1[k]) for k in keys], [str(n2[k]) for k in keys], ("0", "1", "2")),
               "app_pipeline": results, "returned_sha256": {returned(s).name: sha256(returned(s)) for s in (1, 2)}}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({r: {k: v for k, v in b.items() if k in ("flows_with_a_relevant_technique", "recall_at_5", "recall_at_10")} for r, b in results.items()}, indent=1))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("build", "check", "evaluate"))
    {"build": build, "check": check, "evaluate": evaluate}[parser.parse_args().action]()
