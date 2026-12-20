"""Independent test of the frozen severity model on 150 new flows rated by people.

Why: the 300 rated flows were also used to fit the app's R(x) settings, so they cannot give an independent test.
These 150 flows were never rated and never used to fit the severity model.

Design, fixed on 19 Dec 2026 before any of these flows was scored or rated
  Flows      official UNSW-NB15 test file, de-duplicated, feature vectors absent from the training file, and not among
             the 340 flows already rated (pilot and main round). Seeded draw per dataset category (QUOTA).
             Categories in which the earlier raters found more High cases are drawn more often, because only 26 of
             the 300 earlier flows were High or Critical. The draw uses the dataset's category, no model output.
  Ratings    reviewers 1 and 2 rate all 150 flows alone, with the cards, guide and rubric of the 300-case round.
             Reviewer 3 rates every flow they disagree on with the same blank form and does NOT see their ratings.
             Final label = median of the three ratings; with one "not enough evidence" among the three, reviewer 3's
             level if they gave one, otherwise the flow has no label. Two "not enough evidence": no label.
  Model      configs/flow_risk_v3.json, the classifier and the component bounds, pinned by SHA-256 at build time.
             The evaluation refuses to run if any of them has changed. Nothing is fitted on these labels.
  Primary    macro-F1 over Low / Medium / High+ (High and Critical merged), 95% case bootstrap (2000).
  Compared   v2, the synopsis starting settings (flow_risk_v1), always Low. Paired bootstrap differences.
  Reading    "confirmed" if v3's macro-F1 is above both the starting settings and always Low with the 95% interval of
             each difference above 0. High+ recall and precision are reported with Wilson intervals, with no pass mark.
  Secondary  the same macro-F1 weighted to the equal category mix of the 300-case round; four classes; agreement.
  The evaluation writes one results folder and refuses a second run.

Usage
  python scripts/severity_fresh150_v1.py build
  python scripts/severity_fresh150_v1.py check          problems in the returned files (returned/reviewer_N_fresh150.csv)
  python scripts/severity_fresh150_v1.py third          writes reviewer 3's blind form for the disagreements
  python scripts/severity_fresh150_v1.py evaluate       the single evaluation, once all three files are back
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import prepare_severity_review_pack_v2 as pack  # noqa: E402
from evaluate_severity_final_labels_cv_v1 import macro_f1, report  # noqa: E402
from src.evaluation.agreement import SEVERITY_ORDER  # noqa: E402
from src.evaluation.flow_studies import check_severity_form, parse_severity_form, read_csv, severity_agreement  # noqa: E402

PHASE, SEED, BOOTSTRAPS = "fresh150", 20261219, 2000
QUOTA = {"Exploits": 45, "Generic": 25, "DoS": 20, "Normal": 14, "Fuzzers": 13, "Backdoor": 8, "Worms": 8,
         "Reconnaissance": 7, "Analysis": 5, "Shellcode": 5}
PACK = ROOT / "data/human_study_v1/severity_fresh150"
OUT = ROOT / "results/human_study_v1/severity_fresh150"
RATED = [ROOT / "data/human_study_v1/severity/PRIVATE_key.csv", ROOT / "data/human_study_v1/severity_v2_main300/PRIVATE_key.csv"]
PIPELINE = ROOT / "configs/flow_pipeline_v3.json"
RISK = {"v3": ROOT / "configs/flow_risk_v3.json", "v2": ROOT / "configs/flow_risk_v2.json",
        "initial": ROOT / "configs/flow_risk_v1.json"}
CLASSES = ("Low", "Medium", "High+")
GUIDE_CHANGES = [
    ("4. Do the **pilot** (40 cases) first, send it back, and **wait**. The main set (200 cases) comes after the pilot has been checked.",
     "4. There is one set of cases and no pilot. These are new cases: none of them was in an earlier form."),
    ("The pilot takes about 1–1.5 hours, the main set about 5–7 hours over several sittings.",
     "For 150 cases, plan about 3–5 hours over several sittings. Click **Download my answers** at the end of every sitting as a backup."),
    ("such as `reviewer_1_pilot.csv`", "such as `reviewer_1_fresh150.csv`"),
]
README = """# Severity: independent test on 150 new flows (coordinator)

1. Send reviewer 1 only `reviewer_1/severity_review_fresh150_reviewer_1.html`, and reviewer 2 only `reviewer_2/severity_review_fresh150_reviewer_2.html`. The guide is inside the form. They work alone and do not discuss cases.
2. Save the files they send back, unchanged, as `returned/reviewer_1_fresh150.csv` and `returned/reviewer_2_fresh150.csv`.
3. `python scripts/severity_fresh150_v1.py check`, then `python scripts/severity_fresh150_v1.py third`.
4. Send the form in `reviewer_3/` to a third person. It shows only the cases, never the first two ratings. Do not tell them what the others answered. Save their file as `returned/reviewer_3_fresh150.csv`.
5. `python scripts/severity_fresh150_v1.py evaluate`. It runs once.

Do not change `configs/flow_risk_v3.json`, the classifier or the bounds before step 5: the evaluation checks their hashes and stops if they changed. Never send `PRIVATE_key.csv`, `manifest.json` or any TriageMind output to a reviewer. Never edit a returned file; if `check` lists problems, send the file back to that reviewer.
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_files() -> dict[str, str]:
    config = json.loads(PIPELINE.read_text(encoding="utf-8"))
    paths = [PIPELINE, *RISK.values(), *(ROOT / p for p in config["artifacts"].values())]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in dict.fromkeys(paths)}


def select() -> tuple[list[int], pd.DataFrame, pd.DataFrame]:
    train, test = pd.read_csv(pack.TRAIN, low_memory=False), pd.read_csv(pack.TEST, low_memory=False)
    features = [c for c in train.columns if c not in ("id", "label", "attack_cat")]
    seen = set(pd.util.hash_pandas_object(train[features], index=False))
    vector = pd.util.hash_pandas_object(test[features], index=False)
    rated = {int(r["official_test_id"]) for p in RATED for r in read_csv(p)}
    seen |= set(vector[test["id"].isin(rated)])
    pool = test[~vector.isin(seen)].loc[lambda f: ~vector[f.index].duplicated()]
    rng, chosen = random.Random(SEED), []
    for category in sorted(QUOTA):
        chosen += rng.sample(sorted(pool.loc[pool["attack_cat"] == category, "id"].tolist()), QUOTA[category])
    rng.shuffle(chosen)
    if len(set(chosen)) != 150 or set(chosen) & rated:
        raise RuntimeError("Selection check failed")
    return chosen, train, test.set_index("id")


def form(slot: int, cases: list[str], cards: list[str], guide: str) -> Path:
    folder = PACK / f"reviewer_{slot}"
    folder.mkdir(parents=True)
    page = pack.page_html(f"Severity review · {len(cases)} cases · Reviewer {slot}", PHASE, slot, cards, cases, guide)
    for word in ("PRIVATE_key", "official_test_id", "risk score", "R(x)", "probability", "predicted", "C_A", "disagree"):
        if word in page:
            raise RuntimeError(f"Blinding check failed: {word!r}")
    if re.findall(r'data-case="(SEV-[0-9A-F]+)" data-field="factor"', page) != cases:
        raise RuntimeError("Case order check failed")
    path = folder / f"severity_review_{PHASE}_reviewer_{slot}.html"
    path.write_text(page, encoding="utf-8")
    return path


def make_cards(flows: list[int], cases: list[str], train: pd.DataFrame, by_id: pd.DataFrame) -> tuple[list[str], str]:
    normal = train[train["attack_cat"] == "Normal"]
    ordered = {f: np.sort(normal[f].to_numpy(float)) for f, _, _ in pack.FIELDS if f not in pack.CATEGORICAL}
    cards = [pack.card_html(i, len(flows), c, by_id.loc[f], normal, ordered, True)
             for i, (c, f) in enumerate(zip(cases, flows), start=1)]
    guide = pack.GUIDE_MD
    for old, new in GUIDE_CHANGES:
        if guide.count(old) != 1:
            raise RuntimeError(f"Guide text not found once: {old}")
        guide = guide.replace(old, new)
    return cards, pack.md_to_html(guide)


def build() -> None:
    if PACK.exists():
        raise FileExistsError(f"Refusing to overwrite {PACK}")
    flows, train, by_id = select()
    cases = ["SEV-" + hashlib.sha256(f"{SEED}:{f}".encode()).hexdigest()[:10].upper() for f in flows]
    cards, guide = make_cards(flows, cases, train, by_id)
    paths = [form(slot, cases, cards, guide) for slot in (1, 2)]
    (PACK / "returned").mkdir()
    pd.DataFrame({"case_id": cases, "official_test_id": flows, "dataset_attack_cat": [by_id.loc[f, "attack_cat"] for f in flows]}
                 ).to_csv(PACK / "PRIVATE_key.csv", index=False)
    (PACK / "COORDINATOR_README.md").write_text(README, encoding="utf-8")
    manifest = {"created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__, "quota": QUOTA, "seed": SEED,
                "frozen_sha256": frozen_files(), "key_sha256": sha256(PACK / "PRIVATE_key.csv"),
                "forms_sha256": {p.name: sha256(p) for p in paths}, "model_scores_computed_at_build": False}
    (PACK / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("built", PACK, "with", len(cases), "cases")


def returned(slot: int) -> Path:
    return PACK / "returned" / f"reviewer_{slot}_{PHASE}.csv"


def key() -> pd.DataFrame:
    return pd.read_csv(PACK / "PRIVATE_key.csv").set_index("case_id")


def ratings(slot: int, expected: list[str]) -> dict[str, dict]:
    if not returned(slot).exists():
        raise SystemExit(f"Not returned yet: {returned(slot)}")
    rows = read_csv(returned(slot))
    problems = check_severity_form(rows, expected)["errors"]
    if problems:
        raise SystemExit(f"Reviewer {slot}: {len(problems)} problem(s), first: {problems[:5]}")
    return parse_severity_form(rows, f"reviewer {slot}")


def levels_of(answers: dict[str, dict]) -> dict[str, str | None]:
    """Severity by case; None means "not enough evidence"."""
    return {c: v["severity"] if v["sufficiency"] == "SUFFICIENT" else None for c, v in answers.items()}


def reviewer_ids(slots: tuple[int, ...]) -> None:
    ids = [{r["reviewer_id"].strip().lower() for r in read_csv(returned(s))} for s in slots]
    if any(len(i) != 1 for i in ids) or len(set.union(*ids)) != len(slots):
        raise SystemExit(f"Each file needs one reviewer ID, different from the others: {ids}")


def first_two() -> tuple[dict, dict, list[str]]:
    cases = list(key().index)
    one, two = ratings(1, cases), ratings(2, cases)
    reviewer_ids((1, 2))
    a, b = levels_of(one), levels_of(two)
    return one, two, [c for c in cases if a[c] != b[c]]


def third() -> None:
    _, _, disputed = first_two()
    if not disputed:
        print("no disagreements; reviewer 3 is not needed")
        return
    table = key()
    train, test = pd.read_csv(pack.TRAIN, low_memory=False), pd.read_csv(pack.TEST, low_memory=False).set_index("id")
    cards, guide = make_cards([int(table.loc[c, "official_test_id"]) for c in disputed], disputed, train, test)
    print("wrote", form(3, disputed, cards, guide), "with", len(disputed), "cases")


def final_label(one: str | None, two: str | None, three: str | None) -> str | None:
    levels = sorted(SEVERITY_ORDER.index(v) for v in (one, two, three) if v is not None)
    if len(levels) == 3:
        return SEVERITY_ORDER[levels[1]]
    if len(levels) == 2:
        return SEVERITY_ORDER[levels[0]] if levels[0] == levels[1] else three
    return None


def wilson(hits: int, n: int) -> list[float] | None:
    if not n:
        return None
    z, p = 1.959964, hits / n
    centre, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float((centre - half) / (1 + z * z / n)), float((centre + half) / (1 + z * z / n))]


def predict(cases: list[str]) -> dict[str, np.ndarray]:
    from src.pipeline.flow_triage import FlowTriagePipeline, load_pipeline_config
    from src.risk.flow_components import FlowRiskScorer, load_bounds, load_flow_risk_config

    config = load_pipeline_config(PIPELINE)
    pipeline = FlowTriagePipeline(config, retriever=None, mapping_estimator=None, mitigation_index={})
    bounds = load_bounds(ROOT / config["artifacts"]["component_bounds"])
    scorers = {k: FlowRiskScorer(bounds, load_flow_risk_config(p)) for k, p in RISK.items()}
    test, table = pd.read_csv(pack.TEST, low_memory=False).set_index("id"), key()
    out = {k: [] for k in scorers}
    for case in cases:
        frame = pipeline.validate_row(test.loc[int(table.loc[case, "official_test_id"])].drop(["label", "attack_cat"]).to_dict())
        probabilities = dict(zip(pipeline.classes, map(float, pipeline.classifier.predict_proba(frame)[0])))
        for k, scorer in scorers.items():
            out[k].append(SEVERITY_ORDER.index(scorer.assess(frame.iloc[0].to_dict(), probabilities).severity))
    return {**{k: np.asarray(v) for k, v in out.items()}, "always_low": np.zeros(len(cases), int)}


def evaluate() -> dict:
    from sklearn.metrics import f1_score

    if OUT.exists():
        raise SystemExit(f"Already evaluated: {OUT}")
    manifest = json.loads((PACK / "manifest.json").read_text(encoding="utf-8"))
    if frozen_files() != manifest["frozen_sha256"] or sha256(PACK / "PRIVATE_key.csv") != manifest["key_sha256"]:
        raise SystemExit("The model, its settings or the key changed after the forms were built; this is no longer an independent test")
    first, second, disputed = first_two()
    one, two = levels_of(first), levels_of(second)
    three = levels_of(ratings(3, disputed)) if disputed else {}
    if disputed:
        reviewer_ids((1, 2, 3))
    labels = {c: one[c] if c not in three else final_label(one[c], two[c], three[c]) for c in one}
    cases = [c for c, v in labels.items() if v is not None]
    predicted, y4 = predict(cases), np.asarray([SEVERITY_ORDER.index(labels[c]) for c in cases])
    y = np.minimum(y4, 2)
    p3 = {k: np.minimum(v, 2) for k, v in predicted.items()}
    sample = np.random.default_rng(SEED).integers(0, len(y), (BOOTSTRAPS, len(y)))
    boot = {k: macro_f1(y, v, sample) for k, v in p3.items()}
    interval = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    category = key().loc[cases, "dataset_attack_cat"]
    weight = (1 / category.map(category.value_counts())).to_numpy()
    models = {}
    for k, v in p3.items():
        hits = int(((y == 2) & (v == 2)).sum())
        models[k] = {**report(y, [v], CLASSES), "macro_f1_95": interval(boot[k]),
                     "high_recall_wilson_95": wilson(hits, int((y == 2).sum())),
                     "high_precision_wilson_95": wilson(hits, int((v == 2).sum())),
                     "macro_f1_equal_category_mix": float(f1_score(y, v, labels=np.unique(y), average="macro", sample_weight=weight, zero_division=0))}
    differences = {f"v3 minus {k}": {"mean": float(np.mean(boot["v3"] - boot[k])), "interval": interval(boot["v3"] - boot[k])}
                   for k in ("v2", "initial", "always_low")}
    summary = {"experiment": "severity_fresh150_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__,
               "flows": len(one), "labelled": len(cases), "exact_agreement_r1_r2": len(one) - len(disputed), "rated_by_r3": len(disputed),
               "agreement_r1_r2": severity_agreement(first, second)[0],
               "class_counts": {n: int((y == i).sum()) for i, n in enumerate(CLASSES)}, "three_class": models,
               "macro_f1_paired_difference_95": differences,
               "four_class": {k: report(y4, [v], tuple(SEVERITY_ORDER)) for k, v in predicted.items()},
               "confirmed": all(differences[f"v3 minus {k}"]["interval"][0] > 0 for k in ("initial", "always_low")),
               "frozen_sha256": manifest["frozen_sha256"], "returned_sha256": {returned(s).name: sha256(returned(s)) for s in (1, 2, 3) if returned(s).exists()}}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    pd.DataFrame({"case_id": cases, "label": [labels[c] for c in cases], **{f"pred_{k}": [SEVERITY_ORDER[i] for i in v] for k, v in predicted.items()}}
                 ).to_csv(OUT / "per_case.csv", index=False)
    for k, m in models.items():
        print(f"{k:10s} macro-F1 {m['macro_f1']['mean']:.3f} {m['macro_f1_95']} High+ recall {m['recall_High+']['mean']}")
    print("confirmed:", summary["confirmed"], "| saved", OUT)
    return summary


def check() -> None:
    cases = list(key().index)
    for slot in (1, 2):
        if not returned(slot).exists():
            print(f"reviewer {slot}: not returned yet")
            continue
        problems = check_severity_form(read_csv(returned(slot)), cases)
        print(f"reviewer {slot}: {len(problems['errors'])} errors, {len(problems['warnings'])} warnings", problems["errors"][:10])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("build", "check", "third", "evaluate"))
    {"build": build, "check": check, "third": third, "evaluate": evaluate}[parser.parse_args().action]()
