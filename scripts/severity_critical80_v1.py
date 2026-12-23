"""Severity round 3: 80 new flows chosen to contain more serious cases, rated by people.

Why: only 4 of the 450 rated alerts are Critical, so the Critical level can be neither learned nor tested.

Design, fixed on 22 Dec 2026 before any of these flows was rated
  Flows      official UNSW-NB15 test file, de-duplicated, feature vectors absent from the training file, and not in any
             earlier severity form (first round, main round, fresh150). Seeded draw from four groups that are defined
             only by dataset fields and by the rubric's own picture of each level, never by a model output:
               A  45  attack flow, completed (state FIN), on http, ftp, ftp-data, smtp, pop3 or ssh, with at least
                      10,000 bytes returned, an FTP login or a response body of at least 10,000 bytes
                      (the rubric's picture of Critical)
               I  15  attack flow, not in A, whose source bytes or source packets lie above the 99th percentile of the
                      normal training flows (the rubric's "very intense traffic")
               B  10  attack flow, not in A or I, completed, on those services, 1,000 to 9,999 bytes returned
                      (the rubric's picture of High)
               C  10  any other flow of the pool, normal traffic included, so that not every case is serious
             Within a group the draw follows a fixed quota per dataset category (QUOTA). The cases are shuffled and
             the reviewers are not told how they were chosen.
  Ratings    as in fresh150: reviewers 1 and 2 rate all cases alone, with the same guide, rubric and cards; reviewer 3
             rates every disagreement on a blank form without seeing the first two ratings. Final label = median of
             the three; with one "not enough evidence" among them, reviewer 3's level; two of them: no label.
  Scores     the app's level and R(x) for every test flow were saved before this set was drawn
             (results/analyst_workload_v1/per_flow.csv.gz, pipeline v5). Its SHA-256 is recorded at build time and
             checked before the evaluation. Nothing is fitted on these labels here.
  Reported   level counts in total and per group; for the app's level, for R(x) with the app's weights and cut-offs,
             and for always Low: Critical recall and precision and High+ recall and precision (Wilson 95%),
             macro-F1 over Low / Medium / High+ (bootstrap 95%), and the four-level confusion matrix.
             The set is enriched with serious flows, so these numbers describe serious alerts, not the test file,
             and they are not pooled with the 150-alert test.
  Later use  the labels may be added to the 450 to learn and cross-validate a separate Critical level. That is a new
             experiment with its own plan.

Usage
  python scripts/severity_critical80_v1.py build
  python scripts/severity_critical80_v1.py check        problems in returned/reviewer_N_critical80.csv
  python scripts/severity_critical80_v1.py third        reviewer 3's blind form for the disagreements
  python scripts/severity_critical80_v1.py evaluate     the single evaluation, once all files are back
"""

from __future__ import annotations

import argparse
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
from severity_fresh150_v1 import final_label, levels_of, wilson  # noqa: E402
from src.evaluation.agreement import SEVERITY_ORDER  # noqa: E402
from src.evaluation.flow_studies import check_severity_form, parse_severity_form, read_csv, severity_agreement  # noqa: E402

PHASE, SEED, BOOTSTRAPS = "critical80", 20261223, 2000
QUOTA = {
    "A": {"Exploits": 30, "Generic": 7, "DoS": 6, "Fuzzers": 1, "Worms": 1},
    "I": {"Exploits": 6, "Fuzzers": 4, "DoS": 4, "Generic": 1},
    "B": {"Exploits": 6, "DoS": 2, "Generic": 1, "Backdoor": 1},
    "C": {"Normal": 3, "Reconnaissance": 1, "Analysis": 1, "Backdoor": 1, "Shellcode": 1, "Fuzzers": 1, "Generic": 1, "Exploits": 1},
}
SERVICES = {"http", "ftp", "ftp-data", "smtp", "pop3", "ssh"}
PACK = ROOT / "data/human_study_v1/severity_critical80"
OUT = ROOT / "results/human_study_v1/severity_critical80"
RATED = sorted((ROOT / "data/human_study_v1").glob("severity*/PRIVATE_key.csv"))
SCORES = ROOT / "results/analyst_workload_v1/per_flow.csv.gz"
RISK = ROOT / "configs/flow_risk_v5.json"
CLASSES = ("Low", "Medium", "High+")
GUIDE_CHANGES = [
    ("4. Do the **pilot** (40 cases) first, send it back, and **wait**. The main set (200 cases) comes after the pilot has been checked.",
     "4. There is one set of cases and no pilot. These are new cases: none of them was in an earlier form."),
    ("The pilot takes about 1–1.5 hours, the main set about 5–7 hours over several sittings.",
     "For 80 cases, plan about 2–3 hours over one or two sittings. Click **Download my answers** at the end of every sitting as a backup."),
    ("such as `reviewer_1_pilot.csv`", "such as `reviewer_1_critical80.csv`"),
]
README = """# Severity round 3: 80 new flows (coordinator)

1. Send reviewer 1 only `reviewer_1/severity_review_critical80_reviewer_1.html`, and reviewer 2 only `reviewer_2/severity_review_critical80_reviewer_2.html`. The guide is inside the form. They work alone and do not discuss cases.
2. Do not tell them how the cases were chosen or what levels are expected.
3. Save the files they send back, unchanged, as `returned/reviewer_1_critical80.csv` and `returned/reviewer_2_critical80.csv`.
4. `python scripts/severity_critical80_v1.py check`, then `python scripts/severity_critical80_v1.py third`.
5. Send the form in `reviewer_3/` to the third person. It shows only the cases, never the first two ratings. Save their file as `returned/reviewer_3_critical80.csv`.
6. `python scripts/severity_critical80_v1.py evaluate`. It runs once.

Never send `PRIVATE_key.csv`, `manifest.json` or any TriageMind output to a reviewer. Never edit a returned file; if `check` lists problems, send the file back to that reviewer.
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def groups(pool: pd.DataFrame, normal_train: pd.DataFrame) -> dict[str, pd.DataFrame]:
    attack = pool[pool["attack_cat"] != "Normal"]
    complete = attack[(attack["state"] == "FIN") & attack["service"].isin(SERVICES)]
    a = complete[(complete["dbytes"] >= 10_000) | (complete["is_ftp_login"] == 1) | (complete["response_body_len"] >= 10_000)]
    limit = {c: float(normal_train[c].quantile(0.99)) for c in ("sbytes", "spkts")}
    i = attack[((attack["sbytes"] > limit["sbytes"]) | (attack["spkts"] > limit["spkts"])) & ~attack.index.isin(a.index)]
    b = complete[(complete["dbytes"] >= 1_000) & (complete["dbytes"] < 10_000) & ~complete.index.isin(a.index.union(i.index))]
    c = pool[~pool.index.isin(a.index.union(i.index).union(b.index))]
    return {"A": a, "I": i, "B": b, "C": c}


def select() -> tuple[list[int], dict[int, str], pd.DataFrame, pd.DataFrame]:
    train, test = pd.read_csv(pack.TRAIN, low_memory=False), pd.read_csv(pack.TEST, low_memory=False)
    features = [c for c in train.columns if c not in ("id", "label", "attack_cat")]
    seen = set(pd.util.hash_pandas_object(train[features], index=False))
    vector = pd.util.hash_pandas_object(test[features], index=False)
    rated = {int(r["official_test_id"]) for p in RATED for r in read_csv(p)}
    seen |= set(vector[test["id"].isin(rated)])
    pool = test[~vector.isin(seen)].loc[lambda f: ~vector[f.index].duplicated()]
    rng, chosen, group_of = random.Random(SEED), [], {}
    for name, frame in groups(pool, train[train["attack_cat"] == "Normal"]).items():
        for category, n in sorted(QUOTA[name].items()):
            ids = rng.sample(sorted(frame.loc[frame["attack_cat"] == category, "id"].tolist()), n)
            chosen += ids
            group_of.update({i: name for i in ids})
    rng.shuffle(chosen)
    total = sum(sum(q.values()) for q in QUOTA.values())
    if len(set(chosen)) != total or set(chosen) & rated:
        raise RuntimeError("Selection check failed")
    return chosen, group_of, train, test.set_index("id")


def form(slot: int, cases: list[str], cards: list[str], guide: str) -> Path:
    folder = PACK / f"reviewer_{slot}"
    folder.mkdir(parents=True)
    page = pack.page_html(f"Severity review · {len(cases)} cases · Reviewer {slot}", PHASE, slot, cards, cases, guide)
    for word in ("PRIVATE_key", "official_test_id", "risk score", "R(x)", "probability", "predicted", "C_A", "disagree",
                 "Critical picture", "enriched", "group"):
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
    flows, group_of, train, by_id = select()
    cases = ["SEV-" + hashlib.sha256(f"{SEED}:{f}".encode()).hexdigest()[:10].upper() for f in flows]
    cards, guide = make_cards(flows, cases, train, by_id)
    paths = [form(slot, cases, cards, guide) for slot in (1, 2)]
    (PACK / "returned").mkdir()
    pd.DataFrame({"case_id": cases, "official_test_id": flows, "dataset_attack_cat": [by_id.loc[f, "attack_cat"] for f in flows],
                  "group": [group_of[f] for f in flows]}).to_csv(PACK / "PRIVATE_key.csv", index=False)
    (PACK / "COORDINATOR_README.md").write_text(README, encoding="utf-8")
    manifest = {"created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__, "quota": QUOTA, "seed": SEED,
                "excluded_keys": [str(p.relative_to(ROOT)).replace("\\", "/") for p in RATED],
                "scores_sha256": {str(SCORES.relative_to(ROOT)).replace("\\", "/"): sha256(SCORES),
                                  str(RISK.relative_to(ROOT)).replace("\\", "/"): sha256(RISK)},
                "key_sha256": sha256(PACK / "PRIVATE_key.csv"), "forms_sha256": {p.name: sha256(p) for p in paths}}
    (PACK / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("built", PACK, "with", len(cases), "cases:", {g: sum(v.values()) for g, v in QUOTA.items()})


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


def check() -> None:
    cases = list(key().index)
    for slot in (1, 2, 3):
        if not returned(slot).exists():
            print(f"reviewer {slot}: not returned yet")
            continue
        expected = cases if slot < 3 else first_two()[2]
        problems = check_severity_form(read_csv(returned(slot)), expected)
        print(f"reviewer {slot}: {len(problems['errors'])} errors, {len(problems['warnings'])} warnings", problems["errors"][:10])


def third() -> None:
    _, _, disputed = first_two()
    if not disputed:
        print("no disagreements; reviewer 3 is not needed")
        return
    table = key()
    train, test = pd.read_csv(pack.TRAIN, low_memory=False), pd.read_csv(pack.TEST, low_memory=False).set_index("id")
    cards, guide = make_cards([int(table.loc[c, "official_test_id"]) for c in disputed], disputed, train, test)
    print("wrote", form(3, disputed, cards, guide), "with", len(disputed), "cases")


def predictions(cases: list[str]) -> dict[str, np.ndarray]:
    """Four-level predictions saved before the draw: the app's level and R(x) with the app's cut-offs."""
    scores = pd.read_csv(SCORES).set_index("official_test_id")
    cut = json.loads(RISK.read_text(encoding="utf-8"))["severity_thresholds"]
    flows = key().loc[cases, "official_test_id"].astype(int)
    risk = scores.loc[flows, "risk_score"].to_numpy(float)
    formula = np.digitize(risk, [cut["low_medium"], cut["medium_high"], cut["high_critical"]])
    app = np.asarray([SEVERITY_ORDER.index(v) for v in scores.loc[flows, "severity"]])
    return {"app": app, "formula_app_weights": formula, "always_low": np.zeros(len(cases), int)}


def evaluate() -> dict:
    if OUT.exists():
        raise SystemExit(f"Already evaluated: {OUT}")
    manifest = json.loads((PACK / "manifest.json").read_text(encoding="utf-8"))
    now = {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in (SCORES, RISK)}
    if now != manifest["scores_sha256"] or sha256(PACK / "PRIVATE_key.csv") != manifest["key_sha256"]:
        raise SystemExit("The saved scores, the settings or the key changed after the forms were built")
    first, second, disputed = first_two()
    one, two = levels_of(first), levels_of(second)
    three = levels_of(ratings(3, disputed)) if disputed else {}
    if disputed:
        reviewer_ids((1, 2, 3))
    labels = {c: one[c] if c not in three else final_label(one[c], two[c], three[c]) for c in one}
    cases = [c for c, v in labels.items() if v is not None]
    y4 = np.asarray([SEVERITY_ORDER.index(labels[c]) for c in cases])
    y, predicted = np.minimum(y4, 2), predictions(cases)
    sample = np.random.default_rng(SEED).integers(0, len(y), (BOOTSTRAPS, len(y)))
    interval = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    table, models = key(), {}
    for name, p4 in predicted.items():
        p3 = np.minimum(p4, 2)
        crit, high = int(((y4 == 3) & (p4 == 3)).sum()), int(((y == 2) & (p3 == 2)).sum())
        models[name] = {**report(y, [p3], CLASSES), "macro_f1_95": interval(macro_f1(y, p3, sample)),
                        "critical_recall": [crit, int((y4 == 3).sum()), wilson(crit, int((y4 == 3).sum()))],
                        "critical_precision": [crit, int((p4 == 3).sum()), wilson(crit, int((p4 == 3).sum()))],
                        "high_plus_recall": [high, int((y == 2).sum()), wilson(high, int((y == 2).sum()))],
                        "high_plus_precision": [high, int((p3 == 2).sum()), wilson(high, int((p3 == 2).sum()))],
                        "four_level": report(y4, [p4], tuple(SEVERITY_ORDER))}
    by_group = pd.crosstab(table.loc[cases, "group"], pd.Series([labels[c] for c in cases], index=cases, name="label"))
    summary = {"experiment": "severity_critical80_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__,
               "flows": len(one), "labelled": len(cases), "exact_agreement_r1_r2": len(one) - len(disputed), "rated_by_r3": len(disputed),
               "agreement_r1_r2": severity_agreement(first, second)[0],
               "level_counts": {n: int((y4 == i).sum()) for i, n in enumerate(SEVERITY_ORDER)},
               "levels_by_group": by_group.to_dict(orient="index"), "models": models,
               "scores_sha256": manifest["scores_sha256"],
               "returned_sha256": {returned(s).name: sha256(returned(s)) for s in (1, 2, 3) if returned(s).exists()}}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    pd.DataFrame({"case_id": cases, "group": table.loc[cases, "group"].tolist(), "label": [labels[c] for c in cases],
                  **{f"pred_{k}": [SEVERITY_ORDER[i] for i in v] for k, v in predicted.items()}}).to_csv(OUT / "per_case.csv", index=False)
    print("levels:", summary["level_counts"])
    for name, m in models.items():
        print(f"{name:20s} Critical recall {m['critical_recall'][:2]} High+ recall {m['high_plus_recall'][:2]} macro-F1 {m['macro_f1_95']}")
    print("saved", OUT)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("build", "check", "third", "evaluate"))
    {"build": build, "check": check, "third": third, "evaluate": evaluate}[parser.parse_args().action]()
