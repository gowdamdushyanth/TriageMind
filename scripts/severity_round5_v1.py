"""Severity round 5: the 34 most extreme unused alerts, to test a stricter rule for Critical (prepared 26 Dec 2026).

Why: in round 4 the app called 38 alerts Critical and people agreed on 1. The rule asks for 100,000 returned bytes. In all
rounds so far, attack flows on an important service that returned at least 800,000 bytes were labelled Critical in 4 of 5
cases, and at least 1,000,000 bytes in 3 of 3. This cut-off was found by looking at the earlier ratings, so it needs new alerts.

Design, fixed before any of these flows was rated
  Flows     every flow of the official UNSW-NB15 test file that is an attack, on http, ftp, ftp-data, smtp, pop3 or ssh, with at
            least 800,000 returned bytes, a feature vector absent from the training file, and in no earlier severity or timed
            study. That is 34 flows: all there are, no sampling. Shuffled with seed 20261226.
  Ratings   as in round 4: reviewers 1 and 2 alone, the same guide and cards; reviewer 3 rates the disagreements blind; median.
            The reviewers are not told how the cases were chosen or what level is expected.
  Reported  level counts; the share labelled Critical at 800,000 and at 1,000,000 bytes (Wilson 95%); agreement; what the app says.
  Reading   for the rule "at least 800,000 bytes": "supported" if the lower end of the Wilson interval of its precision is at
            least 0.5; "partly supported" if the share itself is at least 0.5; otherwise "not supported". The same for 1,000,000.
  Limits    Every flow was chosen to be extreme. The round adds Critical examples and measures how often such an alert is
            Critical. It cannot show how many Critical alerts the rule misses, and its level counts do not describe real traffic.
            It is not pooled with round 4, whose result stays as it is.

Usage: python scripts/severity_round5_v1.py build | check | third | evaluate (once)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime

import pandas as pd

import severity_round4_v1 as r4

ROOT, SEED, CUT, HIGHER_CUT = r4.ROOT, 20261226, 800_000, 1_000_000
STUDIES = ROOT / "data/human_study_v1"
r4.PHASE, r4.PACK, r4.OUT = "round5", STUDIES / "severity_round5", ROOT / "results/human_study_v1/severity_round5"
r4.GUIDE_CHANGES = [(old, new.replace("For 80 cases, plan about 2–3 hours over one or two sittings.", "For 34 cases, plan about 1–1.5 hours.")
                     .replace("round4", "round5")) for old, new in r4.GUIDE_CHANGES]
README = """# Severity round 5: 34 new flows (coordinator)

1. Send reviewer 1 only `reviewer_1/severity_review_round5_reviewer_1.html`, and reviewer 2 only `reviewer_2/severity_review_round5_reviewer_2.html`. The guide is inside. They work alone.
2. Do not tell them how the cases were chosen or what level is expected.
3. Save the files they send back, unchanged, as `returned/reviewer_1_round5.csv` and `returned/reviewer_2_round5.csv`.
4. `python scripts/severity_round5_v1.py check`, then `python scripts/severity_round5_v1.py third`.
5. Send the form in `reviewer_3/` to the third person. Save their file as `returned/reviewer_3_round5.csv`.
6. `python scripts/severity_round5_v1.py evaluate`. It runs once.

Never send `PRIVATE_key.csv`, `PRIVATE_predictions.csv` or `manifest.json`. Never edit a returned file.
"""


def select() -> tuple[list[int], pd.DataFrame, pd.DataFrame]:
    train, test = pd.read_csv(r4.pack.TRAIN, low_memory=False), pd.read_csv(r4.pack.TEST, low_memory=False)
    features = [c for c in train.columns if c not in ("id", "label", "attack_cat")]
    vector = pd.util.hash_pandas_object(test[features], index=False)
    used = set()
    for path in sorted(STUDIES.glob("*/PRIVATE_key.csv")):
        table = pd.read_csv(path)
        if path.parent != r4.PACK and "official_test_id" in table:
            used |= set(table["official_test_id"].astype(int))
    seen = set(pd.util.hash_pandas_object(train[features], index=False)) | set(vector[test["id"].isin(used)])
    pool = test[~vector.isin(seen)].loc[lambda f: ~vector[f.index].duplicated()]
    flows = pool.loc[(pool["attack_cat"] != "Normal") & pool["service"].isin(r4.SERVICES) & (pool["dbytes"] >= CUT), "id"].tolist()
    random.Random(SEED).shuffle(flows)
    return flows, train, test.set_index("id")


def build() -> None:
    if r4.PACK.exists():
        raise FileExistsError(f"Refusing to overwrite {r4.PACK}")
    flows, train, by_id = select()
    cases = ["SEV-" + hashlib.sha256(f"{SEED}:{f}".encode()).hexdigest()[:10].upper() for f in flows]
    cards, guide = r4.make_cards(flows, cases, train, by_id)
    levels = r4.app_levels(flows, cases, by_id)
    paths = [r4.form(slot, cases, cards, guide) for slot in (1, 2)]
    (r4.PACK / "returned").mkdir()
    pd.DataFrame({"case_id": cases, "official_test_id": flows, "dataset_attack_cat": by_id.loc[flows, "attack_cat"].tolist(),
                  "service": by_id.loc[flows, "service"].tolist(), "dbytes": by_id.loc[flows, "dbytes"].tolist()}
                 ).to_csv(r4.PACK / "PRIVATE_key.csv", index=False)
    levels.to_csv(r4.PACK / "PRIVATE_predictions.csv", index=False)
    (r4.PACK / "COORDINATOR_README.md").write_text(README, encoding="utf-8")
    manifest = {"created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__, "cases": len(cases),
                "key_sha256": r4.sha256(r4.PACK / "PRIVATE_key.csv"), "predictions_sha256": r4.sha256(r4.PACK / "PRIVATE_predictions.csv"),
                "settings_sha256": {s: r4.sha256(ROOT / s) for s in r4.SETTINGS}, "forms_sha256": {p.name: r4.sha256(p) for p in paths}}
    (r4.PACK / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("built", r4.PACK, "with", len(cases), "cases")


def reading(critical: int, total: int) -> str:
    if not total:
        return "no labelled alerts"
    return "supported" if r4.wilson(critical, total)[0] >= 0.5 else "partly supported" if critical / total >= 0.5 else "not supported"


def evaluate() -> dict:
    if r4.OUT.exists():
        raise SystemExit(f"Already evaluated: {r4.OUT}")
    manifest = json.loads((r4.PACK / "manifest.json").read_text(encoding="utf-8"))
    if r4.sha256(r4.PACK / "PRIVATE_key.csv") != manifest["key_sha256"] or r4.sha256(r4.PACK / "PRIVATE_predictions.csv") != manifest["predictions_sha256"]:
        raise SystemExit("The key or the saved predictions changed after the forms were built")
    first, second, disputed = r4.first_two()
    one, two = r4.levels_of(first), r4.levels_of(second)
    three = r4.levels_of(r4.ratings(3, disputed)) if disputed else {}
    if disputed:
        r4.reviewer_ids((1, 2, 3))
    table = r4.key().join(pd.read_csv(r4.PACK / "PRIVATE_predictions.csv").set_index("case_id")["app_v6"])
    table["label"] = [one[c] if c not in three else r4.final_label(one[c], two[c], three[c]) for c in table.index]
    labelled = table[table["label"].notna()]
    rules = {}
    for cut in (CUT, HIGHER_CUT):
        part = labelled[labelled["dbytes"] >= cut]
        critical = int((part["label"] == "Critical").sum())
        rules[str(cut)] = {"critical": critical, "alerts": len(part), "wilson_95": r4.wilson(critical, len(part)) if len(part) else None,
                           "reading": reading(critical, len(part))}
    summary = {"experiment": "severity_round5_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__,
               "flows": len(table), "labelled": len(labelled), "exact_agreement_r1_r2": len(one) - len(disputed), "rated_by_r3": len(disputed),
               "agreement_r1_r2": r4.severity_agreement(first, second)[0],
               "level_counts": {level: int((labelled["label"] == level).sum()) for level in r4.SEVERITY_ORDER},
               "at_least_returned_bytes": rules, "app_levels": labelled["app_v6"].value_counts().to_dict(),
               "returned_sha256": {r4.returned(s).name: r4.sha256(r4.returned(s)) for s in (1, 2, 3) if r4.returned(s).exists()}}
    r4.OUT.mkdir(parents=True)
    (r4.OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    table.reset_index()[["case_id", "service", "dbytes", "app_v6", "label"]].to_csv(r4.OUT / "per_case.csv", index=False)
    print("levels:", summary["level_counts"], "| rules:", rules)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("build", "check", "third", "evaluate"))
    {"build": build, "check": r4.check, "third": r4.third, "evaluate": evaluate}[parser.parse_args().action]()
