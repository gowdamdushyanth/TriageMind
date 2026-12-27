"""Severity round 6: strong and medium-size replies, rated with a clear border between High and Critical (27 Dec 2026).

Why     The rounds contradict each other for replies between 100,000 and 800,000 bytes: in round 3 most such alerts were Critical, in
        round 4 none. The reviewers' guide explains this: its lines for High ("a service that answered, payload delivered") and for
        Critical ("a completed session and data returned") describe the same record. So the guide now has a border in plain words.
Border  High: harm is plausible, but the record does not show it. Critical: the record itself shows the effect. It follows public
        guidance: NIST SP 800-61 Rev. 2 (section 3.2.6) rates an incident by its effect on services and on information, and the US-CERT
        Federal Incident Notification Guidelines separate a data loss that is only suspected from data that has left a system. The
        guide names no number of bytes and does not say what level is expected.

Design, fixed before any of these flows was rated
  Flows     Attack flows with a completed session (state FIN or CON) on http, ftp, ftp-data, smtp, pop3 or ssh. The dataset replays the
            same attacks several times, so flows of the same category and service whose reply sizes differ by at most 0.2% count as one
            attack. Only attacks that no earlier severity round contained are used, one flow for each.
              strong   Exploits, Generic or Worms with at least 1,000,000 returned bytes. The official test file has no unused ones left, so
                       they come from the official training file. A seeded choice of 25.
              medium   Exploits or Worms with 400,000 to 799,999 returned bytes from the official test file: all there are.
            Shuffled together. Seed 20261227.
  Ratings   reviewers 1 and 2 alone, with the same cards as before and the guide with the border; reviewer 3 rates the disagreements
            blind; median. The reviewers are not told that there are two groups, how the cases were chosen or what level is expected.
  Reported  for each group: level counts and the share labelled Critical (Wilson 95%). Agreement of reviewers 1 and 2.
  Reading   for each group: "supported" if the lower end of the interval is at least 0.5; "partly supported" if the share is at least
            0.5; otherwise "not supported" (as in round 5).
  Then      strong tests the app's rule (800,000 bytes) on alerts from another file. If medium is "supported", the limit falls to
            400,000 bytes for alerts that the app itself calls Exploits or Worms. Otherwise the rule stays as it is.
  Limits    The classifier was trained on the training file, so the app's own answer is not scored for the strong group; only the rule's
            fields are used there. All flows were chosen for their large replies: the level counts do not describe real traffic. The
            guide changed, so this round is not pooled with the earlier ones.

Usage: python scripts/severity_round6_v1.py build | check | third | evaluate (once)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime

import pandas as pd

import severity_round4_v1 as r4

ROOT, SEED = r4.ROOT, 20261227
STUDIES = ROOT / "data/human_study_v1"
STRONG, MEDIUM, STRONG_FLOWS, SAME_ATTACK = 1_000_000, (400_000, 800_000), 25, 0.002
BORDER = """## High or Critical? Where the border is

Ask one question: **does the record show an effect, or only the chance of one?**

- **High**: harm is plausible, but the record does not show it. An attack reached a service that answered. A loss can be suspected, not seen.
- **Critical**: the record itself shows the effect. For example, an attack finished its session and far more data left an important service than normal use explains; or the activity spreads to many machines; or a service was very likely put out of action.

There is no fixed number. Compare the values with the normal values on the card. One large value is not enough if the rest of the card does not fit an attack that worked. Choose the level that the evidence supports; both answers are equally welcome.

This border follows public guidance. NIST SP 800-61 rates an incident by its effect on services and on information. The US-CERT notification guidelines separate a data loss that is only suspected from data that has left a system.

"""
AFTER_THE_LEVELS = "## Important: the category is not the severity"
README = """# Severity round 6 (coordinator)

1. Send reviewer 1 only `reviewer_1/severity_review_round6_reviewer_1.html`, and reviewer 2 only `reviewer_2/severity_review_round6_reviewer_2.html`. The guide is inside. They work alone.
2. Tell them that the guide has a new part, "High or Critical? Where the border is". Do not tell them how the cases were chosen or what level is expected.
3. Save the files they send back, unchanged, as `returned/reviewer_1_round6.csv` and `returned/reviewer_2_round6.csv`.
4. `python scripts/severity_round6_v1.py check`, then `python scripts/severity_round6_v1.py third`.
5. Send the form in `reviewer_3/` to the third person. Save their file as `returned/reviewer_3_round6.csv`.
6. `python scripts/severity_round6_v1.py evaluate`. It runs once.

Never send `PRIVATE_key.csv`, `PRIVATE_predictions.csv` or `manifest.json`. Never edit a returned file.
"""


def configure(cases: int) -> None:
    """Point the shared functions of round 4 to this round."""
    r4.PHASE, r4.PACK, r4.OUT = "round6", STUDIES / "severity_round6", ROOT / "results/human_study_v1/severity_round6"
    time = "1.5–2 hours over one or two sittings" if cases > 20 else f"{cases}–{2 * cases} minutes"  # the third person has only a few cases
    changes = [(old, new.replace("For 80 cases, plan about 2–3 hours over one or two sittings.", f"For {cases} cases, plan about {time}.")
                .replace("round4", "round6")) for old, new in ORIGINAL_CHANGES]
    r4.GUIDE_CHANGES = [*changes, (AFTER_THE_LEVELS, BORDER + AFTER_THE_LEVELS)]


ORIGINAL_CHANGES = list(r4.GUIDE_CHANGES)


def new_attacks(pool: pd.DataFrame, known: list[tuple[str, str, int]]) -> pd.DataFrame:
    """One flow of each attack in ``pool`` that is not in ``known``; adds the attacks it keeps to ``known``."""
    keep = []
    for name, category, service, size in pool.sort_values(["dbytes", "id"])[["attack_cat", "service", "dbytes"]].itertuples():
        if not any(c == category and s == service and abs(size - b) <= SAME_ATTACK * b for c, s, b in known):
            known.append((category, service, int(size)))
            keep.append(name)
    return pool.loc[keep]


def select() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The chosen flows (index ``test:ID`` or ``train:ID``, with their group) and the training file for the normal values."""
    train, test = pd.read_csv(r4.pack.TRAIN, low_memory=False), pd.read_csv(r4.pack.TEST, low_memory=False)
    features = [c for c in train.columns if c not in ("id", "label", "attack_cat")]
    used, rated_ids = set(), set()
    for path in sorted(STUDIES.glob("*/PRIVATE_key.csv")):
        table = pd.read_csv(path)
        if path.parent != r4.PACK and "official_test_id" in table:
            ids = set(table["official_test_id"].astype(int))
            used |= ids
            rated_ids |= ids if path.parent.name.startswith("severity") else set()
    vector = {name: pd.util.hash_pandas_object(f[features], index=False) for name, f in (("train", train), ("test", test))}
    known = list(test.loc[test["id"].isin(rated_ids), ["attack_cat", "service", "dbytes"]].itertuples(index=False, name=None))
    chosen = []
    for group, source, frame, seen, low, high, categories in (
            ("strong", "train", train, set(vector["test"]), STRONG, float("inf"), ("Exploits", "Generic", "Worms")),
            ("medium", "test", test, set(vector["train"]) | set(vector["test"][test["id"].isin(used)]), *MEDIUM, ("Exploits", "Worms"))):
        pool = frame[~vector[source].isin(seen) & frame["attack_cat"].isin(categories) & frame["service"].isin(r4.SERVICES) & frame["state"].isin(("FIN", "CON"))
                     & (frame["dbytes"] >= low) & (frame["dbytes"] < high)]
        pool = new_attacks(pool, known).assign(group=group, source=source)
        if group == "strong":
            pool = pool[pool["id"].isin(random.Random(SEED).sample(pool["id"].tolist(), STRONG_FLOWS))]
        chosen.append(pool)
    flows = pd.concat(chosen)
    flows.index = flows["source"] + ":" + flows["id"].astype(str)
    order = flows.index.tolist()
    random.Random(SEED).shuffle(order)
    return flows.loc[order], train


def app_answers(flows: pd.DataFrame) -> pd.DataFrame:
    """What the app says, saved before any rating. For the strong group the classifier has seen the flow, so it is not scored."""
    from src.pipeline.flow_triage import FlowTriagePipeline

    pipeline, rows = FlowTriagePipeline.from_defaults(load_retriever=False), []
    for name, flow in flows.iterrows():
        result = pipeline.triage(flow.drop(["label", "attack_cat", "group", "source"]).to_dict(), flow_id=name)
        rows.append({"level": result["severity"]["severity"], "possible_critical": bool(result["severity"].get("possible_critical")),
                     "predicted_category": result["attack_category"]["predicted"]})
    return pd.DataFrame(rows, index=flows.index)


def build() -> None:
    configure(0)
    if r4.PACK.exists():
        raise FileExistsError(f"Refusing to overwrite {r4.PACK}")
    flows, train = select()
    configure(len(flows))
    cases = ["SEV-" + hashlib.sha256(f"{SEED}:{name}".encode()).hexdigest()[:10].upper() for name in flows.index]
    cards, guide = r4.make_cards(list(flows.index), cases, train, flows)
    answers = app_answers(flows)
    paths = [r4.form(slot, cases, cards, guide) for slot in (1, 2)]
    (r4.PACK / "returned").mkdir()
    # -1: not in the official test file; the scripts that look for used test flows read this column as numbers
    pd.DataFrame({"case_id": cases, "flow": flows.index, "group": flows["group"].to_numpy(),
                  "official_test_id": [int(i) if s == "test" else -1 for i, s in zip(flows["id"], flows["source"])],
                  "dataset_attack_cat": flows["attack_cat"].to_numpy(), "service": flows["service"].to_numpy(),
                  "dbytes": flows["dbytes"].to_numpy()}).to_csv(r4.PACK / "PRIVATE_key.csv", index=False)
    answers.assign(case_id=cases).to_csv(r4.PACK / "PRIVATE_predictions.csv", index=False)
    (r4.PACK / "COORDINATOR_README.md").write_text(README, encoding="utf-8")
    manifest = {"created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__, "cases": len(cases),
                "groups": flows["group"].value_counts().to_dict(), "key_sha256": r4.sha256(r4.PACK / "PRIVATE_key.csv"),
                "predictions_sha256": r4.sha256(r4.PACK / "PRIVATE_predictions.csv"), "forms_sha256": {p.name: r4.sha256(p) for p in paths}}
    (r4.PACK / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("built", r4.PACK, manifest["groups"])


def third() -> None:
    _, _, disputed = r4.first_two()
    if not disputed:
        print("no disagreements; reviewer 3 is not needed")
        return
    flows, train = select()
    configure(len(disputed))
    names = r4.key().loc[disputed, "flow"].tolist()
    print("wrote", r4.form(3, disputed, *r4.make_cards(names, disputed, train, flows)), "with", len(disputed), "cases")


def reading(critical: int, total: int) -> str:
    if not total:
        return "no labelled alerts"
    return "supported" if r4.wilson(critical, total)[0] >= 0.5 else "partly supported" if critical / total >= 0.5 else "not supported"


def evaluate() -> dict:
    if r4.OUT.exists():
        raise SystemExit(f"Already evaluated: {r4.OUT}")
    manifest = json.loads((r4.PACK / "manifest.json").read_text(encoding="utf-8"))
    if any(r4.sha256(r4.PACK / f"PRIVATE_{n}.csv") != manifest[f"{n}_sha256"] for n in ("key", "predictions")):
        raise SystemExit("The key or the saved predictions changed after the forms were built")
    first, second, disputed = r4.first_two()
    one, two = r4.levels_of(first), r4.levels_of(second)
    three = r4.levels_of(r4.ratings(3, disputed)) if disputed else {}
    if disputed:
        r4.reviewer_ids((1, 2, 3))
    table = r4.key().join(pd.read_csv(r4.PACK / "PRIVATE_predictions.csv").set_index("case_id"))
    table["label"] = [one[c] if c not in three else r4.final_label(one[c], two[c], three[c]) for c in table.index]
    labelled, groups = table[table["label"].notna()], {}
    for group, part in labelled.groupby("group"):
        critical = int((part["label"] == "Critical").sum())
        groups[group] = {"alerts": len(part), "critical": critical, "wilson_95": r4.wilson(critical, len(part)), "reading": reading(critical, len(part)),
                         "level_counts": {level: int((part["label"] == level).sum()) for level in r4.SEVERITY_ORDER}}
    summary = {"experiment": "severity_round6_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__,
               "flows": len(table), "labelled": len(labelled), "exact_agreement_r1_r2": len(one) - len(disputed), "rated_by_r3": len(disputed),
               "agreement_r1_r2": r4.severity_agreement(first, second)[0], "groups": groups,
               "app_levels_medium": labelled.loc[labelled["group"] == "medium", "level"].value_counts().to_dict(),
               "returned_sha256": {r4.returned(s).name: r4.sha256(r4.returned(s)) for s in (1, 2, 3) if r4.returned(s).exists()}}
    r4.OUT.mkdir(parents=True)
    (r4.OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    table.reset_index()[["case_id", "group", "service", "dbytes", "level", "label"]].to_csv(r4.OUT / "per_case.csv", index=False)
    print(json.dumps(groups, indent=1))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("build", "check", "third", "evaluate"))
    configure(0)
    {"build": build, "check": r4.check, "third": third, "evaluate": evaluate}[parser.parse_args().action]()
