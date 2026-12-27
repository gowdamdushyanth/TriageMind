"""How many alerts does an analyst have to open if alerts that look the same are checked as a group? (27 Dec 2026)

Asked by the guide (points 41 and 42): less work for analysts without less safety. 57.6% of the official test flows go to an analyst, mostly
because no ATT&CK technique is sure enough, and many of these alerts are nearly the same. Grouping such alerts is an established remedy
(Julisch 2003; Inam et al. 2025). The rule is in src/pipeline/alert_groups.py. The decisions of the app do not change.

What was known before this plan (training file only, with held-out predictions; the test file was not opened)
  Queue      122,020 training alerts that the app does not close as normal traffic, 1,029 groups.
  Compared   opening 3, 5, 8 or 10 alerts of a group, spread over the classifier's chance of an attack, and splitting a group with mixed
             answers in the middle of this order or at the field that separates the answers best; also random picks without splitting.
  Choice     the fewest opened alerts among the ways that closed no attack by mistake: 10 alerts, split in the middle. It opened 16.2%.

Test (official test file, once)
  Queue      the 47,401 alerts that the app sends to an analyst (results/analyst_workload_v1/per_flow.csv.gz).
  Analyst    simulated: the answer for an opened alert is the dataset's label, attack or normal. A second simulation gives a wrong answer
             for 5%, 10% or 20% of the opened alerts at random (five repeats, seed 20261227), beside opening every alert with the same errors.
  Measures   alerts opened; attacks closed by mistake because of the group's answer; normal flows that get the answer "attack" from their
             group; groups at the start and at the end; share of alerts in a finished group whose attack type is the group's most common one.
  Compared   the same way of checking with (1) only identical flows in a group, (2) one group per predicted category, (3) as many random
             groups as the rule makes.
  Batches    the queue in random order cut into files of 100, 500, 1,000 and 5,000 alerts: how many alerts are opened then?
  Reading    the app offers the grouped queue if at most half of the queue is opened and at most 0.1% of its attacks are closed by mistake.
  Limit      the official file has no times and repeats some attacks many times. A real analyst can be wrong, and the benefit for real people
             has not been measured.

Usage: python -I scripts/evaluate_alert_groups_v1.py training   the figures above, on the training file
       python -I scripts/evaluate_alert_groups_v1.py test       once -> results/alert_groups_v1/summary.json
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model_file import load_beside  # noqa: E402
from src.pipeline.alert_groups import OPEN, group_numbers, next_step  # noqa: E402

OUT, MODEL = ROOT / "results/alert_groups_v1", ROOT / "models/unsw_nb15_blend_v3"
FILES = {n: ROOT / f"data/datasets/unsw_nb15/UNSW_NB15_{n}ing-set.csv" for n in ("train", "test")}
HELD_OUT, APP = ROOT / "results/unsw_classifier_selection_v3/training_held_out_scores.npz", ROOT / "results/analyst_workload_v1/per_flow.csv.gz"
SEED, REPEATS, ERRORS, BATCHES = 20261227, 5, (0.05, 0.10, 0.20), (100, 500, 1_000, 5_000)


def members(numbers: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(numbers, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(numbers[order])) + 1)


def review(groups: list[np.ndarray], chance: np.ndarray, attack: np.ndarray, answer: np.ndarray, most: int = OPEN, close_unopened: bool = True) -> dict:
    """Goes through the queue as the app does. ``answer``: what the analyst says about each alert if it is opened."""
    known: dict[int, bool] = {}
    said, final = np.zeros(len(attack), bool), []
    for group in groups:
        todo = [group]
        while todo:
            step, parts = next_step(todo[-1], chance, known, most, close_unopened)
            if step == "open":
                known.update((int(a), bool(answer[a])) for a in parts[0])
                continue
            todo.pop()
            if step == "split":
                todo += parts
                continue
            rows = parts[0]
            own = np.array([known.get(int(a), -1) for a in rows])
            said[rows] = np.where(own >= 0, own == 1, own[own >= 0][0] == 1)
            final.append(rows)
    opened = np.zeros(len(attack), bool)
    opened[list(known)] = True
    wrong_closed, wrong_attack = attack & ~said, ~attack & said
    return {"alerts": len(attack), "opened": int(opened.sum()), "opened_share": float(opened.mean()), "groups_at_the_start": len(groups), "groups_at_the_end": len(final),
            "attacks_closed_by_mistake": int(wrong_closed.sum()), "attacks_closed_by_mistake_share": float(wrong_closed.sum() / max(attack.sum(), 1)),
            "of_these_never_opened": int((wrong_closed & ~opened).sum()),
            "normal_called_attack": int(wrong_attack.sum()), "normal_called_attack_share": float(wrong_attack.sum() / max((~attack).sum(), 1)), "_final": final}


def shown(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "_final"}


def queue(name: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The waiting alerts, their predicted category and the classifier's chance of an attack."""
    flows, model = pd.read_csv(FILES[name], low_memory=False), load_beside(MODEL / "classifier.joblib")
    classes = np.asarray(model.classes_)
    normal = int(np.flatnonzero(classes == "Normal")[0])
    if name == "train":
        p = np.load(HELD_OUT)["probabilities"].astype(float) * model.factors
        p /= p.sum(axis=1, keepdims=True)
        tau = json.loads((MODEL / "metadata.json").read_text(encoding="utf-8"))["abstention_threshold"]
        keep = ~((p.argmax(axis=1) == normal) & (p.max(axis=1) >= tau))
    else:
        model.set_threads(8)
        p = np.asarray(model.predict_proba(flows[list(model.feature_names_in_)]))
        saved = pd.read_csv(APP).set_index("official_test_id").loc[flows["id"]]
        if (classes[p.argmax(axis=1)] != saved["predicted"].to_numpy()).any():
            raise SystemExit("The saved decisions are not those of the app's classifier.")
        keep = (saved["decision"] == "Human Analyst Review Required").to_numpy()
    return flows[keep].reset_index(drop=True), classes[p.argmax(axis=1)][keep], 1 - p[keep][:, normal]


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) == 2 else ""
    if mode not in ("training", "test"):
        raise SystemExit(__doc__)
    if mode == "test" and OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    started = time.perf_counter()
    flows, predicted, chance = queue("train" if mode == "training" else "test")
    kind = flows["attack_cat"].astype(str).str.strip().to_numpy()
    attack = kind != "Normal"
    numbers = group_numbers(flows, predicted)
    groups = members(numbers)
    main_result = review(groups, chance, attack, attack)
    same_type = sum(pd.Series(kind[g]).value_counts().iloc[0] for g in main_result["_final"]) / len(kind)
    if mode == "training":
        print(json.dumps(shown(main_result) | {"same_type": float(same_type)}, indent=1))
        return
    rng = np.random.default_rng(SEED)
    fields = [c for c in flows.columns if c not in ("id", "attack_cat", "label")]
    others = {"only identical flows": flows.groupby(fields, sort=False, dropna=False).ngroup().to_numpy(), "one group per predicted category": pd.factorize(predicted)[0],
              "random groups": rng.permutation(numbers)}
    sizes = sorted((len(g) for g in groups), reverse=True)
    summary = {"experiment": "alert_groups_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__, "most_opened_per_group": OPEN,
               "queue": {"alerts": len(flows), "attacks": int(attack.sum()), "normal": int((~attack).sum()), "groups": len(groups), "groups_of_one": sizes.count(1),
                         "largest_groups": sizes[:5], "share_in_the_100_largest_groups": float(sum(sizes[:100]) / len(flows))},
               "grouped_queue": shown(main_result) | {"alerts_with_the_most_common_type_of_their_group": float(same_type)},
               "other_groups": {n: shown(review(members(g), chance, attack, attack)) for n, g in others.items()}, "analyst_with_errors": {}, "files": {}}
    for share in ERRORS:
        runs = []
        for _ in range(REPEATS):
            answer = attack ^ (rng.random(len(attack)) < share)
            runs.append({**shown(review(groups, chance, attack, answer)), "one_by_one_attacks_closed_by_mistake_share": float((attack & ~answer).sum() / attack.sum()),
                         "one_by_one_normal_called_attack_share": float((~attack & answer).sum() / (~attack).sum())})
        summary["analyst_with_errors"][f"{share:.0%}"] = pd.DataFrame(runs).mean().to_dict()
    order = rng.permutation(len(flows))
    for size in BATCHES:
        opened = closed = 0
        for start in range(0, len(order), size):
            part = order[start:start + size]
            result = review(members(pd.factorize(numbers[part])[0]), chance[part], attack[part], attack[part])
            opened, closed = opened + result["opened"], closed + result["attacks_closed_by_mistake"]
        summary["files"][str(size)] = {"opened_share": opened / len(order), "attacks_closed_by_mistake_share": closed / int(attack.sum())}
    ours = summary["grouped_queue"]
    summary["offered_in_the_app"] = bool(ours["opened_share"] <= 0.5 and ours["attacks_closed_by_mistake_share"] <= 0.001)
    summary["seconds"] = round(time.perf_counter() - started)
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1))


if __name__ == "__main__":
    main()
