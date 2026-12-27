"""Alerts that look the same, checked as a group, but nothing is closed without a look (27 Dec 2026).

Why     The first version (scripts/evaluate_alert_groups_v1.py) did not meet its rule: 34% of the queue was opened, but 0.84% of the attacks were
        closed because a sample of their group was harmless. Confirming too much costs time; closing too much misses an attack. The
        two answers are therefore not treated alike any more.
Change  one, and it follows from the reason above: a group is confirmed as an attack by its sample as before, but if no opened alert is an attack,
        the analyst opens the rest of the group. Groups, size of the sample and the way of splitting are unchanged. No number was tuned.
        With an analyst who answers right, no attack can be closed by mistake. What is open is how much work remains.
Known   the result of the first version on the test file. This is a second look at the same queue, and the change was made because of the
        first. On the training file the new rule is computed first (option "training").
Test    the same queue, measures, comparisons, errors and files as in the first version (seed and repeats too).
Reading the app offers the grouped queue if at most half of the queue is opened, no attack is closed unseen, and an analyst with 10% wrong answers
        closes no more attacks by mistake than with every alert opened one by one.

Usage: python -I scripts/evaluate_alert_groups_v2.py training
       python -I scripts/evaluate_alert_groups_v2.py test       once -> results/alert_groups_v2/summary.json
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
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from evaluate_alert_groups_v1 import BATCHES, ERRORS, OPEN, REPEATS, SEED, group_numbers, members, queue, review, shown  # noqa: E402

OUT = ROOT / "results/alert_groups_v2"


def check(groups, chance, attack, answer) -> dict:
    return review(groups, chance, attack, answer, close_unopened=False)


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) == 2 else ""
    if mode not in ("training", "test"):
        raise SystemExit(__doc__)
    if mode == "test" and OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    started = time.perf_counter()
    flows, predicted, chance = queue("train" if mode == "training" else "test")
    kind = flows["attack_cat"].astype(str).str.strip().to_numpy()
    attack, numbers = kind != "Normal", group_numbers(flows, predicted)
    groups = members(numbers)
    ours = check(groups, chance, attack, attack)
    if mode == "training":
        print(json.dumps(shown(ours), indent=1))
        return
    rng = np.random.default_rng(SEED)
    fields = [c for c in flows.columns if c not in ("id", "attack_cat", "label")]
    others = {"only identical flows": flows.groupby(fields, sort=False, dropna=False).ngroup().to_numpy(), "one group per predicted category": pd.factorize(predicted)[0],
              "random groups": rng.permutation(numbers)}
    summary = {"experiment": "alert_groups_v2", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__, "most_opened_per_group": OPEN,
               "queue": {"alerts": len(flows), "attacks": int(attack.sum()), "normal": int((~attack).sum()), "groups": len(groups)}, "grouped_queue": shown(ours),
               "least_possible_share": float((~attack).mean()),
               "other_groups": {n: shown(check(members(g), chance, attack, attack)) for n, g in others.items()}, "analyst_with_errors": {}, "files": {}}
    for share in ERRORS:
        runs = []
        for _ in range(REPEATS):
            answer = attack ^ (rng.random(len(attack)) < share)
            runs.append({**shown(check(groups, chance, attack, answer)), "one_by_one_attacks_closed_by_mistake_share": float((attack & ~answer).sum() / attack.sum()),
                         "one_by_one_normal_called_attack_share": float((~attack & answer).sum() / (~attack).sum())})
        summary["analyst_with_errors"][f"{share:.0%}"] = pd.DataFrame(runs).mean().to_dict()
    order = rng.permutation(len(flows))
    for size in BATCHES:
        opened = 0
        for start in range(0, len(order), size):
            part = order[start:start + size]
            opened += check(members(pd.factorize(numbers[part])[0]), chance[part], attack[part], attack[part])["opened"]
        summary["files"][str(size)] = {"opened_share": opened / len(order)}
    tired = summary["analyst_with_errors"]["10%"]
    g = summary["grouped_queue"]
    summary["offered_in_the_app"] = bool(g["opened_share"] <= 0.5 and g["of_these_never_opened"] == 0
                                         and tired["attacks_closed_by_mistake_share"] <= tired["one_by_one_attacks_closed_by_mistake_share"])
    summary["seconds"] = round(time.perf_counter() - started)
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1))


if __name__ == "__main__":
    main()
