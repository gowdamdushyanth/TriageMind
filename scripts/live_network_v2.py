"""A second, fresh recording on the live home network: does the improvement hold? (plan of 29 Dec 2026, before this recording)

Why      After the first live test (scripts/live_network_v1.py) two things were changed: the limit for a mark is learned from the recording, and the seven counts are also used without answers
         (scripts/better_new_network_v1.py). The idea came from that first recording, so it could not confirm the change. This recording did not exist when the change was made.
Record   exactly as in the first test, with the same code: ordinary use, then ordinary use with three harmless scans of the person's OWN second device. The ports are drawn anew. Recorded packets are
         deleted at once, and no address is kept.
Method   the code of the app as it is now. Nothing is learned from the first recording and nothing is changed after this one.
Measure  10 repeats with 20 answers from the script's own notes: ROC-AUC, scan flows and ordinary flows marked with the learned limit and with the old limit of 0.5. The ordinary traffic alone, with and without the counts.
Reading  fixed before:
         1 "works" if the mean ROC-AUC with 20 answers is at least 0.85 and the lowest at least 0.70 (the rule of the first test); "partly" if the mean is at least 0.70; otherwise "does not work"
         2 the learned limit is "confirmed" if it marks more scan flows than 0.5 and at most 3% of the ordinary flows (the rule by which it was adopted); otherwise "not confirmed"
         3 the counts without answers are "confirmed" if the ROC-AUC is higher than without them; otherwise "not confirmed"
         The result is reported whatever it is. Too little traffic gives no result, as in the first test.
Limits   The same home, the same kind of scan. It confirms the change on new traffic, not on another network or against a real attacker.

Usage: python scripts/live_network_v2.py run --second-device 192.168.1.23 --minutes 30 --both-devices-are-mine
       python scripts/live_network_v2.py evaluate   -> results/live_network_v2/summary.json (once)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import live_network_v1 as first
from src.pipeline import joined_detector as j, ordinary_traffic as o

FOLDER, OUT = first.ROOT / "data/live_network_v2", first.ROOT / "results/live_network_v2"
first.FOLDER, first.SEED = FOLDER, 20261234


def share(marked: np.ndarray, truth: np.ndarray) -> dict:
    return {"scans_marked": float(marked[truth].mean()), "ordinary_marked": float(marked[~truth].mean())}


def measures(ordinary: pd.DataFrame, test: pd.DataFrame) -> dict:
    known, flows = j.recording(ordinary), j.with_counts(test)
    truth = test.loc[flows.index, "label"].to_numpy() == 1
    flows, runs = flows.reset_index(drop=True), []
    for repeat in range(first.REPEATS):
        asked = j.flows_to_ask(known, flows, seed=repeat)
        answers, rest = {i: bool(truth[i]) for i in asked}, np.setdiff1d(np.arange(len(flows)), asked)
        chance = j.attack_chances(known, flows, answers, seed=repeat)
        limit = 0.5 if chance is None else j.attack_limit(known, flows, answers, seed=repeat)
        chance = np.zeros(len(flows)) if chance is None else chance  # no scan among the 20: nothing is learned and nothing is marked
        runs.append({"scans_among_the_20": int(truth[asked].sum()), "roc_auc": float(roc_auc_score(truth[rest], chance[rest])), "limit": limit,
                     "learned_limit": share(j.marks(chance, limit)[rest], truth[rest]), "limit_0.5": share((chance >= 0.5)[rest], truth[rest])})
    mean = lambda part, key: float(np.mean([r[part][key] for r in runs]))  # noqa: E731
    auc = [r["roc_auc"] for r in runs]
    marks = {w: {k: mean(w, k) for k in ("scans_marked", "ordinary_marked")} for w in ("learned_limit", "limit_0.5")}
    alone = {}
    for name, recording in (("with counts", known), ("six fields", o.recording(ordinary[list(o.FIELDS)]))):
        values, limit = o.how_unusual(recording, flows)
        alone[name] = {"roc_auc": float(roc_auc_score(truth, values)), **share(values > limit, truth)}
    new, old = marks["learned_limit"], marks["limit_0.5"]
    return {"ordinary_flows": len(known), "test_flows": len(flows), "scan_flows": int(truth.sum()), "with_20_answers": {"roc_auc": float(np.mean(auc)), "roc_auc_lowest": min(auc), **marks, "repeats": runs},
            "ordinary_traffic_alone": alone,
            "reading": {"method": "works" if np.mean(auc) >= 0.85 and min(auc) >= 0.70 else "partly" if np.mean(auc) >= 0.70 else "does not work",
                        "learned limit": "confirmed" if new["scans_marked"] > old["scans_marked"] and new["ordinary_marked"] <= 0.03 else "not confirmed",
                        "counts without answers": "confirmed" if alone["with counts"]["roc_auc"] > alone["six fields"]["roc_auc"] else "not confirmed"}}


def evaluate() -> None:
    if OUT.exists():
        raise SystemExit("Already evaluated.")
    found = measures(pd.read_csv(FOLDER / "ordinary.csv"), pd.read_csv(FOLDER / "test.csv"))
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps({"experiment": "live_network_v2", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"),
                                                  "recording": json.loads((FOLDER / "about.json").read_text(encoding="utf-8")), **found}, indent=2), encoding="utf-8")
    print(json.dumps({k: v if k != "with_20_answers" else {n: x for n, x in v.items() if n != "repeats"} for k, v in found.items()}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("run", "evaluate"))
    parser.add_argument("--second-device", default="")
    parser.add_argument("--minutes", type=int, default=30)
    parser.add_argument("--both-devices-are-mine", action="store_true")
    a = parser.parse_args()
    if a.action == "evaluate":
        evaluate()
    elif not a.both_devices_are_mine:
        raise SystemExit("Only for your own network and your own two devices. If that is so, add --both-devices-are-mine.")
    else:
        first.run(a.second_device, a.minutes)
