"""A new network without any attack label: learn only what its ordinary traffic looks like (plan of 27 Dec 2026, before any score).

Why        What the classifier learned on UNSW-NB15 does not carry over (ROC-AUC 0.09 to 0.46 on the other networks), and until now the only
           remedy was 20 answers from a person (results/label_choice_v1, results/genis_v1). An attack label is hard to get. A recording of ordinary
           traffic is not: it only has to run for a while after the tool is installed. Learning from normal traffic alone is the
           classic setting of anomaly detection.
Needs      a recording of the new network that holds ordinary traffic. It may hold some attacks by mistake; that is tested too.
Fields     the six that every tool records: protocol, duration, packets and bytes in both directions, on a log scale. Set B adds bytes per
           packet in both directions and the share of packets and bytes that the sender sent.

Ways       near      distance to the 5th nearest flow of the ordinary traffic
           isolation an isolation forest
           density   a mixture of 12 normal distributions
           shuffled  a forest that tells ordinary flows from flows whose fields were shuffled independently
           swap      a forest that tells ordinary flows of the NEW network from attacks of UNSW-NB15 (training file)
           average   the mean rank of the five
choose     ToN-IoT only. 10 repeats: 2,000 ordinary flows to learn from; 5,000 other ordinary flows and 5,000 attacks to test on, drawn at random
           from the distinct flows. Way and field set with the highest mean ROC-AUC. ToN-IoT is spent by this and is not reported as a test.
test       once, the chosen way only: BoT-IoT, GeNIS (8 attack types, the same number of each) and the four UWF-ZeekData releases.
           These recordings were used in earlier experiments with other questions, never for this one. 10 repeats each, as above.
           Also with 500 and 5,000 ordinary flows, and with 1% and 5% attacks hidden in the recording that is learned from.
           And: when 1 in 100 ordinary flows of the recording would be marked, how many attacks and how many new ordinary flows are marked?
Reading    a network "works" at a mean ROC-AUC of 0.80 or more, "partly" at 0.65 or more, otherwise "does not work"
Adoption   into the app if the mean over the three families (BoT-IoT, GeNIS, mean of the four UWF releases) is at least 0.80 and no family is below 0.65.
           The app would use it to put the alerts of an unknown network in order. It never closes an alert there: that rule stays.
Limits     six public recordings of laboratories and teaching networks. Ordinary traffic and attacks were partly recorded at different times, so part of the
           difference can be the time and not the attack. An attack that looks like ordinary traffic cannot be found this way.

Added after "choose" and before "test" (27 Dec 2026): "average" won on ToN-IoT, with field set B. Its mean rank needs all flows of a file at once, so it cannot
           mark a single alert. For the marks, each of the five values is therefore turned into its place among the ordinary flows that were set aside
           (0 = as usual, 1 = more unusual than all of them), and the five places are averaged. The ROC-AUC of this fixed scale is reported beside the main one.

Usage: python scripts/normal_only_v1.py choose | test   -> results/normal_only_v1/choice.json, test.json   (about a minute each)
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from evaluate_network_check_v1 import BOT, FIELDS, TON, TON_MAP, TRAIN, UWF, UWF_MAP, tidy  # noqa: E402
from src.pipeline.ordinary_traffic import SINGLE, fixed_scale, unusual  # noqa: E402  (moved there unchanged after the test)

OUT, GENIS = ROOT / "results/normal_only_v1", ROOT / "data/derived/genis_60s_v1.parquet"
REPEATS, LEARN, TEST_EACH, JOBS = 10, 2_000, 5_000, 4
WAYS, SETS, MARKED = (*SINGLE, "average"), ("A", "B"), 0.01


def draw(flows: pd.DataFrame, learn: int, hidden: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    normal = flows[flows["label"] == 0].sample(frac=1, random_state=seed)
    attack = flows[flows["label"] == 1]
    if "kind" in attack:
        size = TEST_EACH // attack["kind"].nunique()
        attack = pd.concat([g.sample(min(len(g), size + 100), random_state=seed) for _, g in attack.groupby("kind")])
    attack = attack.sample(frac=1, random_state=seed)
    mixed = round(learn * hidden)
    size = min(TEST_EACH, len(normal) - learn, len(attack) - mixed)
    return pd.concat([normal.iloc[:learn - mixed], attack.iloc[:mixed]]), normal.iloc[learn:learn + size], attack.iloc[mixed:mixed + size]


def one(flows: pd.DataFrame, known_attacks: pd.DataFrame, way: str, kind: str, learn: int, hidden: float, seed: int) -> dict:
    normal, good, bad = draw(flows, learn, hidden, seed)
    a, b = unusual(way, kind, normal, [good, bad], known_attacks, seed)
    out = {"roc_auc": float(roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])), "tested": [len(a), len(b)]}
    own, x, y = fixed_scale(way, kind, normal, [good, bad], known_attacks, seed)
    limit = np.quantile(own, 1 - MARKED)
    out |= {"attacks_marked": float((y > limit).mean()), "normal_marked": float((x > limit).mean()),
            "roc_auc_fixed_scale": float(roc_auc_score(np.r_[np.zeros(len(x)), np.ones(len(y))], np.r_[x, y]))}
    if "kind" in bad:
        out["per_type"] = {k: float(roc_auc_score(np.r_[np.zeros(len(a)), np.ones(int(m.sum()))], np.r_[a, b[m]])) for k in sorted(bad["kind"].unique()) for m in [(bad["kind"] == k).to_numpy()]}
    return out


def together(runs: list[dict]) -> dict:
    out = {"roc_auc_mean": float(np.mean([r["roc_auc"] for r in runs])), "roc_auc_lowest": float(min(r["roc_auc"] for r in runs)), "tested": runs[0]["tested"]}
    for key in ("attacks_marked", "normal_marked", "roc_auc_fixed_scale"):
        if key in runs[0]:
            out[key] = float(np.mean([r[key] for r in runs]))
    if "per_type" in runs[0]:
        out["per_type"] = {k: float(np.mean([r["per_type"][k] for r in runs if k in r["per_type"]])) for k in runs[0]["per_type"]}
    return out


def attacks_of_unsw() -> pd.DataFrame:
    flows = tidy(pd.read_csv(TRAIN, usecols=[*FIELDS, "label"], low_memory=False), ["label"])
    return flows[flows["label"] == 1]


def choose() -> None:
    if OUT.exists():
        raise SystemExit("Already chosen.")
    flows = tidy(pd.read_csv(TON, usecols=["proto", *TON_MAP, "label"], low_memory=False).rename(columns=TON_MAP), ["label"])
    known, plan = attacks_of_unsw(), [(w, s, i) for w in WAYS for s in SETS for i in range(REPEATS)]
    runs = Parallel(n_jobs=JOBS)(delayed(one)(flows, known, w, s, LEARN, 0.0, i) for w, s, i in plan)
    table = {f"{w} {s}": together([r for r, p in zip(runs, plan) if p[:2] == (w, s)]) for w in WAYS for s in SETS}
    best = max(table, key=lambda n: table[n]["roc_auc_mean"])
    OUT.mkdir(parents=True)
    (OUT / "choice.json").write_text(json.dumps({"experiment": "normal_only_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "ToN-IoT": table, "chosen": best}, indent=2), encoding="utf-8")
    print(json.dumps({n: [round(v["roc_auc_mean"], 3), round(v["roc_auc_lowest"], 3)] for n, v in table.items()}, indent=1), best)


def networks() -> dict[str, pd.DataFrame]:
    sets = {"BoT-IoT": tidy(pd.read_parquet(BOT).rename(columns={"attack": "label"}), ["label"])}
    genis = pd.read_parquet(GENIS, columns=[*FIELDS, "label", "kind"])
    sets["GeNIS"] = tidy(genis.assign(kind=genis["kind"].where(genis["label"] == 1, "normal")), ["label", "kind"])
    for folder in sorted(p for p in UWF.iterdir() if p.is_dir()):
        parts = [pd.read_parquet(f, columns=["proto", *UWF_MAP, "label_binary"]) for f in sorted(folder.rglob("*.parquet"))]
        frame = pd.concat(parts, ignore_index=True).rename(columns={**UWF_MAP, "label_binary": "label"})
        frame["label"] = frame["label"].astype(str).str.strip().str.lower().isin(("true", "1", "1.0")).astype(int)
        sets[folder.name] = tidy(frame, ["label"])
    return sets


def test() -> None:
    if (OUT / "test.json").exists():
        raise SystemExit("Already tested.")
    way, kind = json.loads((OUT / "choice.json").read_text(encoding="utf-8"))["chosen"].split()
    known, settings, result = attacks_of_unsw(), {"main": (LEARN, 0.0), "500 flows": (500, 0.0), "5,000 flows": (5000, 0.0), "1% attacks inside": (LEARN, .01), "5% attacks inside": (LEARN, .05)}, {}
    for name, flows in networks().items():
        plan = [(s, i) for s in settings for i in range(REPEATS) if (flows["label"] == 0).sum() > settings[s][0] + 1000]
        runs = Parallel(n_jobs=JOBS)(delayed(one)(flows, known, way, kind, *settings[s], i) for s, i in plan)
        result[name] = {s: together([r for r, p in zip(runs, plan) if p[0] == s]) for s in settings if any(p[0] == s for p in plan)}
        value = result[name]["main"]["roc_auc_mean"]
        result[name]["reading"] = "works" if value >= .80 else "partly" if value >= .65 else "does not work"
        print(name, json.dumps(result[name]), flush=True)
    family = {n: result[n]["main"]["roc_auc_mean"] for n in ("BoT-IoT", "GeNIS")}
    family["UWF-ZeekData"] = float(np.mean([v["main"]["roc_auc_mean"] for n, v in result.items() if n.startswith("UWF")]))
    adopted = bool(np.mean(list(family.values())) >= .80 and min(family.values()) >= .65)
    (OUT / "test.json").write_text(json.dumps({"experiment": "normal_only_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "way": way, "fields": kind, "networks": result,
                                               "families": family, "mean_of_families": float(np.mean(list(family.values()))), "adopted": adopted}, indent=2), encoding="utf-8")
    print(json.dumps(family), "adopted" if adopted else "not adopted")


if __name__ == "__main__":
    {"choose": choose, "test": test}[sys.argv[1]]()
