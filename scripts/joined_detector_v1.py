"""A new network: ordinary traffic and 20 answers together, tested on two collections that this project never used (plan of 27 Dec 2026, before the score).

Why        results/normal_only_v1 left two weak spots: one of six recordings reached only 0.76 (its attack is a flood of name lookups, and one lookup looks
           like any other), and 5% attacks hidden in the recording cost 0.05 to 0.11. Twenty answers alone (results/genis_v1, label_choice_v1) reach
           0.92 to 0.93 on average, but 0.73 in the worst repeat.
Idea       src/pipeline/joined_detector.py: learn from both, and use the seven counts over the last 100 connections if they are there.
Known      Development, on recordings whose scores were known before (GeNIS and the four UWF-ZeekData releases, 4 repeats, ways compared freely):
           mean over clean recordings and recordings with 5% hidden attacks 0.99, lowest recording 0.96; without the counts 0.96 and 0.89;
           ordinary traffic alone 0.73 at the lowest, 20 answers alone 0.80. Other ways that were tried and were not better: leaving out the most unusual
           tenth of the recording, cleaning it with the answers, asking about the most unusual flows. These numbers are no test.
Test data  new for this project, downloaded today; so far only the number of records per label has been looked at.
           IoT-23    (Garcia et al., 2020, doi 10.5281/zenodo.4743746): every capture whose flow file has at most 600 MB
           CTU-13    (Garcia et al., 2014, CC BY): all 13 captures; real traffic of a university. "Normal" are the flows from the known normal hosts, "attack"
                     the flows from the infected hosts; background traffic only counts for the seven counts. The files give the packets of both
                     directions together; half of them is written in both fields.
           Records are sorted by time; the counts are worked out over ALL records as UNSW-NB15 defines them. A missing duration (one packet) is 0. A CTU-13
           file has no service, so the destination port takes its place in the counts.
           From then on as before: distinct flows (six fields and label), drawn at random.
Used       a capture is used if it has at least 1,000 distinct ordinary flows and 100 distinct attack flows
One repeat a recording of 2,000 ordinary flows (half of the ordinary flows if there are fewer than 4,000), then a file of up to 1,000 other ordinary flows and
           up to 1,000 attacks. 10 repeats.
Ways       ordinary   as in the app today (results/normal_only_v1), no answer
           answers    20 answers as in the app today (src/pipeline/local_detector.py)
           joined     the new way with the seven counts        joined six    the new way with the six fields only
Settings   clean; 5% of the recording are attacks; 10% are attacks; clean and 2 of the 20 answers wrong
Measure    ROC-AUC per capture (mean of 10), its mean over the captures of each collection, and the mean of the two collections. Also the share of attacks and of
           ordinary flows above 0.5.
Adoption   "joined" goes into the app if, clean and with 5% hidden attacks, its mean over the two collections is higher than that of "ordinary" and of "answers",
           and at least 9 of 10 captures reach 0.80
Limits     laboratories and one university; the ordinary flows of IoT-23 come from few devices; an answer is taken from the label, so it is always right except
           in the last setting

Usage: python scripts/joined_detector_v1.py prepare data/datasets   (the files of scripts/fetch_fresh_networks_v1.py; writes data/derived/fresh_networks_v1/)
       python scripts/joined_detector_v1.py test   -> results/joined_detector_v1/summary.json (one time)
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.pipeline.joined_detector import COUNTS, attack_chances, flows_to_ask  # noqa: E402
from src.pipeline.local_detector import FIELDS  # noqa: E402

DATA, OUT = ROOT / "data/derived/fresh_networks_v1", ROOT / "results/joined_detector_v1"
KEYS = {"ct_srv_src": ["service", "src"], "ct_srv_dst": ["service", "dst"], "ct_dst_ltm": ["dst"], "ct_src_ltm": ["src"], "ct_src_dport_ltm": ["src", "dport"],
        "ct_dst_sport_ltm": ["dst", "sport"], "ct_dst_src_ltm": ["src", "dst"]}
REPEATS, RECORDING, FILE, LEAST_ORDINARY, LEAST_ATTACKS, ENOUGH, JOBS = 10, 2_000, 1_000, 1_000, 100, 0.80, 8
SETTINGS = {"clean": (0.0, 0), "5% attacks inside": (0.05, 0), "10% attacks inside": (0.10, 0), "2 wrong answers": (0.0, 2)}
WAYS = ("ordinary", "answers", "joined six", "joined")


def last_100(frame: pd.DataFrame) -> pd.DataFrame:
    """For every record (sorted by time) how many of the last 100 records, itself included, share these values."""
    n, out = len(frame), {}
    place = np.arange(n, dtype=np.int64)
    for name, keys in KEYS.items():
        group = frame.groupby(keys, sort=False, dropna=False, observed=True).ngroup().to_numpy(np.int64) * (n + 100)
        order = np.argsort(group + place, kind="stable")
        first = np.searchsorted((group + place)[order], group[order] + np.maximum(place[order] - 99, 0))
        value = np.empty(n, np.int16)
        value[order] = place - first + 1
        out[name] = value
    return pd.DataFrame(out, index=frame.index)


def iot23(path: Path) -> pd.DataFrame:
    names = ["ts", "uid", "src", "sport", "dst", "dport", "proto", "service", "dur", "a", "b", "state", "c", "d", "e", "h", "spkts", "sbytes", "dpkts", "dbytes", "t1", "t2", "t3"]
    with path.open(encoding="utf-8") as lines:
        names = names[:next(line for line in lines if not line.startswith("#")).count("\t") + 1]  # the label is separated by tabs in some files, by spaces in others
    wanted = [n for n in ("ts", "src", "sport", "dst", "dport", "proto", "service", "dur", "spkts", "sbytes", "dpkts", "dbytes", "t1", "t2") if n in names]
    frame = pd.read_csv(path, sep="\t", comment="#", header=None, names=names, usecols=wanted, na_values=["-"], low_memory=False)
    label = (frame["t1"].astype(str) + " " + (frame["t2"].astype(str) if "t2" in frame else "")).str.lower()
    known = label.str.contains("malicious") | label.str.contains("benign")
    frame["dur"] = pd.to_numeric(frame["dur"], errors="coerce").fillna(0.0)
    return frame.assign(label=label.str.contains("malicious").astype(int), labelled=known)


def ctu13(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=["StartTime", "Dur", "Proto", "SrcAddr", "Sport", "DstAddr", "Dport", "TotPkts", "TotBytes", "SrcBytes", "Label"], low_memory=False)
    frame = frame.rename(columns={"StartTime": "ts", "Dur": "dur", "Proto": "proto", "SrcAddr": "src", "Sport": "sport", "DstAddr": "dst", "Dport": "dport", "SrcBytes": "sbytes"})
    attack, normal = frame["Label"].str.contains("From-Botnet", regex=False), frame["Label"].str.contains("From-Normal", regex=False) | frame["Label"].str.startswith("flow=Normal")
    return frame.assign(spkts=frame["TotPkts"] / 2, dpkts=frame["TotPkts"] / 2, dbytes=frame["TotBytes"] - frame["sbytes"], service=frame["dport"], label=attack.astype(int), labelled=attack | normal)


def prepare(folder: Path) -> None:
    DATA.mkdir(parents=True)

    def one(collection: str, read, path: Path) -> None:
        frame = read(path).sort_values("ts", kind="stable").reset_index(drop=True)
        frame = pd.concat([frame, last_100(frame)], axis=1)
        frame = frame.loc[frame["labelled"], [*FIELDS, *COUNTS, "label"]]
        frame["proto"] = frame["proto"].astype(str).str.strip().str.lower()
        for c in FIELDS[1:]:
            frame[c] = pd.to_numeric(frame[c], errors="coerce")
        records = len(frame)
        frame = frame.dropna(subset=list(FIELDS)).sample(frac=1, random_state=0).drop_duplicates([*FIELDS, "label"]).reset_index(drop=True)
        frame.to_parquet(DATA / f"{collection} {path.name.split('.')[0].replace('CTU-IoT-Malware-Capture-', '').replace('CTU-Honeypot-Capture-', 'honeypot ')}.parquet")
        print(collection, path.name, records, "records", frame["label"].value_counts().to_dict(), "distinct", flush=True)

    jobs = [("IoT-23", iot23, p) for p in sorted((folder / "iot23").iterdir())] + [("CTU-13", ctu13, p) for p in sorted((folder / "ctu13").iterdir())]
    Parallel(n_jobs=3)(delayed(one)(*j) for j in jobs)


def repeat(flows: pd.DataFrame, known: pd.DataFrame, setting: str, seed: int) -> dict:
    from src.pipeline import local_detector, ordinary_traffic

    warnings.simplefilter("ignore")
    hidden, wrong = SETTINGS[setting]
    ordinary, attack = (flows[flows["label"] == v].sample(frac=1, random_state=seed) for v in (0, 1))
    size = RECORDING if len(ordinary) >= 2 * RECORDING else len(ordinary) // 2
    inside = min(round(size * hidden), len(attack) // 2)
    recording = pd.concat([ordinary.iloc[:size - inside], attack.iloc[:inside]])
    file = pd.concat([ordinary.iloc[size:size + FILE], attack.iloc[inside:inside + FILE]]).sample(frac=1, random_state=seed).reset_index(drop=True)
    y, rng, out = file["label"].to_numpy(), np.random.default_rng(seed), {}

    def answers(rows: list[int]) -> dict[int, bool]:
        lie = set(rng.choice(rows, wrong, replace=False).tolist()) if wrong else set()
        return {int(r): bool(y[r]) != (r in lie) for r in rows}

    def note(name: str, value: np.ndarray | None, limit: bool = True) -> None:
        value = np.full(len(y), 0.5) if value is None else value
        out[name] = {"roc_auc": float(roc_auc_score(y, value)), **({"attacks_marked": float((value[y == 1] > .5).mean()), "ordinary_marked": float((value[y == 0] > .5).mean())} if limit else {})}

    six = list(FIELDS)
    note("ordinary", ordinary_traffic.unusual("average", "B", recording[six], [file[six]], known, seed)[0], False)
    note("answers", local_detector.attack_chances(file[six], answers(local_detector.flows_to_label(file[six], 20, seed)), seed))
    for name, counts in (("joined six", False), ("joined", True)):
        note(name, attack_chances(recording, file, answers(flows_to_ask(recording, file, 20, seed, counts)), seed, counts))
    return out


def test() -> None:
    if (OUT / "summary.json").exists():
        raise SystemExit("Already tested.")
    from normal_only_v1 import attacks_of_unsw

    known, sets, left_out = attacks_of_unsw(), {}, {}
    for path in sorted(DATA.glob("*.parquet")):
        frame = pd.read_parquet(path)
        ordinary, attacks = int((frame["label"] == 0).sum()), int((frame["label"] == 1).sum())
        if ordinary >= LEAST_ORDINARY and attacks >= LEAST_ATTACKS:
            sets[path.stem] = frame
        else:
            left_out[path.stem] = {"distinct_ordinary": ordinary, "distinct_attacks": attacks}
    plan = [(n, s, i) for n in sets for s in SETTINGS for i in range(REPEATS)]
    runs = Parallel(n_jobs=JOBS, verbose=1)(delayed(repeat)(sets[n], known, s, i) for n, s, i in plan)
    result = {s: {n: {w: {k: float(np.mean([r[w][k] for r, p in zip(runs, plan) if p[:2] == (n, s)])) for k in runs[0][w]} | {"lowest_repeat": float(min(r[w]["roc_auc"] for r, p in zip(runs, plan) if p[:2] == (n, s)))}
                      for w in WAYS} for n in sets} for s in SETTINGS}
    families = sorted({n.split()[0] for n in sets})
    summary = {}
    for s in SETTINGS:
        summary[s] = {}
        for w in WAYS:
            each = {n: result[s][n][w]["roc_auc"] for n in sets}
            means = {f: float(np.mean([v for n, v in each.items() if n.startswith(f)])) for f in families}
            low = min(each, key=each.get)
            summary[s][w] = {**means, "mean": float(np.mean(list(means.values()))), "lowest_capture": [low, each[low]], "captures_at_least_0.80": int(sum(v >= ENOUGH for v in each.values()))}
    adopted = all(summary[s]["joined"]["mean"] > max(summary[s][w]["mean"] for w in ("ordinary", "answers")) and summary[s]["joined"]["captures_at_least_0.80"] >= 0.9 * len(sets)
                  for s in ("clean", "5% attacks inside"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"experiment": "joined_detector_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "captures": {n: {"distinct_ordinary": int((f["label"] == 0).sum()), "distinct_attacks": int((f["label"] == 1).sum())} for n, f in sets.items()},
                                                  "left_out": left_out, "summary": summary, "per_capture": result, "adopted": bool(adopted)}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1), "adopted" if adopted else "not adopted")


if __name__ == "__main__":
    {"prepare": lambda: prepare(Path(sys.argv[2])), "test": test}[sys.argv[1]]()
