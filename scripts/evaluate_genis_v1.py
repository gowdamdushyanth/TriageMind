"""A new network from 2025: GeNIS (plan of 27 Dec 2026, fixed before any score was calculated).

Why     TriageMind learned from UNSW-NB15 (2015). ToN-IoT, BoT-IoT and UWF-ZeekData were used while it was built. GeNIS was never used for any choice. It was
        recorded in February 2025 and measured with Argus, the tool family of UNSW-NB15, so most fields exist, not only six. Every flow has one name.
Data    the flow files with a limit of 60 seconds, because the longest flows of UNSW-NB15 last 60 seconds: 25,147 normal flows (administration, background,
        users) and 313,673 attack flows of 8 types (password guessing on FTP, SMB and SSH; floods with HTTP, ICMP, UDP, TCP push-ack, and Slowloris).
Fields  prepare() writes them with the names of UNSW-NB15. The service comes from the port (53 dns, 80 http, ...), the counts of the last 100 connections are
        counted here, and a TCP window counts as 255 if one was seen, as in UNSW-NB15. Six fields do not exist in GeNIS and are 0: trans_depth,
        response_body_len, is_ftp_login, ct_ftp_cmd, ct_flw_http_mthd and ct_state_ttl.

transfer  Does what was learned on UNSW-NB15 work here without any label? 10,000 normal flows and 1,250 of each attack type (seed 20261230).
            app     the app's classifier with all 42 fields
            six     a Random Forest on the six fields that every tool records
            common  a Random Forest on every field that has the same meaning in both, without time to live, TCP window and sequence numbers, which describe the
                    laboratory and not the attack
          The two forests learn from the official training file only. Measure: ROC-AUC, attack against normal, and for each attack type the share called an
          attack. Reading: "works" at 0.80 or more, "partly" at 0.65 or more, otherwise "does not work".
          Also: does the app's warning for another network appear? 1,000 files of 50 flows of each kind, as in evaluate_network_check_v1.py. Reading: "warns" if
          at least 80% of the files that are half attack, half normal are warned about (the rule of that test).
answers   The app's detector from 20 answers (src/pipeline/local_detector.py), unchanged. 20 repeats: 10,000 normal flows and 1,250 of each attack type to choose from
          and learn, as many others to test. The answers are the labels of the dataset. Compared with 20 flows picked by chance. Reading: "holds on a new
          network" if the mean ROC-AUC is at least 0.85 and the lowest at least 0.70 (the app promises 0.92 and 0.73).
names     On UNSW-NB15 the types Analysis and Backdoor, 1% of the training data each, are recognized in 8 to 9% of the cases. Is this because they are rare, or
          because the same flows carry several names? The same forest and fields (common) learn both datasets. GeNIS: the first 60% of each type by time to
          learn, the rest to test; the three password attacks are cut to 1% of the training data each. UNSW-NB15: a random 60% of the training file, the
          rest of the same file to test. Measures: recall of the rare types, and the share of their flows whose values in all fields also occur under
          another name. Once more without the service, because the port alone names two of the three password attacks. Reading: rare types with clear names "are learned" if their mean
          recall is at least 0.80, "partly" at 0.50 or more, otherwise "are not learned".
Limits    A simulated network with 8 attack types, most of them one run of one tool. Normal traffic and attacks were recorded on different days, so a model can also
          learn the day. This makes "answers" and "names" easier than real work. "transfer" learns nothing from GeNIS.

Follow-up "gate", written after the result of "transfer" was seen: the classifier called nearly every attack normal, and the app would have closed these alerts, although it warns
          about the file. So the app now sends every alert of such a file to a person. "gate" counts what it would have closed before and what it closes now, in 1,000 files
          of 25 normal flows and 25 attacks. What the rule costs on the app's own network is known from results/network_check_v1: the share of files warned about by mistake.

Usage: python -I scripts/evaluate_genis_v1.py transfer | answers | names   (each once, side by side), gate, then sum -> results/genis_v1/summary.json
"""

from __future__ import annotations

import json
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.pipeline import local_detector, network_check  # noqa: E402

FLOWS, CACHE, OUT = ROOT / "data/datasets/genis/2-flows.zip", ROOT / "data/derived/genis_60s_v1.parquet", ROOT / "results/genis_v1"
UNSW = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv"
SEED, REPEATS, NORMAL, EACH_TYPE = 20261230, 20, 10_000, 1_250
RENAMED = {"dur": "Dur", "proto": "Proto", "state": "State", "spkts": "SrcPkts", "dpkts": "DstPkts", "sbytes": "SrcBytes", "dbytes": "DstBytes", "rate": "Rate", "sttl": "sTtl", "dttl": "dTtl",
           "sload": "SrcLoad", "dload": "DstLoad", "sloss": "SrcLoss", "dloss": "DstLoss", "sinpkt": "SIntPkt", "dinpkt": "DIntPkt", "sjit": "SrcJitter", "djit": "DstJitter", "swin": "SrcWin",
           "dwin": "DstWin", "stcpb": "SrcTCPBase", "dtcpb": "DstTCPBase", "tcprtt": "TcpRtt", "synack": "SynAck", "ackdat": "AckDat", "smean": "sMeanPktSz", "dmean": "dMeanPktSz"}
PORTS = {53: "dns", 80: "http", 21: "ftp", 20: "ftp-data", 22: "ssh", 25: "smtp", 110: "pop3", 443: "ssl", 67: "dhcp", 68: "dhcp", 161: "snmp", 1812: "radius", 6667: "irc"}
COUNTS = {"ct_srv_src": ("service", "SrcAddr"), "ct_srv_dst": ("service", "DstAddr"), "ct_dst_ltm": ("DstAddr",), "ct_src_ltm": ("SrcAddr",), "ct_src_dport_ltm": ("SrcAddr", "Dport"),
          "ct_dst_sport_ltm": ("DstAddr", "Sport"), "ct_dst_src_ltm": ("SrcAddr", "DstAddr")}
MISSING = ("trans_depth", "response_body_len", "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "ct_state_ttl")
WORDS = ("proto", "service", "state")
LABORATORY = ("sttl", "dttl", "swin", "dwin", "stcpb", "dtcpb")
COMMON = [*WORDS, *(f for f in RENAMED if f not in (*WORDS, *LABORATORY)), *COUNTS]
RARE = {"GeNIS": ("bruteforce-ftp", "bruteforce-smb", "bruteforce-ssh"), "UNSW-NB15": ("Analysis", "Backdoor")}
RARE_SHARE = 0.01


def last_100(keys: np.ndarray, window: int = 100) -> np.ndarray:
    """How many of the last 100 connections, this one included, have the same key."""
    total = np.ones(len(keys), int)
    for back in range(1, min(window, len(keys))):
        total[back:] += keys[back:] == keys[:-back]
    return total


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """One recording (flows of one GeNIS file) with the field names of UNSW-NB15."""
    raw = raw.sort_values(["LastTime", "StartTime"], kind="stable").reset_index(drop=True)
    flows = pd.DataFrame({ours: raw[theirs] for ours, theirs in RENAMED.items()})
    for name in flows:
        if name not in WORDS:
            flows[name] = pd.to_numeric(flows[name], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    flows["proto"], flows["state"] = flows["proto"].str.strip().str.lower(), flows["state"].str.strip()
    for name in ("swin", "dwin"):
        flows[name] = np.where((flows[name] > 0) & (flows["proto"] == "tcp"), 255, 0)
    ports = pd.to_numeric(raw["Dport"], errors="coerce")
    flows["service"] = ports.map(PORTS).where(flows["proto"].isin(("tcp", "udp"))).fillna("-")
    known = raw.assign(service=flows["service"])
    for name, fields in COUNTS.items():
        flows[name] = last_100(known.groupby(list(fields), dropna=False).ngroup().to_numpy())
    flows["is_sm_ips_ports"] = ((raw["SrcAddr"] == raw["DstAddr"]) & (raw["Sport"].astype(str) == raw["Dport"].astype(str))).astype(int)
    for name in MISSING:
        flows[name] = 0
    flows["start"], flows["label"], flows["kind"] = raw["StartTime"], raw["BinaryLabel"].astype(int), raw["SubCategoryLabel"].astype(str)
    return flows


def load() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_parquet(CACHE)
    needed = {*RENAMED.values(), "StartTime", "LastTime", "SrcAddr", "DstAddr", "Sport", "Dport", "BinaryLabel", "SubCategoryLabel"}
    with zipfile.ZipFile(FLOWS) as archive:
        names = [n for n in archive.namelist() if "flows-60-sec/" in n and n.endswith(".csv")]
        flows = pd.concat([prepare(pd.read_csv(archive.open(n), usecols=lambda c: c in needed, low_memory=False)) for n in names], ignore_index=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    flows.to_parquet(CACHE, index=False)
    return flows


def balanced(flows: pd.DataFrame, seed: int, times: int = 1) -> list[pd.DataFrame]:
    """``times`` separate samples, each with 10,000 normal flows and 1,250 of each attack type, in a random order."""
    parts = [[] for _ in range(times)]
    for label, group in [(0, flows[flows["label"] == 0]), *((1, g) for _, g in flows[flows["label"] == 1].groupby("kind"))]:
        size = EACH_TYPE if label else NORMAL
        drawn = group.sample(n=times * size, random_state=seed)
        for i in range(times):
            parts[i].append(drawn.iloc[i * size:(i + 1) * size])
    return [pd.concat(p).sample(frac=1, random_state=seed) for p in parts]


def forest(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=4)


def table(flows: pd.DataFrame, words: dict[str, list[str]], fields: list[str]) -> np.ndarray:
    """Numbers as they are, words as yes/no columns for the values of the training data."""
    return np.column_stack([flows[[f for f in fields if f not in words]].to_numpy(float), *[(flows[w].astype(str) == v).to_numpy(float) for w in words if w in fields for v in words[w]]])


def save(name: str, result: dict, started: float) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps({"created_local": datetime.now().isoformat(timespec="seconds"), "seconds": round(time.perf_counter() - started), **result}, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))


def transfer() -> dict:
    from src.model_file import load_beside

    flows, unsw = load(), pd.read_csv(UNSW, low_memory=False)
    sample = balanced(flows, SEED)[0]
    model = load_beside(ROOT / "models/unsw_nb15_blend_v3/classifier.joblib")
    model.set_threads(4)
    p = np.asarray(model.predict_proba(sample[list(model.feature_names_in_)]))
    normal = int(np.flatnonzero(np.asarray(model.classes_) == "Normal")[0])
    protocols = local_detector.common_protocols(unsw)
    words = {w: unsw[w].astype(str).value_counts().index[:15].tolist() for w in WORDS}
    six = forest(SEED).fit(local_detector.matrix(unsw, protocols), unsw["label"])
    common = forest(SEED).fit(table(unsw, words, COMMON), unsw["label"])
    chance = {"app": 1 - p[:, normal], "six": six.predict_proba(local_detector.matrix(sample, protocols))[:, 1], "common": common.predict_proba(table(sample, words, COMMON))[:, 1]}
    called = {"app": p.argmax(axis=1) != normal, "six": chance["six"] >= 0.5, "common": chance["common"] >= 0.5}
    result = {"flows": len(sample), "fields": {"app": 42, "six": 6, "common": len(COMMON)}, "models": {}}
    for name in chance:
        auc = float(roc_auc_score(sample["label"], chance[name]))
        result["models"][name] = {"roc_auc": auc, "reading": "works" if auc >= 0.80 else "partly" if auc >= 0.65 else "does not work",
                                  "called_an_attack": {k: float(called[name][(sample["kind"] == k).to_numpy()].mean()) for k in sorted(sample["kind"].unique())}}
    settings = json.loads((ROOT / "configs/network_check_v1.json").read_text(encoding="utf-8"))
    check, rng = network_check.load(settings, ROOT), np.random.default_rng(SEED)
    distinct = flows.drop_duplicates(list(network_check.FIELDS))
    odd = {v: check.unfamiliar(distinct[distinct["label"] == v]) for v in (0, 1)}
    result["warning"] = {"unfamiliar_flows": {"normal": float(odd[0].mean()), "attack": float(odd[1].mean())}, "files_warned": {}}
    for name, (n, a) in {"normal": (50, 0), "attack": (0, 50), "half": (25, 25)}.items():
        warned = [network_check.file_warning(np.concatenate([rng.choice(odd[0], n, replace=False), rng.choice(odd[1], a, replace=False)]), settings["file_share"], settings["file_at_least"]) for _ in range(1000)]
        result["warning"]["files_warned"][name] = float(np.mean(warned))
    result["warning"]["reading"] = "warns" if result["warning"]["files_warned"]["half"] >= 0.80 else "does not warn reliably"
    return result


def one_repeat(repeat: int, learn: pd.DataFrame, test: pd.DataFrame) -> list[dict]:
    both = pd.concat([learn, test])
    fields, rows = local_detector.usable(both), []
    if len(fields) != len(both):
        raise RuntimeError("A flow without all six fields")
    truth = both["label"].to_numpy()
    ways = {"typical": local_detector.flows_to_label(fields.iloc[:len(learn)], seed=repeat),
            "chance": np.random.default_rng(repeat).choice(len(learn), local_detector.LABELS, replace=False).tolist()}
    for way, picked in ways.items():
        p = local_detector.attack_chances(fields, {int(i): bool(truth[i]) for i in picked}, seed=repeat)
        p = np.full(len(both), 0.5) if p is None else p
        rows.append({"repeat": repeat, "way": way, "attacks_picked": int(truth[picked].sum()), "roc_auc": float(roc_auc_score(truth[len(learn):], p[len(learn):])),
                     "attacks_found": float((p[len(learn):] >= 0.5)[truth[len(learn):] == 1].mean()), "false_alerts": float((p[len(learn):] >= 0.5)[truth[len(learn):] == 0].mean())})
    return rows


def answers() -> dict:
    flows = load()
    runs = pd.DataFrame([r for rows in Parallel(n_jobs=4)(delayed(one_repeat)(i, *balanced(flows, i, 2)) for i in range(REPEATS)) for r in rows])
    result = {"repeats": REPEATS, "answers": local_detector.LABELS, "ways": {}}
    for way, part in runs.groupby("way"):
        result["ways"][way] = {"roc_auc_mean": float(part["roc_auc"].mean()), "roc_auc_lowest": float(part["roc_auc"].min()), "attacks_found_mean": float(part["attacks_found"].mean()),
                               "false_alerts_mean": float(part["false_alerts"].mean())}
    ours = result["ways"]["typical"]
    result["reading"] = "holds on a new network" if ours["roc_auc_mean"] >= 0.85 and ours["roc_auc_lowest"] >= 0.70 else "does not hold"
    OUT.mkdir(parents=True, exist_ok=True)
    runs.to_csv(OUT / "answers_runs.csv", index=False)
    return result


def halves(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The flows to learn from and to test on, with the type in ``kind``."""
    if name == "UNSW-NB15":
        flows = pd.read_csv(UNSW, low_memory=False).rename(columns={"attack_cat": "kind"}).sample(frac=1, random_state=SEED)
        cut = int(0.6 * len(flows))
        return flows.iloc[:cut], flows.iloc[cut:]
    flows = load()
    flows["kind"] = flows["kind"].where(flows["label"] == 1, "normal")
    order = flows.sort_values("start", kind="stable").groupby("kind")
    first = order.cumcount() < 0.6 * order["start"].transform("size")
    learn, test = flows[first.reindex(flows.index)], flows[~first.reindex(flows.index)]
    learn = pd.concat([g.sample(n=min(len(g), 15_000 if k == "normal" else 5_000), random_state=SEED) for k, g in learn.groupby("kind")])
    frequent = learn[~learn["kind"].isin(RARE[name])]
    size = round(RARE_SHARE * len(frequent) / (1 - RARE_SHARE * len(RARE[name])))
    return pd.concat([frequent, *(learn[learn["kind"] == k].sample(n=size, random_state=SEED) for k in RARE[name])]), test


def names() -> dict:
    result = {}
    for name in RARE:
        learn, test = halves(name)
        words = {w: learn[w].astype(str).value_counts().index[:15].tolist() for w in WORDS}
        result[name] = {"learned_from": learn["kind"].value_counts().to_dict(), "tested_on": len(test), "fields": {}}
        for title, fields in (("all", COMMON), ("without service", [f for f in COMMON if f != "service"])):
            model = forest(SEED).fit(table(learn, words, fields), learn["kind"])
            said = np.concatenate([model.predict(table(test.iloc[i:i + 50_000], words, fields)) for i in range(0, len(test), 50_000)])
            recall = {k: float((said[(test["kind"] == k).to_numpy()] == k).mean()) for k in sorted(test["kind"].unique())}
            everything = pd.concat([learn, test])
            same = everything.groupby(pd.util.hash_pandas_object(everything[fields], index=False).to_numpy())["kind"].transform("nunique") > 1
            result[name]["fields"][title] = {"recall": recall, "rare_recall_mean": float(np.mean([recall[k] for k in RARE[name]])),
                                             "same_values_under_another_name": {k: float(same[(everything["kind"] == k).to_numpy()].mean()) for k in recall}}
    mean = min(v["rare_recall_mean"] for v in result["GeNIS"]["fields"].values())
    result["reading"] = "are learned" if mean >= 0.80 else "partly" if mean >= 0.50 else "are not learned"
    return result


def gate() -> dict:
    from src.model_file import load_beside

    sample = balanced(load(), SEED)[0].reset_index(drop=True)
    folder = ROOT / "models/unsw_nb15_blend_v3"
    model, limit = load_beside(folder / "classifier.joblib"), json.loads((folder / "metadata.json").read_text(encoding="utf-8"))["abstention_threshold"]
    model.set_threads(4)
    p = np.asarray(model.predict_proba(sample[list(model.feature_names_in_)]))
    closed = (np.asarray(model.classes_)[p.argmax(axis=1)] == "Normal") & (p.max(axis=1) >= limit)
    settings = json.loads((ROOT / "configs/network_check_v1.json").read_text(encoding="utf-8"))
    odd, attack, rng = network_check.load(settings, ROOT).unfamiliar(sample), sample["label"].to_numpy() == 1, np.random.default_rng(SEED)
    before = after = warned = 0
    for _ in range(1000):
        rows = np.concatenate([rng.choice(np.flatnonzero(attack == v), 25, replace=False) for v in (False, True)])
        warning, wrong = network_check.file_warning(odd[rows], settings["file_share"], settings["file_at_least"]), int((closed & attack)[rows].sum())
        before, after, warned = before + wrong, after + (0 if warning else wrong), warned + warning
    home = json.loads((ROOT / "results/network_check_v1/summary.json").read_text(encoding="utf-8"))["sets"]
    return {"files": 1000, "attacks": 25_000, "files_warned": warned, "attacks_closed_without_the_rule": before, "attacks_closed_with_the_rule": after,
            "files_of_50_warned_by_mistake_on_the_own_network": {n: s["files_warned"]["50"]["as they come"] for n, s in home.items() if s["kind"] == "same"}}


def total() -> None:
    summary = {"experiment": "genis_v1", "plan": __doc__, **{n: json.loads((OUT / f"{n}.json").read_text(encoding="utf-8")) for n in ("transfer", "answers", "names", "gate")}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("saved", OUT / "summary.json")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) == 2 else ""
    if mode == "sum":
        total()
    elif mode in ("transfer", "answers", "names", "gate"):
        if (OUT / f"{mode}.json").exists():
            raise SystemExit(f"Already run: {OUT / mode}.json")
        begin = time.perf_counter()
        save(mode, {"transfer": transfer, "answers": answers, "names": names, "gate": gate}[mode](), begin)
    else:
        raise SystemExit(__doc__)
