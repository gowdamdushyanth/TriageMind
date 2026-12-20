"""ATT&CK mapping of network flows against real technique labels (UWF-ZeekData), and a learned mapper that can defer.

Why: UNSW-NB15 has no ATT&CK labels, and 108 of the pipeline's 109 recommendations are one technique (T1190). The UWF
captures label every attack flow with the technique that was run, so mapping can be scored without opinion.

Design, fixed before the first run (19 Dec 2026). Nothing here changes the app.
  Data       attack flows only. Normal traffic was captured in other months, so attack-vs-normal would be confounded with
             the capture date and is not tested. Rows marked "Duplicate" repeat a flow under another tactic and are dropped.
             Sub-techniques count as their parent technique; tactics come from the project's ATT&CK corpus.
  Inputs     Zeek conn fields: protocol, service, connection state, history letters, duration, bytes, packets, destination
             port. No addresses, times or source ports, because they identify the testbed machines.
  Splits     WITHIN   UWF-ZeekData24: first three weeks train, fourth validation, fifth test.
             ACROSS   ZeekData24 + ZeekDataFall22 train (20% of distinct flow patterns held out for validation),
                      ZeekDataFall24-2 test; then ZeekDataSum25-1 as a second test. Techniques absent from training
                      stay in the test: a technique answer for them is always wrong, so deferring is the right behaviour.
             Identical flows (same inputs and technique) are kept once per split, at most 5,000 per technique.
  Methods    RETRIEVAL  the project's retriever over the whole ATT&CK corpus: BM25, Sentence-BERT, hybrid; query = the
                        app-style card of field values, or the same facts in plain words. Also ranked only among the
                        training techniques (closed set), which is what the learned mapper chooses from.
             LEARNED    Random Forest (300 trees, balanced per tree), three seeds; also without the destination port.
             BASELINE   always the technique that is most common in training.
  Scores     every technique counts equally (class-balanced): recall@1, recall@5, MRR; macro-F1 for the learned mapper.
             At most 100 flows per technique (seed 42) for the retrieval comparison; the learned mapper is scored on the same
             flows there and on all distinct test flows separately. Techniques with fewer than 5 test flows are listed, not averaged.
  Deferral   technique if its probability passes t1, otherwise tactic if the summed probability passes t2, otherwise defer.
             t1 and t2 are the lowest values with class-balanced validation accuracy of at least 90% among answered flows.

Output: results/attack_mapping_uwf_v1/ (summary.json, per_technique.csv)
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data/datasets/uwf_zeekdata"
MANIFEST = ROOT / "configs/uwf_zeekdata_manifest_v1.json"
OUT = ROOT / "results/attack_mapping_uwf_v1"
NUMERIC = ["duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts", "orig_ip_bytes", "resp_ip_bytes", "missed_bytes", "dest_port_zeek"]
CATEGORICAL = ["proto", "service", "conn_state"]
HISTORY = list("ShAaDdFfRrCcGgTtWwIiQq^")
SEED, SEEDS, CAP, SAMPLE, MIN_TRAIN, MIN_TEST, TARGET = 42, (42, 43, 44), 5000, 100, 20, 5, 0.90
PORT = "dest_port_zeek"
# Zeek documentation, conn.log conn_state
STATES = {"S0": "connection attempt seen, no reply", "S1": "connection established, not terminated", "SF": "normal establishment and termination",
          "REJ": "connection attempt rejected", "S2": "established, close attempt by the originator, no reply from the responder",
          "S3": "established, close attempt by the responder, no reply from the originator", "RSTO": "established, originator aborted (sent a reset)",
          "RSTR": "responder sent a reset", "RSTOS0": "originator sent a SYN followed by a reset, no SYN-ACK from the responder",
          "RSTRH": "responder sent a SYN-ACK followed by a reset, no SYN from the originator",
          "SH": "originator sent a SYN followed by a FIN, no SYN-ACK from the responder", "SHR": "responder sent a SYN-ACK followed by a FIN, no SYN from the originator",
          "OTH": "no SYN seen, midstream traffic"}


def load() -> pd.DataFrame:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    parts = []
    for name in sorted(manifest):
        frame = pd.read_parquet(DATA / name, columns=[*NUMERIC, *CATEGORICAL, "history", "label_technique", "label_binary"])
        frame = frame[(frame["label_binary"] == "True") & frame["label_technique"].str.fullmatch(r"T\d{4}(\.\d{3})?", na=False)]
        if len(frame):
            capture, week = name.split("/")[:2]
            parts.append(frame.assign(capture=capture, week=week, technique=frame["label_technique"].str[:5]))
    data = pd.concat(parts, ignore_index=True)
    data[CATEGORICAL] = data[CATEGORICAL].fillna("none").astype(str)
    data["history"] = data["history"].fillna("").astype(str)
    data[NUMERIC] = data[NUMERIC].apply(pd.to_numeric, errors="coerce").fillna(-1.0)
    data["pattern"] = pd.util.hash_pandas_object(data[[*NUMERIC, *CATEGORICAL, "history"]], index=False)
    return data


def distinct(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.drop_duplicates(["pattern", "technique"]).sample(frac=1, random_state=SEED)
    return frame.groupby("technique").head(CAP).reset_index(drop=True)


class Mapper:
    def __init__(self, train: pd.DataFrame, seed: int, port: bool):
        counts = train["technique"].value_counts()
        self.train = train[train["technique"].isin(counts[counts >= MIN_TRAIN].index)]
        self.columns = [c for c in NUMERIC if port or c != PORT]
        self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(self.train[CATEGORICAL])
        self.forest = RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced_subsample", random_state=seed, n_jobs=6)
        self.forest.fit(self.matrix(self.train), self.train["technique"])
        self.classes = list(self.forest.classes_)

    def matrix(self, frame: pd.DataFrame) -> np.ndarray:
        letters = np.stack([frame["history"].str.contains(c, regex=False).to_numpy() for c in HISTORY], axis=1)
        return np.hstack([frame[self.columns].to_numpy(float), self.encoder.transform(frame[CATEGORICAL]), letters])

    def probabilities(self, frame: pd.DataFrame) -> np.ndarray:
        return self.forest.predict_proba(self.matrix(frame))


def balanced(correct: np.ndarray, truth: pd.Series, rows: np.ndarray | None = None) -> float:
    """Mean over techniques of the share of correct flows."""
    rows = np.ones(len(truth), bool) if rows is None else rows
    return float(pd.Series(np.asarray(correct)[rows], dtype=float).groupby(truth.to_numpy()[rows]).mean().mean())


def lowest_threshold(score: np.ndarray, correct: np.ndarray, truth: pd.Series, rows: np.ndarray) -> float:
    for t in np.round(np.arange(0.20, 1.0, 0.01), 2):
        answered = rows & (score >= t)
        if not answered.any():
            break
        if balanced(correct, truth, answered) >= TARGET:
            return float(t)
    return 1.01  # never answer at this level


class Deferral:
    def __init__(self, mapper: Mapper, tactics: dict[str, set[str]]):
        self.mapper, self.tactics = mapper, tactics
        self.names = sorted(set().union(*(tactics[c] for c in mapper.classes)))
        self.member = np.array([[n in tactics[c] for n in self.names] for c in mapper.classes], float)

    def raw(self, frame: pd.DataFrame) -> tuple:
        p = self.mapper.probabilities(frame)
        q = p @ self.member
        technique = np.asarray(self.mapper.classes)[p.argmax(axis=1)]
        tactic = np.asarray(self.names)[q.argmax(axis=1)]
        right = technique == frame["technique"].to_numpy()
        right_tactic = np.array([t in self.tactics[y] for t, y in zip(tactic, frame["technique"])])
        return p.max(axis=1), right, q.max(axis=1), right_tactic

    def tune(self, frame: pd.DataFrame) -> None:
        s1, ok1, s2, ok2 = self.raw(frame)
        self.t1 = lowest_threshold(s1, ok1, frame["technique"], np.ones(len(frame), bool))
        self.t2 = lowest_threshold(s2, ok2, frame["technique"], s1 < self.t1)

    def outcome(self, frame: pd.DataFrame) -> np.ndarray:
        s1, ok1, s2, ok2 = self.raw(frame)
        return np.where(s1 >= self.t1, np.where(ok1, "technique right", "technique wrong"),
                        np.where(s2 >= self.t2, np.where(ok2, "tactic right", "tactic wrong"), "deferred"))


def number(value: float) -> str:
    return "unknown" if value < 0 else f"{value:g}"


def cards(row: pd.Series) -> dict[str, str]:
    fields = [("proto", "proto"), ("service", "service"), ("conn_state", "conn_state"), ("history", "history"), *((c, c) for c in NUMERIC)]
    raw = "\n".join(["Source: Zeek network-flow record", *(f"{n}: {row[c] if isinstance(row[c], str) else number(row[c])}" for c, n in fields)])
    port = "" if row[PORT] < 0 else f" on port {row[PORT]:g}"
    words = (f"Network connection over {row['proto']} to {row['service'] if row['service'] != 'none' else 'an unidentified'} service{port}. "
             f"Outcome: {STATES.get(row['conn_state'], 'unknown')}. It lasted {number(row['duration'])} seconds. "
             f"The source sent {number(row['orig_pkts'])} packets and {number(row['orig_bytes'])} bytes; "
             f"the destination returned {number(row['resp_pkts'])} packets and {number(row['resp_bytes'])} bytes.")
    return {"field card": raw, "plain words": words}


def rank_scores(ranks: np.ndarray, truth: pd.Series) -> dict:
    return {"recall_at_1": balanced(ranks == 1, truth), "recall_at_5": balanced(ranks <= 5, truth), "mrr": balanced(1 / ranks, truth)}


def retrieval(retriever, sample: pd.DataFrame, closed: list[str]) -> tuple[dict, dict]:
    ranks, top = {}, {}
    for _, row in sample.iterrows():
        for style, query in cards(row).items():
            for method in ("bm25", "semantic", "hybrid"):
                found = retriever.retrieve(query, top_k=len(retriever.techniques), method=method)
                order = list(dict.fromkeys(item["id"][:5] for item in found))
                for scope, names in (("all techniques", order), ("training techniques", [i for i in order if i in closed])):
                    name = f"{method}, {style}, {scope}"
                    ranks.setdefault(name, []).append(names.index(row["technique"]) + 1 if row["technique"] in names else np.inf)
                    top.setdefault(name, []).append(names[0] if names else None)
    return {k: rank_scores(np.array(v, float), sample["technique"]) for k, v in ranks.items()}, top


def study(name: str, train: pd.DataFrame, valid: pd.DataFrame, tests: dict[str, pd.DataFrame], retriever, tactics) -> tuple[dict, list]:
    mappers = {port: [Mapper(train, s, port) for s in SEEDS] for port in (True, False)}
    known = mappers[True][0].classes
    common = train["technique"].value_counts().index[0]
    valid = valid[valid["technique"].isin(known)].reset_index(drop=True)
    rules = [Deferral(m, tactics) for m in mappers[True]]
    for rule in rules:
        rule.tune(valid)
    result, table = {"training_techniques": train["technique"].value_counts().loc[known].to_dict(), "thresholds": [[r.t1, r.t2] for r in rules], "tests": {}}, []
    trained = set(train["pattern"]) | set(valid["pattern"])
    for test_name, full in tests.items():
        counts = full["technique"].value_counts()
        test = full[full["technique"].isin(counts[counts >= MIN_TEST].index)].reset_index(drop=True)
        truth = test["technique"]
        in_training = truth.isin(known).to_numpy()
        new = ~test["pattern"].isin(trained).to_numpy()
        block = {"distinct_flows": counts.to_dict(), "too_few_to_score": sorted(counts[counts < MIN_TEST].index), "not_in_training": sorted(set(truth) - set(known)),
                 "share_of_patterns_not_seen": float(new.mean()), "baseline_recall_at_1": balanced(truth == common, truth), "learned": {}, "deferral": {}}
        for port, label in ((True, "with port"), (False, "without port")):
            runs = []
            for m in mappers[port]:
                p = m.probabilities(test)
                predicted = np.asarray(m.classes)[p.argmax(axis=1)]
                order = np.argsort(-p, axis=1, kind="stable")
                position = {c: i for i, c in enumerate(m.classes)}
                ranks = np.array([np.flatnonzero(order[i] == position[y])[0] + 1 if y in position else np.inf for i, y in enumerate(truth)], float)
                runs.append({**rank_scores(ranks, truth), "macro_f1": float(f1_score(truth, predicted, labels=sorted(set(truth)), average="macro", zero_division=0)),
                             "recall_at_1_known": balanced(ranks == 1, truth, in_training),
                             "recall_at_1_new_patterns": balanced(ranks == 1, truth, new) if new.any() else None})
            block["learned"][label] = {k: {"mean": float(np.mean([r[k] for r in runs])), "by_seed": [r[k] for r in runs]} for k in runs[0] if runs[0][k] is not None}
        outcomes = [r.outcome(test) for r in rules]
        levels = ("technique right", "technique wrong", "tactic right", "tactic wrong", "deferred")
        block["deferral"]["class_balanced_share"] = {k: float(np.mean([balanced(o == k, truth) for o in outcomes])) for k in levels}
        per = pd.concat([pd.crosstab(truth, o, normalize="index").reindex(columns=levels, fill_value=0) for o in outcomes]).groupby(level=0).mean()
        sample = test.groupby("technique").sample(frac=1, random_state=SEED).groupby("technique").head(SAMPLE).reset_index(drop=True)
        block["retrieval_flows"] = len(sample)
        block["retrieval"], top = retrieval(retriever, sample, known)
        predicted = np.asarray(known)[mappers[True][0].probabilities(sample).argmax(axis=1)]
        block["learned_on_the_retrieval_flows_recall_at_1"] = balanced(predicted == sample["technique"].to_numpy(), sample["technique"])
        block["most_frequent_top1"] = {k: pd.Series(v).value_counts().head(3).to_dict() for k, v in top.items()}
        best = {k: pd.Series(np.array(v) == sample["technique"].to_numpy()).groupby(sample["technique"]).mean() for k, v in top.items()}
        for technique, row in per.iterrows():
            table.append({"study": name, "test": test_name, "technique": technique, "flows": int(counts[technique]), "in_training": technique in known, **row.to_dict(),
                          **{f"recall@1 {k}": float(v[technique]) for k, v in best.items() if k.startswith(("semantic", "hybrid"))}})
        result["tests"][test_name] = block
        print(name, test_name, json.dumps({k: block[k] for k in ("distinct_flows", "not_in_training", "share_of_patterns_not_seen", "baseline_recall_at_1", "learned",
                                                              "deferral", "retrieval", "learned_on_the_retrieval_flows_recall_at_1")}, indent=1), flush=True)
    return result, table


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    from src.triage.mitre_retrieval import MitreRetriever

    started, data, retriever = time.perf_counter(), load(), MitreRetriever()
    tactics = {i: set(retriever.technique_ids[i]["tactics"]) for i in data["technique"].unique()}
    main24 = data[data["capture"] == "UWF-ZeekData24"]
    weeks = sorted(main24["week"].unique())
    if len(weeks) != 5:
        raise RuntimeError(f"Expected five attack weeks in UWF-ZeekData24, found {weeks}")
    results, rows = {}, []
    parts = [distinct(main24[main24["week"].isin(w)]) for w in (weeks[:3], weeks[3:4], weeks[4:])]
    results["within"], table = study("within", parts[0], parts[1], {"UWF-ZeekData24 week 5": parts[2]}, retriever, tactics)
    rows += table
    source = distinct(data[data["capture"].isin(["UWF-ZeekData24", "UWF-ZeekDataFall22"])])
    held = source["pattern"].isin(source["pattern"].drop_duplicates().sample(frac=0.2, random_state=SEED))
    tests = {c: distinct(data[data["capture"] == c]) for c in ("UWF-ZeekDataFall24-2", "UWF-ZeekDataSum25-1")}
    results["across"], table = study("across", source[~held], source[held], {k: v for k, v in tests.items() if len(v)}, retriever, tactics)
    rows += table
    OUT.mkdir(parents=True)
    summary = {"experiment": "attack_mapping_uwf_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__,
               "attack_flows": data.groupby(["capture", "technique"]).size().unstack(0).fillna(0).astype(int).to_dict(), "corpus_version": retriever.corpus_version,
               "results": results, "runtime_seconds": round(time.perf_counter() - started, 1)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "per_technique.csv", index=False)
    print("saved", OUT.relative_to(ROOT), summary["runtime_seconds"], "s")


if __name__ == "__main__":
    main()
