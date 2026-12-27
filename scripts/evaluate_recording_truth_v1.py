"""Why are the rare attack types hardly ever named right, and why does one normal flow in four raise an alert? (27 Dec 2026)

Asked by the guide (points 31, 32, 33). Nothing is trained, tuned or chosen here. The app's saved predictions for the official test
file are read again (results/analyst_workload_v1/per_flow.csv.gz), and the full records of UNSW-NB15 (2,540,047) say more about each flow
than the official files do.

What was known before this plan: a count over the full records showed that one and the same connection is often listed under several
attack names, and that the official files hold nearly all normal flows that look like attacks. The scores below were not known.

Part A, names
  A connection   records with the same two addresses, two ports, protocol, first and last second, duration and bytes both ways.
  Its names      all attack names under which the full records list this connection.
  A test flow    is matched to the records with the same values in the 41 fields that both sources share (all but "rate", which is
                 calculated) and the same attack name. If it matches several connections, the one with the FEWEST names counts, so the
                 result cannot be flattered by a chance match.
  Measures       share of the test flows of each type whose connection carries more than one name; recall per type and accuracy, first by the
                 one name in the test file (the usual score), then with every name of the connection counted as right, and for the flows
                 whose connection has one name only. The same with the app's short list of possible types.
  Reading        the usual score stays the main score of the project, because published work uses it. The second one says how much of the
                 error is a wrong answer and how much is a connection with several names.

Part B, false alerts
  Question       which share of ALL normal records of the recording does the app call an attack?
  Data           every normal record. Records outside both official files: the saved result of the independent test
                 (results/unsw_full_independent_v1). Records in the official test file: predicted here by the app's classifier. Records in the
                 official training file: the held-out predictions of the training folds, because the model has seen these flows.
  Measures       share called an attack in each part and over the whole recording, weighted by the number of records; the same for confident
                 alerts (at or above the app's threshold); of 100 alerts in the whole recording, how many are real attacks; and which share of
                 the normal flows in each part has the packet lifetimes (TTL values) that attack flows have.

Usage: python -I scripts/evaluate_recording_truth_v1.py   -> results/recording_truth_v1/summary.json (once)

Added after the result was seen: a connection with seven names makes almost every answer right. The option "control" counts how often the
constant answer "Exploits" would be right when every name of the connection counts -> results/recording_truth_v1/control.json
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
from prepare_unsw_full_v1 import FULL, PREPARED, TEXT, fields, vector_hash  # noqa: E402

OUT = ROOT / "results/recording_truth_v1"
OFFICIAL = {n: ROOT / f"data/datasets/unsw_nb15/UNSW_NB15_{n}ing-set.csv" for n in ("train", "test")}
APP, HELD_OUT = ROOT / "results/analyst_workload_v1/per_flow.csv.gz", ROOT / "results/unsw_classifier_selection_v3/training_held_out_scores.npz"
MODEL, INDEPENDENT = ROOT / "models/unsw_nb15_blend_v3", ROOT / "results/unsw_full_independent_v1/summary.json"
CONNECTION = {0: "src", 1: "sport", 2: "dst", 3: "dport", 4: "proto", 6: "dur", 7: "sbytes", 8: "dbytes", 28: "first", 29: "last", 47: "cat"}
ATTACK_TTL = {(254, 252), (254, 0), (62, 252)}  # 99% of the attack records


def connections() -> pd.DataFrame:
    """The attack records with an identifier of their connection, in the order of the prepared file."""
    parts = [pd.read_csv(FULL / f"UNSW-NB15_{i}.csv", header=None, usecols=list(CONNECTION), names=range(49), dtype=str, keep_default_na=False,
                         encoding="utf-8-sig") for i in range(1, 5)]
    frame = pd.concat(parts, ignore_index=True).rename(columns=CONNECTION)
    frame["cat"] = frame["cat"].str.strip().replace({"": "Normal", "Backdoors": "Backdoor"})
    frame["connection"] = pd.util.hash_pandas_object(frame[[c for c in CONNECTION.values() if c != "cat"]], index=False).to_numpy()
    return frame[["connection", "cat"]]


def names_of_test_flows(test: pd.DataFrame, shared: list[str]) -> tuple[list[frozenset | None], dict]:
    records = connections()
    prepared = pd.read_parquet(PREPARED, columns=["vector_hash", "attack_cat"])
    if len(records) != len(prepared) or not (records["cat"].to_numpy() == prepared["attack_cat"].to_numpy()).all():
        raise SystemExit("The full records and the prepared file are not in the same order.")
    records["vector"] = prepared["vector_hash"].to_numpy()
    attacks = records[records["cat"] != "Normal"]
    names = attacks.groupby("connection")["cat"].agg(lambda s: frozenset(s))
    size = names.map(len)
    many = attacks["connection"].map(size)
    in_recording = {c: {"records": int(len(p)), "with_several_names": float((p > 1).mean())} for c, p in many.groupby(attacks["cat"])}
    best = attacks.assign(size=many).sort_values("size", kind="stable").drop_duplicates(["vector", "cat"]).set_index(["vector", "cat"])["connection"]
    found = [names.get(best.get((v, c))) if c != "Normal" else frozenset({"Normal"}) for v, c in zip(vector_hash(test, shared), test["attack_cat"])]
    return found, {"per_type": in_recording, "all_attack_records": float((many > 1).mean()), "connections_with_several_names": int((size > 1).sum()),
                   "most_names_of_one_connection": int(size.max()),
                   "also_listed_as_normal": int(records.loc[records["cat"] == "Normal", "connection"].isin(names.index).sum())}


def part_a() -> dict:
    from src.pipeline.category_list import load_limits, possible_categories
    from src.model_file import load_beside

    shared = [c for c in fields() if c != "rate"]
    test = pd.read_csv(OFFICIAL["test"], low_memory=False)
    test["attack_cat"] = test["attack_cat"].astype(str).str.strip()
    for c in TEXT:
        test[c] = test[c].astype(str).str.strip()
    saved = pd.read_csv(APP).set_index("official_test_id").loc[test["id"]]
    names, recording = names_of_test_flows(test, shared)
    truth, said = test["attack_cat"].to_numpy(), saved["predicted"].to_numpy()
    model = load_beside(MODEL / "classifier.joblib")
    classes = list(model.classes_)
    limits = load_limits(ROOT / "configs/category_limits_v1.json", classes)
    model.set_threads(8)
    p = model.predict_proba(test[fields()])
    if (np.asarray(classes)[p.argmax(axis=1)] != said).any():
        raise SystemExit("The saved predictions are not those of the app's classifier.")
    lists = [set(possible_categories(dict(zip(classes, map(float, row))), limits)) for row in p]
    matched = np.array([n is not None for n in names])
    names = [n if n is not None else frozenset({t}) for n, t in zip(names, truth)]  # unmatched flows keep their one name
    many = np.array([len(n) > 1 for n in names])
    frame = pd.DataFrame({"type": truth, "many": many, "one_name": said == truth, "any_name": [s in n for s, n in zip(said, names)],
                          "list_one_name": [t in x for t, x in zip(truth, lists)], "list_any_name": [bool(n & x) for n, x in zip(names, lists)]})

    def scores(rows: pd.DataFrame) -> dict:
        clear = rows[~rows["many"]]
        return {"flows": int(len(rows)), "connection_has_several_names": float(rows["many"].mean()), "right_by_the_one_name": float(rows["one_name"].mean()),
                "right_by_any_name_of_the_connection": float(rows["any_name"].mean()),
                "flows_with_one_name": int(len(clear)), "right_where_the_connection_has_one_name": float(clear["one_name"].mean()) if len(clear) else None,
                "list_holds_the_one_name": float(rows["list_one_name"].mean()), "list_holds_any_name": float(rows["list_any_name"].mean())}

    attacks = frame[frame["type"] != "Normal"]
    wrong = attacks[~attacks["one_name"]]
    return {"recording": recording, "test_flows_matched": float(matched.mean()), "attack_flows_matched": float(matched[truth != "Normal"].mean()),
            "all_flows": scores(frame), "attack_flows": scores(attacks), "per_type": {c: scores(r) for c, r in frame.groupby("type")},
            "mean_recall_of_the_ten_types": {k: float(frame.groupby("type")[k].mean().mean()) for k in ("one_name", "any_name")},
            "wrong_attack_answers_that_are_another_name_of_the_connection": float(wrong["any_name"].mean())}


def control(answer: str = "Exploits") -> None:
    test = pd.read_csv(OFFICIAL["test"], low_memory=False)
    test["attack_cat"] = test["attack_cat"].astype(str).str.strip()
    for c in TEXT:
        test[c] = test[c].astype(str).str.strip()
    names, _ = names_of_test_flows(test, [c for c in fields() if c != "rate"])
    truth = test["attack_cat"].to_numpy()
    right = pd.Series([answer in (n or {t}) for n, t in zip(names, truth)])
    attack = truth != "Normal"
    result = {"answer": answer, "attack_flows_right_by_any_name": float(right[attack].mean()), "per_type": right[attack].groupby(truth[attack]).mean().to_dict()}
    (OUT / "control.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))


def part_b() -> dict:
    from src.model_file import load_beside

    model = load_beside(MODEL / "classifier.joblib")
    model.set_threads(8)
    classes, columns = list(model.classes_), fields()
    normal, tau = classes.index("Normal"), json.loads((MODEL / "metadata.json").read_text(encoding="utf-8"))["abstention_threshold"]
    keep = [*columns, "attack_cat", "label", "in_official_train", "in_official_test", "independent", "vector_hash"]
    d = pd.read_parquet(PREPARED, columns=keep, filters=[("label", "==", 0)])
    like_attack = pd.Series(list(zip(d["sttl"].astype(int), d["dttl"].astype(int))), index=d.index).isin(ATTACK_TTL)
    train = pd.read_csv(OFFICIAL["train"], low_memory=False)
    for c in TEXT:
        train[c] = train[c].astype(str).str.strip()
    held_out = np.load(HELD_OUT)["probabilities"].astype(float) * model.factors
    held_out /= held_out.sum(axis=1, keepdims=True)
    by_vector = pd.DataFrame({"v": vector_hash(train, [c for c in columns if c != "rate"]), "alert": held_out.argmax(axis=1) != normal,
                              "sure": (held_out.argmax(axis=1) != normal) & (held_out.max(axis=1) >= tau)}).groupby("v").mean()
    saved = json.loads(INDEPENDENT.read_text(encoding="utf-8"))["primary_app"]
    parts = {"in the official training file": d["in_official_train"], "only in the official test file": d["in_official_test"] & ~d["in_official_train"],
             "in neither file": d["independent"]}
    assert sum(int(m.sum()) for m in parts.values()) == len(d)
    out = {}
    for name, mask in parts.items():
        rows = d[mask]
        if name == "in neither file":
            alert, sure = 1 - saved["normal_kept"]["value"], saved["normal_confident_false_alert"]["value"]
        elif name == "in the official training file":
            hit = by_vector.reindex(rows["vector_hash"])
            assert hit["alert"].notna().all()
            alert, sure = float(hit["alert"].mean()), float(hit["sure"].mean())
        else:
            p = model.predict_proba(rows[columns])
            wrong = p.argmax(axis=1) != normal
            alert, sure = float(wrong.mean()), float((wrong & (p.max(axis=1) >= tau)).mean())
        out[name] = {"normal_records": int(len(rows)), "with_the_ttl_values_of_attacks": float(like_attack[mask].mean()), "called_an_attack": alert, "called_an_attack_confidently": sure}
    n = np.array([v["normal_records"] for v in out.values()], float)
    whole = {k: float(np.average([v[k] for v in out.values()], weights=n)) for k in ("with_the_ttl_values_of_attacks", "called_an_attack", "called_an_attack_confidently")}
    look = like_attack & ~d["independent"]
    attacks = pd.read_parquet(PREPARED, columns=["label"])["label"].sum()
    false = whole["called_an_attack"] * n.sum()
    return {"parts": out, "whole_recording": {"normal_records": int(n.sum()), **whole},
            "normal_records_that_look_like_attacks": int(like_attack.sum()), "of_these_in_an_official_file": float(look.sum() / like_attack.sum()),
            "false_alerts_in_the_recording": round(false), "attack_records": int(attacks),
            "attacks_among_100_alerts_if_every_attack_is_found": float(100 * attacks / (attacks + false))}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    started = time.perf_counter()
    summary = {"experiment": "recording_truth_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "names": part_a(), "false_alerts": part_b(), "seconds": round(time.perf_counter() - started)}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("names", "false_alerts", "seconds")}, indent=1))


if __name__ == "__main__":
    control() if sys.argv[1:] == ["control"] else main()
