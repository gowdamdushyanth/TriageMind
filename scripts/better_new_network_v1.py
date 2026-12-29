"""A new network, better: the seven counts also without answers, and a limit learned from the network itself (plan of 29 Dec 2026, before any score of this script).

Why        On the live home network (results/live_network_v1) ordinary traffic alone reached a ROC-AUC of 0.44, and with 20 answers only 64% of the scan flows were marked although the
           order was nearly perfect (0.993). Two causes are visible in the code. "ordinary traffic alone" looks at six fields of ONE flow, and one flow of a port scan is ordinary; work on
           scan detection counts connections between the same two ends instead. And the limit is 0.5 on every network, although 20 answers hold only two or three attacks.
Changes    1 ordinary traffic alone, ways compared:  six   as in the app today
                                                     add   the seven counts over the last 100 connections as further columns of four of the five methods (the fifth compares with
                                                           attacks of UNSW-NB15 and keeps the six fields)
                                                     own   the mean of "six" and of the same four methods on the seven counts alone
           2 the limit with 20 answers:  half  0.5 as today
                                         q99, q98, q95  the value that 1, 2 or 5 in 100 ordinary flows of the recording pass. Each is scored by a model that did not learn from it (three parts)
                                         low   the smaller one of 0.5 and q99
Develop    the 14 recordings of CTU-13 and IoT-23 (results/joined_detector_v1), 4 repeats, clean and with 5% hidden attacks. Their scores with today's ways were known.
Choice     1 the way with the highest mean ROC-AUC (mean of the two collections, mean of clean and 5% hidden)
           2 the limit that marks most attacks (same mean) among those that mark at most 2% of the ordinary flows of clean recordings; the others are not allowed
Test       once, with the choice: GeNIS (10 repeats; it helped to develop the joined detector on 27 Dec, but no choice of this script) and the live home network (10 repeats of the answers, as before).
Adoption   each change goes into the app only if it is better than today's way on BOTH test networks: 1 a higher mean ROC-AUC; 2 more attacks marked with at most 3% of the ordinary flows marked.
Limits     The idea came from the bad result on the live network, so that network is no independent test of the idea, only of the choice. It holds port scans only. A new recording is needed for a
           fresh test. On an unknown network every alert still goes to a person.

Usage: python scripts/better_new_network_v1.py develop | test   -> results/better_new_network_v1/choice.json, test.json (test: once)
       python scripts/better_new_network_v1.py app              -> app.json: the same networks scored by the code of the app after the adoption (added after the test; chooses nothing)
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
from scipy.stats import rankdata
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.pipeline import joined_detector as j, ordinary_traffic as o  # noqa: E402
from src.pipeline.local_detector import FIELDS  # noqa: E402

OUT, DATA = ROOT / "results/better_new_network_v1", ROOT / "data/derived/fresh_networks_v1"
REPEATS, JOBS, FOUR = 4, 4, ("near", "isolation", "density", "shuffled")
QUANTILES = {"q99": 0.99, "q98": 0.98, "q95": 0.95}
WAYS, LIMITS = ("six", "add", "own"), ("half", *QUANTILES, "low")


def scores(way: str, x: np.ndarray, z: np.ndarray, seed: int) -> np.ndarray:
    """The four methods of ordinary_traffic.unusual on any columns."""
    rng = np.random.default_rng(seed)
    if way == "near":
        return NearestNeighbors(n_neighbors=5).fit(x).kneighbors(z)[0][:, -1]
    if way == "isolation":
        return -IsolationForest(n_estimators=300, max_samples=min(1024, len(x)), random_state=seed, n_jobs=1).fit(x).score_samples(z)
    if way == "density":
        return -GaussianMixture(min(12, len(x) // 40), reg_covar=1e-2, random_state=seed).fit(x).score_samples(z)
    return o.forest(x, np.column_stack([rng.permutation(c) for c in x.T]), seed).predict_proba(z)[:, 1]


def alone(recording: pd.DataFrame, file: pd.DataFrame, known: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    fields = o.Fields("B").fit(recording)
    x, z = fields.transform(recording), fields.transform(file)
    logs = [np.log1p(f[list(j.COUNTS)].to_numpy(float).clip(min=0)) for f in (recording, file)]
    middle, width = logs[0].mean(axis=0), np.maximum(logs[0].std(axis=0), 0.1)
    c, d = ((v - middle) / width for v in logs)
    swap = o.unusual("swap", "B", recording, [file], known, seed)[0]
    rank = lambda parts: np.mean([rankdata(p) for p in parts], axis=0)  # noqa: E731
    six = rank([*(scores(w, x, z, seed) for w in FOUR), swap])
    return {"six": six, "add": rank([*(scores(w, np.hstack([x, c]), np.hstack([z, d]), seed) for w in FOUR), swap]), "own": (six + rank([scores(w, c, d, seed) for w in FOUR])) / 2}


def with_answers(recording: pd.DataFrame, file: pd.DataFrame, answers: dict[int, bool], seed: int) -> tuple[np.ndarray, dict[str, float]]:
    chance = j.attack_chances(recording, file, answers, seed)
    if chance is None:
        return np.full(len(file), 0.5), dict.fromkeys(LIMITS, 0.5)
    scale, rows, y = j.Scale(recording, file, j.has_counts(recording, file)), np.array(list(answers)), np.array(list(answers.values()), float)
    known, asked = scale(recording), scale(file)[rows]
    part, held = np.random.default_rng(seed).permutation(len(known)) % 3, np.empty(len(known))
    for p in range(3):
        rest = known[part != p]
        model = RandomForestClassifier(j.TREES, max_features=0.5, random_state=seed, n_jobs=1).fit(np.vstack([rest, asked]), np.r_[np.zeros(len(rest)), y],
                                                                                                    sample_weight=np.r_[np.full(len(rest), j.WEIGHT / len(rest)), np.ones(len(y))])
        held[part == p] = model.predict_proba(known[part == p])[:, 1]
    if not y.all():
        held = (held + RandomForestClassifier(j.TREES, max_features="sqrt", random_state=seed, n_jobs=1).fit(asked, y).predict_proba(known)[:, 1]) / 2
    limits = {"half": 0.5} | {n: float(np.quantile(held, q)) for n, q in QUANTILES.items()}
    return chance, limits | {"low": min(0.5, limits["q99"])}


def measure(recording: pd.DataFrame, file: pd.DataFrame, y: np.ndarray, known: pd.DataFrame, seed: int, unusual: bool = True) -> dict:
    warnings.simplefilter("ignore")
    out = {f"auc {w}": float(roc_auc_score(y, v)) for w, v in alone(recording, file, known, seed).items()} if unusual else {}
    asked = j.flows_to_ask(recording, file, seed=seed)
    chance, limits = with_answers(recording, file, {i: bool(y[i]) for i in asked}, seed)
    rest = np.setdiff1d(np.arange(len(y)), asked)
    out["auc 20 answers"] = float(roc_auc_score(y[rest], chance[rest]))
    for n, limit in limits.items():
        marked = chance[rest] >= limit if n == "half" else chance[rest] > limit
        if n == "low":
            marked = chance[rest] >= limit if limit == 0.5 else chance[rest] > limit
        out |= {f"attacks {n}": float(marked[y[rest] == 1].mean()), f"ordinary {n}": float(marked[y[rest] == 0].mean())}
    return out


def draw(flows: pd.DataFrame, hidden: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """As in joined_detector_v1.py: up to 2,000 ordinary flows to learn from, then up to 1,000 others and 1,000 attacks."""
    ordinary, attack = (flows[flows["label"] == v].sample(frac=1, random_state=seed) for v in (0, 1))
    size = 2_000 if len(ordinary) >= 4_000 else len(ordinary) // 2
    inside = min(round(size * hidden), len(attack) // 2)
    file = pd.concat([ordinary.iloc[size:size + 1_000], attack.iloc[inside:inside + 1_000]]).sample(frac=1, random_state=seed).reset_index(drop=True)
    return pd.concat([ordinary.iloc[:size - inside], attack.iloc[:inside]]).reset_index(drop=True), file, file["label"].to_numpy()


def save(name: str, result: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps({"experiment": "better_new_network_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), **result}, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


def develop() -> None:
    if (OUT / "choice.json").exists():
        raise SystemExit("Already chosen.")
    known, sets = pd.read_csv(o.KNOWN_ATTACKS), {}
    for path in sorted(DATA.glob("*.parquet")):
        frame = pd.read_parquet(path)
        if (frame["label"] == 0).sum() >= 1_000 and (frame["label"] == 1).sum() >= 100:
            sets[path.stem] = frame
    plan = [(n, h, i) for n in sets for h in (0.0, 0.05) for i in range(REPEATS)]
    # one small worker for each repeat: only the drawn flows are sent, not the whole recording
    runs = Parallel(n_jobs=JOBS)(delayed(measure)(*draw(sets[n], h, i), known, i) for n, h, i in plan)
    table = pd.DataFrame([{"capture": n, "family": n.split()[0], "hidden": h, **r} for (n, h, _), r in zip(plan, runs)])
    each = table.groupby(["family", "hidden", "capture"]).mean()
    mean = each.groupby(["family", "hidden"]).mean().groupby("hidden").mean()
    way = max(WAYS, key=lambda w: mean[f"auc {w}"].mean())
    allowed = [n for n in LIMITS if mean.loc[0.0, f"ordinary {n}"] <= 0.02]
    limit = max(allowed, key=lambda n: mean[f"attacks {n}"].mean())
    save("choice.json", {"way": way, "limit": limit, "allowed_limits": allowed, "captures": len(sets), "mean": {str(h): r.round(4).to_dict() for h, r in mean.iterrows()},
                         "lowest_capture": {c: float(each.xs(0.0, level="hidden")[c].min().round(4)) for c in each.columns if c.startswith("auc")}})


def networks() -> tuple[pd.DataFrame, tuple[pd.DataFrame, pd.DataFrame, np.ndarray]]:
    genis = pd.read_parquet(ROOT / "data/derived/genis_60s_v1.parquet", columns=[*FIELDS, *j.COUNTS, "label", "kind"]).drop_duplicates([*FIELDS, "label"])
    size = int(genis.loc[genis["label"] == 1, "kind"].value_counts().min())  # the same number of every attack type, as in normal_only_v1.py
    even = pd.concat([genis[genis["label"] == 0], *(g.sample(min(size, 2_000), random_state=0) for _, g in genis[genis["label"] == 1].groupby("kind"))])
    ordinary, live = (pd.read_csv(ROOT / f"data/live_network_v1/{n}.csv") for n in ("ordinary", "test"))
    home, flows = j.recording(ordinary), j.with_counts(live)
    truth = live.loc[flows.index, "label"].to_numpy()
    return even, (home, flows.reset_index(drop=True), truth)


def test() -> None:
    if (OUT / "test.json").exists():
        raise SystemExit("Already tested.")
    choice, known = json.loads((OUT / "choice.json").read_text(encoding="utf-8")), pd.read_csv(o.KNOWN_ATTACKS)
    even, (home, flows, truth) = networks()
    tasks = [("GeNIS", *draw(even, 0.0, i), i) for i in range(10)] + [("live home network", home, flows, truth, i) for i in range(10)]
    runs = Parallel(n_jobs=JOBS)(delayed(measure)(r, f, y, known, i) for _, r, f, y, i in tasks)
    table = pd.DataFrame([{"network": t[0], **r} for t, r in zip(tasks, runs)])
    mean, low = table.groupby("network").mean(), table.groupby("network").min()
    w, n = choice["way"], choice["limit"]
    first = w != "six" and bool((mean[f"auc {w}"] > mean["auc six"]).all())
    second = n != "half" and bool(((mean[f"attacks {n}"] > mean["attacks half"]) & (mean[f"ordinary {n}"] <= 0.03)).all())
    save("test.json", {"way": w, "limit": n, "adopt_way": first, "adopt_limit": second, "mean": {k: r.round(4).to_dict() for k, r in mean.iterrows()}, "lowest_repeat": {k: r.round(4).to_dict() for k, r in low.iterrows()}})


def app() -> None:
    """After the adoption: does the code of the app give what was tested? The tested ways and networks again, nothing is chosen."""
    choice, known = json.loads((OUT / "test.json").read_text(encoding="utf-8")), pd.read_csv(o.KNOWN_ATTACKS)
    genis, live = networks()
    rows = []
    for name, sets in (("GeNIS", [(*draw(genis, 0.0, i), i) for i in range(10)]), ("live home network", [(*live, i) for i in range(10)])):
        runs = Parallel(n_jobs=8)(delayed(app_run)(r, f, y, known if i < (10 if name == "GeNIS" else 1) else None, i) for r, f, y, i in sets)
        rows.append({"network": name, **pd.DataFrame(runs).mean().round(4).to_dict()})
    save("app.json", {"app": rows, "tested": {n: {k: v for k, v in m.items() if k in ("auc six", "auc add", "attacks low", "ordinary low")} for n, m in choice["mean"].items()}})


def app_run(recording: pd.DataFrame, file: pd.DataFrame, y: np.ndarray, known: pd.DataFrame | None, seed: int) -> dict:
    warnings.simplefilter("ignore")
    asked = j.flows_to_ask(recording, file, seed=seed)
    answers, rest = {i: bool(y[i]) for i in asked}, np.setdiff1d(np.arange(len(y)), asked)
    marked = j.marks(j.attack_chances(recording, file, answers, seed), j.attack_limit(recording, file, answers, seed))[rest]
    out = {"attacks marked": float(marked[y[rest] == 1].mean()), "ordinary marked": float(marked[y[rest] == 0].mean())}
    if known is not None:  # the page always uses one fixed seed here, so one run is enough for a recording that stays the same
        for n, counts in (("six", False), ("with counts", True)):
            values, limit = o.how_unusual(recording, file, known, counts)
            out |= {f"alone auc {n}": float(roc_auc_score(y, values)), f"alone attacks above {n}": float((values > limit)[y == 1].mean()), f"alone ordinary above {n}": float((values > limit)[y == 0].mean())}
    return out


if __name__ == "__main__":
    {"develop": develop, "test": test, "app": app}[sys.argv[1]]()
