"""Which alerts of an unknown network are unusual THERE? Learned from a recording of its ordinary traffic, without any attack label (27 Dec 2026).

What the classifier learned on UNSW-NB15 does not carry over to another network. An attack label from there is hard to get, but a recording of
ordinary traffic is easy: it only has to run for a while after the tool is installed. Five simple methods learn from it what is usual, and the mean of
their answers says how unusual a new flow is. Tested once on networks that played no part in the choice (scripts/normal_only_v1.py): mean ROC-AUC
0.98 on BoT-IoT, 0.99 on GeNIS and 0.76, 0.81, 0.99 and 1.00 on the four UWF-ZeekData recordings.

``Fields``, ``unusual`` and ``fixed_scale`` were moved here from that script, so the app and the test use the same code.

Since 29 Dec 2026 four of the five methods also use the seven counts over the last 100 connections (ct_src_ltm and the others, UNSW-NB15 fields) if the
recording and the alerts hold them. A port scan looks harmless one connection at a time; the counts show that one computer opened many. Chosen on 14
recordings (mean ROC-AUC 0.96 instead of 0.91) and tested once on GeNIS (0.999 instead of 0.991) and on a home network (0.88 instead of 0.53):
scripts/better_new_network_v1.py. The values that the app shows (``how_unusual``) order that home network a little worse, 0.80, and no scan flow there passes the limit.

It says "unusual", not "attack". It puts alerts in order and never closes one: on an unknown network every alert still goes to a person.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline.local_detector import FIELDS, usable

SINGLE = ("near", "isolation", "density", "shuffled", "swap")
FIELD_SET, LEAST, MOST, MARKED, SEED = "B", 500, 5_000, 0.01, 0  # the tested field set, and the smallest and largest tested recordings
COUNTS = ("ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm")
KNOWN_ATTACKS = Path(__file__).resolve().parents[2] / "models/ordinary_traffic_v1/known_attacks.csv"


class Fields:
    """Log scale, columns for the common protocols of the recording, one column for any other protocol."""

    def __init__(self, kind: str):
        self.kind = kind

    def raw(self, f: pd.DataFrame) -> np.ndarray:
        dur, sp, dp, sb, db = (f[c].to_numpy(float).clip(min=0) for c in FIELDS[1:])
        columns = [np.log1p(1000 * dur), np.log1p(sp), np.log1p(dp), np.log1p(sb), np.log1p(db)]
        if self.kind == "B":
            columns += [np.log1p(sb / np.maximum(sp, 1)), np.log1p(db / np.maximum(dp, 1)), sp / (sp + dp + 1), sb / (sb + db + 1)]
        words = [(f["proto"] == p).to_numpy(float) for p in self.protocols]
        return np.column_stack([*columns, *words, 1 - np.sum(words, axis=0)])

    def fit(self, f: pd.DataFrame) -> "Fields":
        from sklearn.preprocessing import StandardScaler

        self.protocols = f["proto"].value_counts().index[:5].tolist()
        self.scale = StandardScaler().fit(self.raw(f))
        self.scale.scale_ = np.maximum(self.scale.scale_, 0.1)  # a field that never changes must not turn small changes into huge ones
        return self

    def transform(self, f: pd.DataFrame) -> np.ndarray:
        return self.scale.transform(self.raw(f))


def has_counts(*frames: pd.DataFrame) -> bool:
    return all(set(COUNTS) <= set(f.columns) and np.isfinite(f[list(COUNTS)].to_numpy(float)).all() for f in frames)


def with_counts(frame: pd.DataFrame) -> pd.DataFrame:
    """The usable flows with the six fields, and with the seven counts if every usable flow has them. The index stays."""
    flows = usable(frame)
    if not set(COUNTS) <= set(frame.columns):
        return flows
    counts = frame.loc[flows.index, list(COUNTS)].apply(pd.to_numeric, errors="coerce")
    return flows.join(counts) if np.isfinite(counts.to_numpy(float)).all() else flows


def log_counts(frame: pd.DataFrame) -> np.ndarray:
    return np.log1p(frame[list(COUNTS)].to_numpy(float).clip(min=0))


def forest(a: np.ndarray, b: np.ndarray, seed: int):
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=1).fit(np.vstack([a, b]), np.r_[np.zeros(len(a)), np.ones(len(b))])


def unusual(way: str, kind: str, normal: pd.DataFrame, parts: list[pd.DataFrame], known_attacks: pd.DataFrame, seed: int, counts: bool = False) -> list[np.ndarray]:
    """How unusual each flow is for the network whose ordinary traffic is ``normal``; larger = more unusual. ``counts``: also use the seven counts
    (not in "swap": the known attacks were saved without them)."""
    from scipy.stats import rankdata
    from sklearn.ensemble import IsolationForest
    from sklearn.mixture import GaussianMixture
    from sklearn.neighbors import NearestNeighbors

    if way == "average":
        each = [unusual(w, kind, normal, parts, known_attacks, seed, counts) for w in SINGLE]
        ends = np.cumsum([len(p) for p in parts])[:-1]
        return np.split(np.mean([rankdata(np.concatenate(e)) for e in each], axis=0), ends)
    fields = Fields(kind).fit(normal)
    x, z, rng = fields.transform(normal), [fields.transform(p) for p in parts], np.random.default_rng(seed)
    if counts and way != "swap":
        logs = log_counts(normal)
        middle, width = logs.mean(axis=0), np.maximum(logs.std(axis=0), 0.1)
        x, z = np.hstack([x, (logs - middle) / width]), [np.hstack([a, (log_counts(p) - middle) / width]) for a, p in zip(z, parts)]
    if way == "near":
        model = NearestNeighbors(n_neighbors=5).fit(x)
        return [model.kneighbors(p)[0][:, -1] for p in z]
    if way == "isolation":
        model = IsolationForest(n_estimators=300, max_samples=min(1024, len(x)), random_state=seed, n_jobs=1).fit(x)
        return [-model.score_samples(p) for p in z]
    if way == "density":
        model = GaussianMixture(min(12, len(x) // 40), reg_covar=1e-2, random_state=seed).fit(x)
        return [-model.score_samples(p) for p in z]
    other = np.column_stack([rng.permutation(c) for c in x.T]) if way == "shuffled" else fields.transform(known_attacks.sample(len(x), replace=len(known_attacks) < len(x), random_state=seed))
    model = forest(x, other, seed)
    return [model.predict_proba(p)[:, 1] for p in z]


def fixed_scale(way: str, kind: str, normal: pd.DataFrame, parts: list[pd.DataFrame], known_attacks: pd.DataFrame, seed: int, counts: bool = False) -> list[np.ndarray]:
    """Learn on four fifths of the ordinary traffic; the place of each flow among the last fifth, from 0 to 1. The last fifth comes first."""
    cut, shuffled = len(normal) // 5, normal.sample(frac=1, random_state=seed)
    total = None
    for w in (SINGLE if way == "average" else (way,)):
        own, *others = unusual(w, kind, shuffled.iloc[cut:], [shuffled.iloc[:cut], *parts], known_attacks, seed, counts)
        places = [np.searchsorted(np.sort(own), s) / len(own) for s in (own, *others)]
        total = places if total is None else [a + b for a, b in zip(total, places)]
    return [t / (len(SINGLE) if way == "average" else 1) for t in total]


def ready() -> bool:
    return KNOWN_ATTACKS.is_file()


def recording(frame: pd.DataFrame) -> pd.DataFrame:
    """The different usable flows of a recording, at most as many as were tested. Raises ValueError if they are too few."""
    missing = [f for f in FIELDS if f not in frame.columns]
    if missing:
        raise ValueError(f"The recording needs the fields {', '.join(FIELDS)}. Missing: {', '.join(missing)}.")
    flows = with_counts(frame).drop_duplicates().reset_index(drop=True)
    if len(flows) < LEAST:
        raise ValueError(f"The recording holds {len(flows):,} different usable flows. At least {LEAST} are needed.")
    return flows if len(flows) <= MOST else flows.sample(MOST, random_state=SEED).reset_index(drop=True)


def how_unusual(ordinary: pd.DataFrame, flows: pd.DataFrame, known_attacks: pd.DataFrame | None = None, counts: bool | None = None) -> tuple[np.ndarray, float]:
    """For each flow (from ``with_counts``) a value from 0 (as usual) to 1 (more unusual than all ordinary flows set aside), and the limit that
    1 in 100 ordinary flows passes. The counts are used if both hold them, or as ``counts`` says."""
    known = pd.read_csv(KNOWN_ATTACKS) if known_attacks is None else known_attacks
    own, values = fixed_scale("average", FIELD_SET, ordinary, [flows], known, SEED, has_counts(ordinary, flows) if counts is None else counts)
    return values, float(np.quantile(own, 1 - MARKED))
