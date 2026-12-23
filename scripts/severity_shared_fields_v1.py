"""Severity on another network: a model on the fields UNSW-NB15 and ToN-IoT share, and a rating form for ToN-IoT (23 Dec 2026).

Asked by the project guide (point 47): extend cross-dataset validation beyond binary classification. The classifier (four
shared categories) and the technique mapping (UWF-ZeekData) were tested on other data. The severity model was not: it needs
42 UNSW-NB15 fields and the UNSW-NB15 classifier's probabilities, and no alert of another data set has a human rating.

Shared   inputs that both data sets record: duration, packets and bytes in each direction (as in the cross-dataset tests:
inputs   ToN-IoT src_ip_bytes and dst_ip_bytes for sbytes and dbytes), HTTP exchanges and response size, TCP, UDP, DNS,
         "important service" (http, ftp, ftp-data, smtp, pop3, ssh) and "completed session" (UNSW-NB15 state FIN, ToN-IoT
         Zeek state SF). Two versions: raw (log scale) and percentile (each number as its percentile among the normal flows
         of its own data set: the UNSW-NB15 training file, or ToN-IoT's normal flows; the rating cards compare in the same way).
Model    extremely randomised trees as the app's level model (500 trees, at least 2 alerts per leaf, balanced), three levels
         (High and Critical as one), trained on the 530 alerts with a complete human label.

cv        (runs once) cross-validation on the 530 alerts: stratified 5-fold, 10 repeats, seed 20261223, majority level over
          the repeats. Compared with the app's level model (held-out levels, as in scripts/select_critical_rule_v6.py) by a
          paired bootstrap of macro-F1 (2,000 draws). This says what the restriction to shared fields costs on UNSW-NB15.
          Then both versions are fitted on all 530 and frozen in models/severity_shared_fields_v1/.
build     a severity form of 80 ToN-IoT flows: 8 per type (normal and the 9 attack types), half of them, where possible,
          completed sessions (SF) with at least 10,000 bytes back or an HTTP response body, so that serious cases occur;
          de-duplicated, seed 20261223. Same guide and questions as the UNSW-NB15 rounds, adapted to the ToN-IoT fields. The
          frozen models' levels are saved before any rating (PRIVATE_predictions.csv), with a fixed level per type (the
          Suricata-style table below) and "always Low".
check / third / evaluate   as in scripts/severity_round4_v1.py: two reviewers, a third for the disagreements, evaluated once.
Rule     (fixed now) the severity model "carries over" to ToN-IoT if (1) the macro-F1 of the raw shared-field model on the
         ToN-IoT labels is at least the lower end of its UNSW-NB15 cross-validated 95% interval, and (2) its macro-F1 gain over
         the fixed level per type has a 95% interval above 0; "partly" if one holds; "does not carry over" if neither.

Fixed level per ToN-IoT type (Suricata classification.config priorities, as in scripts/evaluate_severity_established_v1.py;
priority 1 = High, 2 = Medium, 3 = Low): normal not-suspicious 3; scanning attempted-recon 2; dos and ddos attempted-dos 2;
mitm misc-attack 2; backdoor and ransomware trojan-activity 1; injection and xss web-application-attack 1; password
attempted-user 1.

Usage: python scripts/severity_shared_fields_v1.py cv | build | check | third | evaluate
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import prepare_severity_review_pack_v2 as pack  # noqa: E402
from evaluate_severity_final_labels_cv_v1 import macro_f1, report  # noqa: E402
from severity_fresh150_v1 import final_label, levels_of, wilson  # noqa: E402
from src.evaluation.agreement import SEVERITY_ORDER  # noqa: E402
from src.evaluation.flow_studies import check_severity_form, parse_severity_form, read_csv, severity_agreement  # noqa: E402

PHASE, SEED, DRAWS, PER_TYPE = "toniot", 20261223, 2000, 8
TON = ROOT / "data/datasets/ton_iot/train_test_network.csv"
MODEL, CV_OUT = ROOT / "models/severity_shared_fields_v1", ROOT / "results/severity_shared_fields_v1"
PACK, OUT = ROOT / "data/human_study_v1/severity_toniot", ROOT / "results/human_study_v1/severity_toniot"
SERVICES = ("http", "ftp", "ftp-data", "smtp", "pop3", "ssh")
LOG_FIELDS = ("dur", "spkts", "dpkts", "sbytes", "dbytes", "trans_depth", "response_body_len")
LEVELS3 = ("Low", "Medium", "High")
TON_NAMES = {"duration": "dur", "src_pkts": "spkts", "dst_pkts": "dpkts", "src_ip_bytes": "sbytes", "dst_ip_bytes": "dbytes",
             "conn_state": "state", "http_trans_depth": "trans_depth", "http_response_body_len": "response_body_len", "type": "attack_cat"}
TYPE_LEVEL = {"normal": "Low", "scanning": "Medium", "dos": "Medium", "ddos": "Medium", "mitm": "Medium", "backdoor": "High",
              "ransomware": "High", "injection": "High", "xss": "High", "password": "High"}
METHODS = ("shared_raw", "shared_percentile", "type_level", "always_low")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------- inputs
def ton_frame() -> pd.DataFrame:
    frame = pd.read_csv(TON, low_memory=False).rename(columns=TON_NAMES)
    for c in ("dur", "spkts", "dpkts", "sbytes", "dbytes", "trans_depth", "response_body_len", "src_bytes", "dst_bytes",
              "missed_bytes", "http_request_body_len"):
        frame[c] = pd.to_numeric(frame[c], errors="coerce").fillna(0.0)
    for c in ("proto", "service", "state"):
        frame[c] = frame[c].astype(str).str.strip().str.lower().where(lambda s: s != "", "-")
    frame["state"] = frame["state"].str.upper()
    return frame


def percentile(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    ordered = np.sort(reference)
    return (np.searchsorted(ordered, values, side="left") + np.searchsorted(ordered, values, side="right")) / (2 * len(ordered))


def inputs(frame: pd.DataFrame, completed: str, normal: pd.DataFrame, version: str) -> np.ndarray:
    """The shared inputs, in a fixed order. ``completed`` is the state that means a completed session in this data set."""
    columns = []
    for field in LOG_FIELDS:
        values = frame[field].to_numpy(float)
        columns.append(np.log1p(np.maximum(values, 0)) if version == "raw" else percentile(values, normal[field].to_numpy(float)))
    proto, service, state = (frame[c].astype(str).str.strip().str.lower() for c in ("proto", "service", "state"))
    columns += [proto.eq("tcp"), proto.eq("udp"), service.eq("dns"), service.isin(SERVICES), state.eq(completed.lower())]
    return np.column_stack([np.asarray(c, float) for c in columns])


def majority(column: np.ndarray) -> int:
    """The most frequent level over the repeats; a tie goes to the first repeat's level if it is among the tied, else the lowest."""
    counts = Counter(column.tolist())
    best = max(counts.values())
    tied = sorted(level for level, n in counts.items() if n == best)
    return int(column[0]) if column[0] in tied else tied[0]


def forest() -> ExtraTreesClassifier:
    return ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=4)


def unsw_rated() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import select_critical_rule_v6 as rule  # noqa: PLC0415

    alerts = rule.table()
    flows = pd.read_csv(pack.TEST, low_memory=False).set_index("id").loc[alerts["flow"].astype(int)]
    train = pd.read_csv(pack.TRAIN, low_memory=False)
    return alerts, flows, train[train["attack_cat"] == "Normal"]


# ---------------------------------------------------------------------------- cv (runs once)
def cv() -> dict:
    if CV_OUT.exists() or MODEL.exists():
        raise SystemExit(f"Already run: {CV_OUT}")
    alerts, flows, normal = unsw_rated()
    y = np.minimum(alerts["label"].map(SEVERITY_ORDER.index).to_numpy(), 2)
    strata = alerts["label"].map(SEVERITY_ORDER.index).to_numpy()
    app = alerts["level"].map(LEVELS3.index).to_numpy()
    sample = np.random.default_rng(SEED).integers(0, len(y), (DRAWS, len(y)))
    interval = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    result, held, models = {}, {}, {}
    for version in ("raw", "percentile"):
        x = inputs(flows, "FIN", normal, version)
        votes = np.zeros((10, len(y)), int)
        for i, (train, test) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED).split(x, strata)):
            votes[i // 5, test] = forest().fit(x[train], y[train]).predict(x[test])
        held[version] = np.asarray([majority(column) for column in votes.T])
        gain = macro_f1(y, held[version], sample) - macro_f1(y, app, sample)
        result[f"shared_{version}"] = {**report(y, [held[version]], LEVELS3), "macro_f1_95": interval(macro_f1(y, held[version], sample)),
                                        "minus_app_macro_f1": float(gain.mean()), "minus_app_95": interval(gain)}
        models[version] = forest().fit(x, y)
    result["app_level_model"] = {**report(y, [app], LEVELS3), "macro_f1_95": interval(macro_f1(y, app, sample))}
    summary = {"experiment": "severity_shared_fields_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "alerts": len(y), "levels": {n: int((y == i).sum()) for i, n in enumerate(LEVELS3)}, "cv": result,
               "note": "The app's levels for the 450 alerts are cross-validated (10 repeats); for the 80 of the third round they are the "
                       "app's own levels (the model never saw them). The shared-field model is cross-validated on all 530."}
    MODEL.mkdir(parents=True)
    files = {}
    for version, model in models.items():
        path = MODEL / f"model_{version}.joblib"
        joblib.dump(model, path)
        files[version] = {"artifact": path.name, "artifact_sha256": sha256(path)}
    reference = {f: np.sort(normal[f].to_numpy(float)).tolist() for f in LOG_FIELDS}
    (MODEL / "unsw_normal_reference.json").write_text(json.dumps(reference), encoding="utf-8")
    (MODEL / "metadata.json").write_text(json.dumps({
        "levels": LEVELS3, "inputs": [*LOG_FIELDS, "tcp", "udp", "dns", "important_service", "completed_session"],
        "versions": files, "trained_on": "530 UNSW-NB15 alerts with a complete human label, used as given",
        "built_by": "scripts/severity_shared_fields_v1.py cv", "results": "results/severity_shared_fields_v1/summary.json",
        "used_by_the_app": False}, indent=2), encoding="utf-8")
    CV_OUT.mkdir(parents=True)
    (CV_OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    for name, r in result.items():
        print(f"{name:18s} macro-F1 {r['macro_f1']['mean']:.3f} {r['macro_f1_95']}  High recall {r['recall_High']['mean']:.3f}"
              + (f"  minus app {r['minus_app_macro_f1']:+.3f} {r['minus_app_95']}" if "minus_app_95" in r else ""))
    return summary


def load_model(version: str):
    meta = json.loads((MODEL / "metadata.json").read_text(encoding="utf-8"))["versions"][version]
    path = MODEL / meta["artifact"]
    if sha256(path) != meta["artifact_sha256"]:
        raise RuntimeError(f"{path} does not match its recorded hash")
    return joblib.load(path)


# ---------------------------------------------------------------------------- the ToN-IoT form
TON_FIELDS = [
    ("dur", "Duration (seconds)", "connection"),  # shown in the connection table; listed here so that it counts as "stands out"
    ("trans_depth", "Number of HTTP request/response exchanges in the connection", "exploitation"),
    ("http_request_body_len", "Size of content sent to the web server (bytes)", "exploitation"),
    ("response_body_len", "Size of content returned by the web server (bytes)", "exploitation"),
    ("spkts", "Packets sent by the source", "volume"),
    ("dpkts", "Packets sent back by the destination", "volume"),
    ("sbytes", "Bytes sent by the source (with packet headers)", "volume"),
    ("dbytes", "Bytes sent back by the destination (with packet headers)", "volume"),
    ("src_bytes", "Content bytes sent by the source", "volume"),
    ("dst_bytes", "Content bytes sent back by the destination", "volume"),
    ("missed_bytes", "Bytes the sensor missed (gaps in the capture)", "volume_detail"),
]
TON_CATEGORIES = {
    "normal": "Traffic the dataset labels as normal.",
    "scanning": "Probing machines or ports to find targets and weaknesses.",
    "dos": "Denial of service from one source: traffic meant to overload a service.",
    "ddos": "Distributed denial of service: many sources together overload a service.",
    "backdoor": "Hidden remote access to a machine, bypassing normal sign-in.",
    "injection": "Sending crafted input, such as SQL or commands, to a web application.",
    "xss": "Cross-site scripting: placing a script in a web page that other users load.",
    "password": "Attacks on passwords, such as guessing many passwords against a login.",
    "ransomware": "Malware that encrypts data and demands payment.",
    "mitm": "Man-in-the-middle: intercepting traffic between two machines, for example by ARP or DNS spoofing.",
}
TON_STATES = {  # Zeek connection states
    "SF": "Connection set up and closed normally.",
    "S0": "Connection attempt seen; no reply.",
    "REJ": "Connection attempt rejected.",
    "OTH": "No set-up seen (traffic in the middle of a connection).",
    "SH": "The source sent a set-up and then a close, with no answer.",
    "SHR": "The destination answered and closed, but no set-up from the source was seen.",
    "S1": "Connection set up, not closed within this record.",
    "S2": "Connection set up; the source tried to close, no answer from the destination.",
    "S3": "Connection set up; the destination tried to close, no answer from the source.",
    "RSTO": "Connection set up, then broken off (reset) by the source.",
    "RSTR": "Connection set up, then broken off (reset) by the destination.",
    "RSTOS0": "The source sent a set-up and then a reset; no answer.",
    "RSTRH": "The destination sent a reset after answering a set-up the sensor did not see.",
}
GUIDE_CHANGES = [
    ("from a public research dataset (UNSW-NB15)", "from a public research dataset (ToN-IoT: a test network of Internet-of-Things devices)"),
    ("4. Do the **pilot** (40 cases) first, send it back, and **wait**. The main set (200 cases) comes after the pilot has been checked.",
     "4. There is one set of 80 cases and no pilot. This dataset is different from the earlier forms: some fields are missing."),
    ("The pilot takes about 1–1.5 hours, the main set about 5–7 hours over several sittings.",
     "For 80 cases, plan about 2–3 hours over one or two sittings. Click **Download my answers** at the end of every sitting as a backup."),
    ("such as `reviewer_1_pilot.csv`", "such as `reviewer_1_toniot.csv`"),
    ("web (HTTP) and file-transfer (FTP) activity, such as requests made, content returned or a login. FTP fields are only measured for FTP traffic, and HTTP fields mostly for web traffic.",
     "web (HTTP) activity, such as requests made and content returned. HTTP fields are only measured for web traffic."),
    ("compared with the 56,000 normal flows in the dataset's training part", "compared with the 50,000 normal flows of this dataset"),
    ("- **Q4 – Repetition**: out of the last 100 connections recorded around this one, how many involved the same source, destination or service. High numbers mean the activity is repeated or sustained.",
     "- **Q4 – Repetition**: this dataset records no counts of nearby connections. Treat Q4 as \"no information\"."),
    ("- **Fields that do not describe behaviour** (folded away): time-to-live values and sequence numbers. Do not base severity on them.\n", ""),
    ("| HTTP/FTP activity, payload sizes, a login |", "| HTTP activity, payload sizes |"),
    ("| The \"last 100 connections\" counts |", "| Not recorded in this dataset |"),
    ("- A \"DoS\" record with 2 packets and ordinary volumes is not an outage.", "- A \"dos\" record with 2 packets and ordinary volumes is not an outage."),
    ("- An \"Exploits\" record that got no reply", "- An \"injection\" record that got no reply"),
    ("- A \"Normal\" record is usually Low", "- A \"normal\" record is usually Low"),
    ("*\"Exploit against HTTP; server returned 45 KB; repeated 12 times in the last 100 connections.\"*",
     "*\"Injection against HTTP; connection completed; server returned 45 KB of content.\"*"),
]
EXAMPLES = """## Practice examples (made up; not among your cases)

1. **Category: scanning.** One TCP set-up with no reply (state S0), duration 0 s, ordinary volumes. → **Low**, confidence Moderate. A single unanswered probe.
2. **Category: password.** A completed SSH-like TCP session (SF) with small packets both ways and nothing unusual. → **Medium**. A login attempt with no sign that it worked.
3. **Category: injection.** HTTP connection closed normally (SF); 3 HTTP exchanges; the web server returned 48,000 bytes of content; the source's requests are ▲ unusually large. → **High**. An attack on a web application that answered with substantial content.
4. **Category: backdoor.** Completed TCP session with ▲ unusually much data sent back to the source over a long time. → **Critical**. Hidden access with data leaving the machine.
5. **Category: ddos.** Two packets, ordinary volumes. → **Low** or **Medium**, not Critical. The label alone does not make it severe.

"""


def ton_guide() -> str:
    guide = pack.GUIDE_MD
    for old, new in GUIDE_CHANGES:
        if guide.count(old) != 1:
            raise RuntimeError(f"Guide text not found once: {old[:70]}")
        guide = guide.replace(old, new)
    start, end = guide.index("## Practice examples"), guide.index("## Questions")
    return pack.md_to_html(guide[:start] + EXAMPLES + guide[end:])


CARD_CHANGES = [
    ('<p class="note">Out of the last 100 connections recorded around this one, how many…</p><table></table>',
     '<p class="note">This dataset records no counts of nearby connections.</p>'),
    ('FTP fields are only measured for FTP traffic, so for this service a 0 there means "not measured". HTTP fields are mostly measured for web traffic, so here a 0 usually means "not measured" rather than "nothing happened". A value above 0 is real evidence.',
     'HTTP fields are only measured for web traffic, so for this service a 0 there means "not measured", not "nothing happened". A value above 0 is real evidence.'),
]


def ton_cards(flows: pd.DataFrame, cases: list[str], normal: pd.DataFrame) -> list[str]:
    saved = pack.FIELDS, pack.CATEGORY_DEFINITIONS, pack.STATE_DEFINITIONS
    pack.FIELDS, pack.CATEGORY_DEFINITIONS, pack.STATE_DEFINITIONS = TON_FIELDS, TON_CATEGORIES, TON_STATES
    try:
        ordered = {f: np.sort(normal[f].to_numpy(float)) for f, _, _ in TON_FIELDS}
        cards = []
        for i, (case, (_, row)) in enumerate(zip(cases, flows.iterrows()), start=1):
            card = pack.card_html(i, len(cases), case, row, normal, ordered, True)
            card = re.sub(r"<details><summary>Fields that do not describe behaviour.*?</details>", "", card, flags=re.S)
            for old, new in CARD_CHANGES:
                if old in card:
                    card = card.replace(old, new)
            card = card.replace("repeated 12 times in the last 100 connections", "connection completed")
            cards.append(card)
    finally:
        pack.FIELDS, pack.CATEGORY_DEFINITIONS, pack.STATE_DEFINITIONS = saved
    return cards


def predictions(flows: pd.DataFrame, cases: list[str], normal: pd.DataFrame) -> pd.DataFrame:
    rows = {"case_id": cases}
    for version in ("raw", "percentile"):
        rows[f"shared_{version}"] = [LEVELS3[i] for i in load_model(version).predict(inputs(flows, "SF", normal, version))]
    rows["type_level"] = [TYPE_LEVEL[t] for t in flows["attack_cat"]]
    rows["always_low"] = ["Low"] * len(cases)
    service, state = flows["service"].isin(SERVICES), flows["state"].eq("SF")
    rows["critical_rule"] = list(state & service & (flows["dbytes"] >= 100_000))
    return pd.DataFrame(rows)


def build() -> None:
    if PACK.exists():
        raise FileExistsError(f"Refusing to overwrite {PACK}")
    if not (MODEL / "metadata.json").is_file():
        raise SystemExit("Run 'cv' first: the models must be frozen before the form is built")
    frame = ton_frame()
    shown = ["attack_cat", "proto", "service", "state", "dur", *(f for f, _, _ in TON_FIELDS)]
    frame = frame.drop_duplicates(subset=shown).reset_index(drop=True)
    normal = frame[frame["attack_cat"] == "normal"]
    rng, chosen = random.Random(SEED), []
    rich = frame["state"].eq("SF") & ((frame["dbytes"] >= 10_000) | (frame["response_body_len"] > 0))
    for kind in sorted(TYPE_LEVEL):
        part = frame[frame["attack_cat"] == kind]
        strong = sorted(part.index[rich[part.index]])
        first = rng.sample(strong, min(PER_TYPE // 2, len(strong)))
        rest = sorted(set(part.index) - set(first))
        chosen += first + rng.sample(rest, PER_TYPE - len(first))
    rng.shuffle(chosen)
    if len(set(chosen)) != PER_TYPE * len(TYPE_LEVEL):
        raise RuntimeError("Selection check failed")
    flows = frame.loc[chosen]
    cases = ["SEV-" + hashlib.sha256(f"{SEED}:toniot:{i}".encode()).hexdigest()[:10].upper() for i in chosen]
    cards, guide = ton_cards(flows, cases, normal), ton_guide()
    paths = []
    for slot in (1, 2):
        paths.append(form(slot, cases, cards, guide))
    (PACK / "returned").mkdir()
    key = pd.DataFrame({"case_id": cases, "ton_row": chosen, "ton_type": flows["attack_cat"].tolist(), "rich": rich[chosen].tolist()})
    key.to_csv(PACK / "PRIVATE_key.csv", index=False)
    flows.assign(case_id=cases).to_csv(PACK / "PRIVATE_flows.csv", index=False)
    predictions(flows, cases, normal).to_csv(PACK / "PRIVATE_predictions.csv", index=False)
    (PACK / "COORDINATOR_README.md").write_text(
        "# Severity on ToN-IoT: 80 flows (coordinator)\n\n"
        "Purpose: test whether the severity model carries over to another network (guide point 47). Nothing in the app changes.\n\n"
        "1. Send reviewer 1 only `reviewer_1/severity_review_toniot_reviewer_1.html`, reviewer 2 only the reviewer 2 form. They work alone.\n"
        "2. Do not tell them how the cases were chosen or what levels are expected.\n"
        "3. Save their files, unchanged, as `returned/reviewer_1_toniot.csv` and `returned/reviewer_2_toniot.csv`.\n"
        "4. `python scripts/severity_shared_fields_v1.py check`, then `python scripts/severity_shared_fields_v1.py third`.\n"
        "5. Send the form in `reviewer_3/` to a third person; save their file as `returned/reviewer_3_toniot.csv`.\n"
        "6. `python scripts/severity_shared_fields_v1.py evaluate`. It runs once.\n\n"
        "Never send a `PRIVATE_` file or `manifest.json` to a reviewer. Never edit a returned file.\n", encoding="utf-8")
    manifest = {"created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__, "seed": SEED,
                "model_metadata_sha256": sha256(MODEL / "metadata.json"),
                **{f"{p}_sha256": sha256(PACK / f"PRIVATE_{p}.csv") for p in ("key", "flows", "predictions")},
                "forms_sha256": {p.name: sha256(p) for p in paths}}
    (PACK / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    saved = pd.read_csv(PACK / "PRIVATE_predictions.csv")
    print("built", PACK, "with", len(cases), "cases; strong cases per type:", key.groupby("ton_type")["rich"].sum().to_dict())
    print("frozen levels (private):", {m: saved[m].value_counts().to_dict() for m in ("shared_raw", "shared_percentile", "type_level")})


def form(slot: int, cases: list[str], cards: list[str], guide: str) -> Path:
    folder = PACK / f"reviewer_{slot}"
    folder.mkdir(parents=True)
    page = pack.page_html(f"Severity review · {len(cases)} cases · Reviewer {slot}", PHASE, slot, cards, cases, guide)
    for word in ("PRIVATE_key", "PRIVATE_flows", "PRIVATE_predictions", "ton_row", "risk score", "R(x)", "probability", "predicted", "shared_raw", "type_level", "rich",
                 "UNSW-NB15", "last 100 connections", "FTP login", "Exploits", "time-to-live"):
        if word in page:
            raise RuntimeError(f"Check of the form failed: {word!r} is on the page")
    if re.findall(r'data-case="(SEV-[0-9A-F]+)" data-field="factor"', page) != cases:
        raise RuntimeError("Case order check failed")
    path = folder / f"severity_review_{PHASE}_reviewer_{slot}.html"
    path.write_text(page, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------- check, third, evaluate
def returned(slot: int) -> Path:
    return PACK / "returned" / f"reviewer_{slot}_{PHASE}.csv"


def key() -> pd.DataFrame:
    return pd.read_csv(PACK / "PRIVATE_key.csv").set_index("case_id")


def ratings(slot: int, expected: list[str]) -> dict[str, dict]:
    if not returned(slot).exists():
        raise SystemExit(f"Not returned yet: {returned(slot)}")
    rows = read_csv(returned(slot))
    problems = check_severity_form(rows, expected)["errors"]
    if problems:
        raise SystemExit(f"Reviewer {slot}: {len(problems)} problem(s), first: {problems[:5]}")
    return parse_severity_form(rows, f"reviewer {slot}")


def reviewer_ids(slots: tuple[int, ...]) -> None:
    ids = [{r["reviewer_id"].strip().lower() for r in read_csv(returned(s))} for s in slots]
    if any(len(i) != 1 for i in ids) or len(set.union(*ids)) != len(slots):
        raise SystemExit(f"Each file needs one reviewer ID, different from the others: {ids}")


def first_two() -> tuple[dict, dict, list[str]]:
    cases = list(key().index)
    one, two = ratings(1, cases), ratings(2, cases)
    reviewer_ids((1, 2))
    a, b = levels_of(one), levels_of(two)
    return one, two, [c for c in cases if a[c] != b[c]]


def check() -> None:
    cases = list(key().index)
    for slot in (1, 2, 3):
        if not returned(slot).exists():
            print(f"reviewer {slot}: not returned yet")
            continue
        expected = cases if slot < 3 else first_two()[2]
        problems = check_severity_form(read_csv(returned(slot)), expected)
        print(f"reviewer {slot}: {len(problems['errors'])} errors, {len(problems['warnings'])} warnings", problems["errors"][:10])


def third() -> None:
    _, _, disputed = first_two()
    if not disputed:
        print("no disagreements; reviewer 3 is not needed")
        return
    flows = pd.read_csv(PACK / "PRIVATE_flows.csv", low_memory=False).set_index("case_id").loc[disputed]
    frame = ton_frame()
    normal = frame[frame["attack_cat"] == "normal"].drop_duplicates(
        subset=["attack_cat", "proto", "service", "state", "dur", *(f for f, _, _ in TON_FIELDS)])
    print("wrote", form(3, disputed, ton_cards(flows, disputed, normal), ton_guide()), "with", len(disputed), "cases")


def evaluate() -> dict:
    if OUT.exists():
        raise SystemExit(f"Already evaluated: {OUT}")
    manifest = json.loads((PACK / "manifest.json").read_text(encoding="utf-8"))
    if sha256(MODEL / "metadata.json") != manifest["model_metadata_sha256"] or any(
            sha256(PACK / f"PRIVATE_{p}.csv") != manifest[f"{p}_sha256"] for p in ("key", "flows", "predictions")):
        raise SystemExit("The models, the key or the saved predictions changed after the forms were built")
    first, second, disputed = first_two()
    one, two = levels_of(first), levels_of(second)
    three = levels_of(ratings(3, disputed)) if disputed else {}
    if disputed:
        reviewer_ids((1, 2, 3))
    labels = {c: one[c] if c not in three else final_label(one[c], two[c], three[c]) for c in one}
    cases = [c for c, v in labels.items() if v is not None]
    y4 = np.asarray([SEVERITY_ORDER.index(labels[c]) for c in cases])
    y = np.minimum(y4, 2)
    saved = pd.read_csv(PACK / "PRIVATE_predictions.csv").set_index("case_id").loc[cases]
    sample = np.random.default_rng(SEED).integers(0, len(y), (DRAWS, len(y)))
    interval = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    scores, models = {}, {}
    for name in METHODS:
        predicted = saved[name].map(LEVELS3.index).to_numpy()
        scores[name] = macro_f1(y, predicted, sample)
        high = int(((y == 2) & (predicted == 2)).sum())
        models[name] = {**report(y, [predicted], LEVELS3), "macro_f1_95": interval(scores[name]),
                        "high_plus_recall": [high, int((y == 2).sum()), wilson(high, int((y == 2).sum()))]}
    for name in ("shared_raw", "shared_percentile"):
        gain = scores[name] - scores["type_level"]
        models[name] |= {"minus_type_level": float(gain.mean()), "minus_type_level_95": interval(gain)}
    rule = saved["critical_rule"].astype(str).eq("True").to_numpy()
    critical = y4 == 3
    unsw = json.loads((CV_OUT / "summary.json").read_text(encoding="utf-8"))["cv"]["shared_raw"]["macro_f1_95"][0]
    holds = [models["shared_raw"]["macro_f1"]["mean"] >= unsw, models["shared_raw"]["minus_type_level_95"][0] > 0]
    table = key()
    summary = {"experiment": "severity_toniot_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__,
               "flows": len(one), "labelled": len(cases), "exact_agreement_r1_r2": len(one) - len(disputed), "rated_by_r3": len(disputed),
               "agreement_r1_r2": severity_agreement(first, second)[0],
               "level_counts": {n: int((y4 == i).sum()) for i, n in enumerate(SEVERITY_ORDER)},
               "levels_by_type": pd.crosstab(table.loc[cases, "ton_type"], pd.Series([labels[c] for c in cases], index=cases)).to_dict(orient="index"),
               "models": models,
               "critical_rule": {"recall": [int((rule & critical).sum()), int(critical.sum())], "precision": [int((rule & critical).sum()), int(rule.sum())]},
               "unsw_cv_lower_bound": unsw, "conditions_met": holds,
               "reading": {2: "carries over", 1: "carries over partly", 0: "does not carry over"}[sum(holds)],
               "returned_sha256": {returned(s).name: sha256(returned(s)) for s in (1, 2, 3) if returned(s).exists()}}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    pd.DataFrame({"case_id": cases, "type": table.loc[cases, "ton_type"].tolist(), "label": [labels[c] for c in cases],
                  **{f"pred_{m}": saved[m].tolist() for m in METHODS}}).to_csv(OUT / "per_case.csv", index=False)
    print("levels:", summary["level_counts"], "| reading:", summary["reading"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("cv", "build", "check", "third", "evaluate"))
    {"cv": cv, "build": build, "check": check, "third": third, "evaluate": evaluate}[parser.parse_args().action]()
