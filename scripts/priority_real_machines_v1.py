"""Does the priority fit REAL machines? A form for a person who looks after them (28 Dec 2026; guide's point 18).

Why     The app joins the flow severity with the importance of the machine. Its table was learned from two security reviewers and 48 cases of an imagined company. NIST IR 8286D says
        that the person who is responsible for a system decides what its loss would cost. So such a person judges their own machines here.
Who     anybody who is responsible for real machines, such as the person in charge of a college laboratory. Not a member of the team and not one of the three reviewers. One person is
        enough; every further person is reported beside them, not mixed with them.
Form    one offline HTML page. Part 1: 8 to 12 of their machines, named only by what they are for ("exam server"), without address or name of a person. For each the three questions of
        the app (what if its data became known, were changed, if it stopped) and, separately, their own word for its importance.
        Part 2: 32 alerts, 8 of each flow severity, described in plain words. Each is given to one of their machines in turn, in an order fixed beforehand. They choose the priority.
        The page never shows the app's importance, table or priority, and does not say how the app joins the two.
Alerts  from the alerts that people had rated (rounds 1, 2, 3, 5 and 6), without the 48 of the earlier study. Seed 20261232. The flow severity is the final label of the reviewers.
Score   for each person, on the 32 alerts: how often is the priority exactly theirs, and at most one level away?
          app        the app's table (configs/priority_table_v2.json) with the importance from their three answers
          severity   the flow severity alone, without the machine
          Beside them, only described: the table of NIST SP 800-30, the importance alone, and the app's table with their own word for the importance.
        Difference app - severity with a paired bootstrap 95% interval over the alerts (2,000 draws).
        Also: how often do the three questions give the importance that the person chose in their own words?
Reading fixed before any answer. "holds on real machines" if the app gives exactly their priority for at least 60% of the alerts and the interval of the difference lies above 0;
        "partly" if it is exact for at least 50% and more often than the flow severity alone; otherwise "does not hold".
Then    whatever the result, it is reported. The app's table is not changed by it. If it does not hold, the report says so and the app says so beside the table.
Limits  One or a few people and one organisation. The machines are real, but the alerts did not happen to them.

Usage: python scripts/priority_real_machines_v1.py build | check | evaluate (once)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from priority_validation_v1 import sha256  # noqa: E402
from src.risk.priority import IMPORTANCE, LEVELS  # noqa: E402
from src.risk.priority_v2 import HARM, NIST_TABLE, QUESTIONS, importance_from_harm, load_table  # noqa: E402

STUDIES = ROOT / "data/human_study_v1"
PACK, OUT = STUDIES / "priority_real_v1", ROOT / "results/human_study_v1/priority_real_v1"
SEED, PER_LEVEL, LEAST, MOST, DRAWS, PEOPLE = 20261232, 8, 8, 12, 2000, (1, 2, 3)
HEADER = ["person_id", "part", "number", "machine", "if_data_known", "if_data_changed", "if_stopped", "own_importance", "priority", "role", "agreed", "opened_utc", "saved_utc"]
ASKED = {"if_data_known": "confidentiality", "if_data_changed": "integrity", "if_stopped": "availability"}
HARM_TEXT = {"none or limited": "none or little harm", "serious": "serious harm", "severe": "severe harm", "catastrophic": "a catastrophe"}
LEVEL_TEXT = {"Low": "look at it when there is time", "Medium": "look at it today", "High": "look at it soon, before other work", "Critical": "drop everything and act now"}


# The alert in words for a person who is not a security analyst. The kinds are those of the dataset, explained as in its paper.
KIND = {"Normal": "Looks like ordinary traffic", "Exploits": "Somebody tries to use a known weakness of a program", "DoS": "Somebody tries to overload the machine so that it stops",
        "Reconnaissance": "Somebody looks around to find out what runs there", "Fuzzers": "Somebody sends random data to make a program fail", "Generic": "An attack against encryption",
        "Backdoor": "Somebody tries to get in through a hidden entrance", "Analysis": "Somebody scans for open doors or sends harmful web pages or mails", "Shellcode": "Somebody tries to run a small piece of foreign code",
        "Worms": "A program that copies itself from machine to machine"}
SERVICE = {"http": "web", "ftp": "file transfer", "ftp-data": "file transfer", "smtp": "mail", "pop3": "mail", "ssh": "remote login", "dns": "name lookup", "ssl": "encrypted web"}


def alert_words(flow: pd.Series) -> str:
    service = str(flow["service"]).strip()
    where = f" ({SERVICE.get(service, service)})" if service not in ("", "-") else ""
    ended = {"FIN": "The connection was completed", "CON": "The connection was open", "INT": "The machine did not answer", "REQ": "The connection was asked for but not completed"}.get(str(flow["state"]), "The connection did not end normally")
    return f"{KIND[str(flow['attack_cat']).strip()]}{where}. {ended}. {int(flow['sbytes']):,} bytes were sent to the machine, and {int(flow['dbytes']):,} bytes came back."


def pool() -> pd.DataFrame:
    """All alerts with a final label of the reviewers and their flow in the official test file, without the 48 of the earlier study."""
    import select_critical_rule_v6 as rule  # noqa: PLC0415

    parts = [rule.table()[["label", "flow"]].reset_index(drop=True)]
    for number in (5, 6):
        labels = pd.read_csv(ROOT / f"results/human_study_v1/severity_round{number}/per_case.csv").set_index("case_id")["label"]
        key = pd.read_csv(STUDIES / f"severity_round{number}/PRIVATE_key.csv").set_index("case_id")
        parts.append(pd.DataFrame({"label": labels, "flow": key.loc[labels.index, "official_test_id"]}).reset_index(drop=True))
    alerts = pd.concat(parts, ignore_index=True).astype({"flow": int})
    used = pd.read_csv(STUDIES / "priority_v1/PRIVATE_key.csv")["official_test_id"]
    return alerts[~alerts["flow"].isin(used)].drop_duplicates("flow")


def select() -> pd.DataFrame:
    flows, alerts, rng, rows = pd.read_csv(ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv", low_memory=False).set_index("id"), pool(), random.Random(SEED), []
    for level in LEVELS:
        for flow in rng.sample(sorted(alerts.loc[alerts["label"] == level, "flow"]), PER_LEVEL):
            rows.append({"official_test_id": flow, "flow_severity": level, "alert": alert_words(flows.loc[flow])})
    rng.shuffle(rows)
    # Within each flow severity the machines are met in turn, so no machine gets only harmless or only serious alerts.
    turn = {level: 3 * i for i, level in enumerate(LEVELS)}
    for number, row in enumerate(rows, start=1):
        row["number"], row["turn"] = number, turn[row["flow_severity"]]
        turn[row["flow_severity"]] += 1
    return pd.DataFrame(rows)[["number", "turn", "official_test_id", "flow_severity", "alert"]]


def page(person: int, cases: pd.DataFrame) -> str:
    alerts = [{"number": int(c.number), "turn": int(c.turn), "severity": c.flow_severity, "alert": c.alert} for c in cases.itertuples()]
    data = json.dumps({"alerts": alerts, "questions": {c: QUESTIONS[q] for c, q in ASKED.items()}, "harm": HARM_TEXT, "levels": LEVEL_TEXT, "header": HEADER, "least": LEAST, "most": MOST,
                       "file": f"person_{person}_real_machines.csv", "store": f"triagemind-real-machines-v1-{person}"})
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Which alert first? Your machines</title>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<style>*{{box-sizing:border-box}}body{{margin:0;font:17px/1.5 system-ui,"Segoe UI",Roboto,sans-serif;color:#1f2937;background:#f6f7f9}}main{{max-width:820px;margin:0 auto;padding:16px 16px 90px}}
h1{{font-size:24px;margin:8px 0}}h2{{font-size:20px;margin:28px 0 8px}}.box{{background:#fff;border:1px solid #d9dde3;border-radius:8px;padding:12px 16px;margin:12px 0}}.done{{border-color:#2f855a}}
label{{display:inline-block;margin:3px 14px 3px 0;cursor:pointer}}input[type=text]{{font:inherit;padding:8px;border:1px solid #9aa3af;border-radius:5px;width:100%;max-width:460px}}
.q{{margin:10px 0 0;font-weight:600}}.sev{{font-weight:700}}button{{background:#2f62a8;color:#fff;border:0;border-radius:6px;padding:10px 18px;font:inherit;cursor:pointer}}button.quiet{{background:#e5e7eb;color:#1f2937}}
button:focus-visible,input:focus-visible{{outline:3px solid #f59e0b;outline-offset:1px}}footer{{position:fixed;left:0;right:0;bottom:0;background:#1f2a37;color:#fff;padding:10px 16px;display:flex;flex-wrap:wrap;gap:14px;align-items:center}}[hidden]{{display:none!important}}</style></head>
<body><main><h1>Which alert would you look at first?</h1>
<div class="box"><p>We are students. We built a tool that puts computer security alerts in order. An alert on an important machine should come first, but only the person who looks after the machines knows which ones are important.
That is why we ask you. It takes about 20 minutes. <b>There are no right or wrong answers.</b></p>
<p>Please <b>do not write</b> any network address, password, name of a person or name of your organisation. Write only what a machine is for, such as "exam server" or "office printer".
The page works without internet and sends nothing. Your answers stay in this browser until you save them as a file.</p>
<p><label><input type="checkbox" id="agree"> I agree that my answers are used in the project report, without my name and without the name of my organisation.</label></p>
<p class="q">Any short ID, such as "lab1" (not your name)</p><input type="text" id="pid" maxlength="30">
<p class="q">Are you responsible for these machines?</p><div id="role"></div></div>
<h2>Part 1: your machines</h2><p>Write down 8 to 12 machines that you look after. Please choose a mix: some that matter a lot, some that hardly matter.</p><div id="machines"></div>
<button type="button" class="quiet" id="more">Add another machine</button>
<h2>Part 2: 32 alerts</h2><p id="wait">This part opens when at least 8 machines are complete.</p>
<div id="part2" hidden><p>Imagine that these alerts came in today, each for one of your machines. Each one says how serious it looks from the network data alone, without knowing the machine.
Decide <b>how urgent it is for you</b>, because you know the machine.</p><ul id="levels"></ul><p>From now on please do not change the machines above.</p><div id="alerts"></div></div></main>
<footer><span id="count"></span><button type="button" id="save">Save my answers</button><span id="msg" role="status"></span></footer>
<script>
(function () {{
'use strict';
var D = {data}, LEVELS = Object.keys(D.levels), Q = Object.keys(D.questions), ROLE = ['yes', 'partly', 'no'], test = location.hash === '#selftest';
var S = {{opened: new Date().toISOString(), pid: '', role: '', agree: false, machines: [], answers: {{}}, fixed: 0}};
try {{ var old = test ? null : JSON.parse(localStorage.getItem(D.store)); if (old && old.machines) S = old; }} catch (e) {{}}
while (S.machines.length < D.least) S.machines.push({{}});
function id(x) {{ return document.getElementById(x); }}
function make(tag, text, parent) {{ var e = document.createElement(tag); if (text) e.textContent = text; if (parent) parent.appendChild(e); return e; }}
function keep() {{ if (!test) try {{ localStorage.setItem(D.store, JSON.stringify(S)); }} catch (e) {{}} show(); }}
function choices(parent, name, values, words, value, set) {{ values.forEach(function (v) {{ var l = make('label', '', parent), i = make('input', '', l); i.type = 'radio'; i.name = name; i.value = v; i.checked = value === v;
  i.addEventListener('change', function () {{ set(v); keep(); }}); l.appendChild(document.createTextNode(' ' + words(v))); }}); }}
function complete(m) {{ return !!(m.name && m.name.trim() && m.own && Q.every(function (q) {{ return m[q]; }})); }}
function ready() {{ return S.machines.filter(complete); }}
function count() {{ return S.fixed || ready().length; }}
function drawMachines() {{ var box = id('machines'); box.textContent = ''; S.machines.forEach(function (m, i) {{ var b = make('div', '', box); b.className = 'box'; b.id = 'm' + i;
  make('p', 'Machine ' + (i + 1) + ': what is it for?', b).className = 'q'; var n = make('input', '', b); n.type = 'text'; n.maxLength = 60; n.value = m.name || ''; n.disabled = !!S.fixed; n.setAttribute('aria-label', 'Machine ' + (i + 1));
  n.addEventListener('input', function () {{ m.name = n.value; keep(); }});
  Q.forEach(function (q) {{ make('p', D.questions[q], b).className = 'q'; choices(make('div', '', b), 'm' + i + q, Object.keys(D.harm), function (v) {{ return D.harm[v]; }}, m[q], function (v) {{ m[q] = v; }}); }});
  make('p', 'All in all, how important is this machine to you?', b).className = 'q'; choices(make('div', '', b), 'm' + i + 'own', LEVELS, function (v) {{ return v; }}, m.own, function (v) {{ m.own = v; }});
  if (S.fixed) b.querySelectorAll('input').forEach(function (x) {{ x.disabled = true; }}); }}); }}
function drawAlerts() {{ var box = id('alerts'); box.textContent = ''; var list = ready(); D.alerts.forEach(function (a) {{ var b = make('div', '', box); b.className = 'box'; b.id = 'a' + a.number;
  make('p', 'Alert ' + a.number + ' of ' + D.alerts.length + ', on: ' + list[a.turn % S.fixed].name, b).className = 'q'; make('p', a.alert, b); var s = make('p', 'Seriousness, from the network data alone: ', b); make('span', a.severity, s).className = 'sev';
  make('p', 'How urgent is it for you?', b).className = 'q'; choices(make('div', '', b), 'a' + a.number, LEVELS, function (v) {{ return v; }}, S.answers[a.number], function (v) {{ S.answers[a.number] = v; }}); }}); }}
function show() {{ var m = ready().length, n = Object.keys(S.answers).length; S.machines.forEach(function (x, i) {{ var b = id('m' + i); if (b) b.className = complete(x) ? 'box done' : 'box'; }});
  D.alerts.forEach(function (a) {{ var b = id('a' + a.number); if (b) b.className = S.answers[a.number] ? 'box done' : 'box'; }});
  id('count').textContent = m + ' machines, ' + n + ' of ' + D.alerts.length + ' alerts'; id('more').hidden = !!S.fixed || S.machines.length >= D.most; id('open').hidden = !!S.fixed || m < D.least; id('wait').hidden = !!S.fixed || m >= D.least; id('part2').hidden = !S.fixed; }}
function csv() {{ var now = new Date().toISOString(), rows = [D.header]; function cell(v) {{ return '"' + String(v === undefined ? '' : v).replace(/"/g, '""').replace(/[\\r\\n]+/g, ' ') + '"'; }}
  function row(o) {{ rows.push(D.header.map(function (h) {{ return cell(o[h]); }})); }} var base = {{person_id: S.pid.trim(), role: S.role, agreed: S.agree ? 'yes' : 'no', opened_utc: S.opened, saved_utc: now}};
  ready().forEach(function (m, i) {{ var o = Object.assign({{part: 'machine', number: i + 1, machine: m.name.trim(), own_importance: m.own}}, base); Q.forEach(function (q) {{ o[q] = m[q]; }}); row(o); }});
  D.alerts.forEach(function (a) {{ var m = S.fixed ? ready()[a.turn % S.fixed].name.trim() : ''; row(Object.assign({{part: 'alert', number: a.number, machine: m, priority: S.answers[a.number]}}, base)); }});
  return rows.map(function (r) {{ return r.join(','); }}).join('\\r\\n') + '\\r\\n'; }}
function missing() {{ if (!S.agree) return 'Please tick the box "I agree" at the top.'; if (!/^[A-Za-z0-9_-]{{1,30}}$/.test(S.pid.trim())) return 'Please write a short ID at the top (letters and digits).'; if (!S.role) return 'Please say at the top if you are responsible for the machines.';
  if (ready().length < D.least) return 'Please complete at least 8 machines.'; var open = D.alerts.length - Object.keys(S.answers).length; return open ? open + ' alerts are still open.' : ''; }}
var open = make('button', 'My machines are complete, show the alerts'); open.type = 'button'; open.id = 'open'; id('wait').after(open);
open.addEventListener('click', function () {{ S.machines = ready(); S.fixed = S.machines.length; drawMachines(); drawAlerts(); keep(); if (!test) id('part2').scrollIntoView(); }});
id('more').addEventListener('click', function () {{ S.machines.push({{}}); drawMachines(); keep(); }});
id('agree').checked = S.agree; id('agree').addEventListener('change', function () {{ S.agree = id('agree').checked; keep(); }}); id('pid').value = S.pid; id('pid').addEventListener('input', function () {{ S.pid = id('pid').value; keep(); }});
choices(id('role'), 'role', ROLE, function (v) {{ return v; }}, S.role, function (v) {{ S.role = v; }}); LEVELS.forEach(function (v) {{ var li = make('li', '', id('levels')); make('b', v, li); li.appendChild(document.createTextNode(': ' + D.levels[v])); }});
id('save').addEventListener('click', function () {{ var m = missing(), l = document.createElement('a'); l.href = URL.createObjectURL(new Blob([csv()], {{type: 'text/csv'}})); l.download = m ? D.file.replace('.csv', '_unfinished.csv') : D.file; document.body.appendChild(l); l.click(); l.remove();
  id('msg').textContent = m ? 'Saved, but not finished: ' + m : 'Saved. Thank you! Please send the file back.'; }});
drawMachines(); if (S.fixed) drawAlerts(); show();
if (test) {{ S.pid = 'test1'; S.role = 'yes'; S.agree = true; var H = Object.keys(D.harm); S.machines.concat([{{}}, {{}}]).slice(0, 10).forEach(function (m, i) {{ m.name = 'machine, "' + (i + 1) + '"'; Q.forEach(function (q, k) {{ m[q] = H[(i + k) % 4]; }}); m.own = LEVELS[i % 4]; S.machines[i] = m; }});
  drawMachines(); show(); id('open').click(); D.alerts.forEach(function (a) {{ document.querySelector('input[name="a' + a.number + '"][value="' + LEVELS[a.number % 4] + '"]').click(); }}); var out = make('pre', csv(), document.body); out.id = 'selftest'; document.title = 'SELFTEST ' + (missing() || 'complete'); }}
}})();
</script></body></html>"""


def build() -> None:
    if PACK.exists():
        raise SystemExit(f"Refusing to overwrite {PACK}")
    cases = select()
    forms = {}
    for person in PEOPLE:
        text = page(person, cases)
        for word in ("table", "PRIVATE", "official_test_id", "baseline", "NIST", "TriageMind", "one level", "expected"):
            if re.search(rf"\b{word}\b", text):
                raise RuntimeError(f"Blinding check failed: {word!r}")
        forms[person] = PACK / f"form_person_{person}.html"
        PACK.mkdir(parents=True, exist_ok=True)
        forms[person].write_text(text, encoding="utf-8")
    (PACK / "returned").mkdir()
    cases.to_csv(PACK / "PRIVATE_key.csv", index=False)
    (PACK / "COORDINATOR_README.md").write_text(
        "# Real machines: a form for the person who looks after them (coordinator)\n\nPurpose: test the app's priority with real machines (guide point 18).\n\n"
        "1. Find a person who is responsible for real machines, such as the person in charge of a laboratory. Not a member of the team, not one of the three reviewers.\n"
        "2. Send only `form_person_1.html`. A second person gets `form_person_2.html`, a third `form_person_3.html`. One person is enough.\n"
        "3. Do not say what answers are expected or how the app works out the priority.\n4. Save the file they send back, unchanged, in `returned/`.\n"
        "5. `python scripts/priority_real_machines_v1.py check`, then `evaluate` (once).\n\nNever send `PRIVATE_key.csv` or `manifest.json`. Never edit a returned file.\n", encoding="utf-8")
    (PACK / "manifest.json").write_text(json.dumps({"created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__, "seed": SEED, "key_sha256": sha256(PACK / "PRIVATE_key.csv"),
                                                    "table_sha256": hashlib.sha256(json.dumps(load_table()).encode()).hexdigest(), "forms_sha256": {p.name: sha256(p) for p in forms.values()}}, indent=2), encoding="utf-8")
    print("built", PACK, len(cases), "alerts", cases["flow_severity"].value_counts().to_dict())


def returned(person: int) -> Path:
    return PACK / "returned" / f"person_{person}_real_machines.csv"


def read(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Machines, alerts and problems of a returned file."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != HEADER:
            return pd.DataFrame(), pd.DataFrame(), ["the header is not the form's header (was the file edited?)"]
        rows = pd.DataFrame(list(reader), columns=HEADER)
    key, machines, alerts, wrong = pd.read_csv(PACK / "PRIVATE_key.csv"), rows[rows["part"] == "machine"].reset_index(drop=True), rows[rows["part"] == "alert"].reset_index(drop=True), []
    if len(machines) + len(alerts) != len(rows):
        wrong.append("a row is neither a machine nor an alert")
    if not LEAST <= len(machines) <= MOST or not machines["machine"].str.strip().all():
        wrong.append(f"{len(machines)} machines with a name")
    if any(not machines[c].isin(HARM).all() for c in ASKED) or not machines["own_importance"].isin(IMPORTANCE).all():
        wrong.append("an answer about a machine is missing")
    if alerts["number"].tolist() != key["number"].astype(str).tolist():
        wrong.append("the alerts are not those of the form")
    elif len(machines) and alerts["machine"].tolist() != [machines["machine"][t % len(machines)] for t in key["turn"]]:
        wrong.append("an alert has another machine than in the form")
    if not alerts["priority"].isin(LEVELS).all():
        wrong.append(f"{int((~alerts['priority'].isin(LEVELS)).sum())} alerts without a priority")
    if set(rows["agreed"]) != {"yes"}:
        wrong.append("the person did not agree to the use of the answers")
    if rows["person_id"].nunique() != 1 or not rows["role"].isin(("yes", "partly", "no")).all():
        wrong.append("the ID or the answer about responsibility is missing")
    return machines, alerts, wrong


def check() -> None:
    for person in PEOPLE:
        print(f"person {person}:", "not returned yet" if not returned(person).exists() else read(returned(person))[2] or "complete")


def score(machines: pd.DataFrame, alerts: pd.DataFrame, key: pd.DataFrame) -> dict:
    """The measures of one person."""
    from sklearn.metrics import cohen_kappa_score  # noqa: PLC0415

    index, table = {v: i for i, v in enumerate(LEVELS)}, load_table()
    asked = [importance_from_harm(**{q: r[c] for c, q in ASKED.items()})["importance"] for _, r in machines.iterrows()]
    own, which = machines["own_importance"].tolist(), [t % len(machines) for t in key["turn"]]
    severity, given = key["flow_severity"].tolist(), alerts["priority"].map(index).to_numpy()
    said = {"app": [table[s][asked[m]] for s, m in zip(severity, which)], "severity": severity, "NIST SP 800-30": [NIST_TABLE[s][asked[m]] for s, m in zip(severity, which)],
            "importance alone": [asked[m] for m in which], "app, importance in their own words": [table[s][own[m]] for s, m in zip(severity, which)]}
    away = {n: np.abs(np.array([index[v] for v in s]) - given) for n, s in said.items()}
    rng = np.random.default_rng(SEED)
    gain = (away["app"] == 0).astype(float) - (away["severity"] == 0)
    interval = np.percentile(gain[rng.integers(0, len(gain), (DRAWS, len(gain)))].mean(axis=1), [2.5, 97.5]).tolist()
    exact = {n: float((a == 0).mean()) for n, a in away.items()}
    reading = "holds on real machines" if exact["app"] >= 0.60 and interval[0] > 0 else "partly" if exact["app"] >= 0.50 and exact["app"] > exact["severity"] else "does not hold"
    return {"machines": len(machines), "alerts": len(alerts), "responsible": alerts["role"].iloc[0], "exact": exact, "at_most_one_level_away": {n: float((a <= 1).mean()) for n, a in away.items()},
            "app_minus_severity": {"value": float(gain.mean()), "ci95": interval}, "kappa_linear_app": float(cohen_kappa_score([index[v] for v in said["app"]], given, weights="linear", labels=range(4))),
            "importance": {"from_three_questions": asked, "in_their_own_words": own, "equal": int(sum(a == b for a, b in zip(asked, own))),
                           "at_most_one_level_apart": int(sum(abs(index[a] - index[b]) <= 1 for a, b in zip(asked, own)))}, "reading": reading}


def evaluate() -> None:
    if OUT.exists():
        raise SystemExit(f"Already evaluated: {OUT}")
    manifest, back = json.loads((PACK / "manifest.json").read_text(encoding="utf-8")), [p for p in PEOPLE if returned(p).exists()]
    if sha256(PACK / "PRIVATE_key.csv") != manifest["key_sha256"] or hashlib.sha256(json.dumps(load_table()).encode()).hexdigest() != manifest["table_sha256"]:
        raise SystemExit("The key or the app's table changed after the forms were built")
    if not back:
        raise SystemExit("No form is back")
    files, key = {p: read(returned(p)) for p in back}, pd.read_csv(PACK / "PRIVATE_key.csv")
    if any(wrong for _, _, wrong in files.values()):
        raise SystemExit("A form is not complete; run check")
    if len({a["person_id"].iloc[0].strip().lower() for _, a, _ in files.values()}) != len(back):
        raise SystemExit("Two files have the same ID")
    people = {f"person {p}": score(m, a, key) for p, (m, a, _) in files.items()}
    OUT.mkdir(parents=True)  # the names of the machines stay on this computer; only levels are saved
    (OUT / "summary.json").write_text(json.dumps({"experiment": "priority_real_machines_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__, "people": people,
                                                  "returned_sha256": {returned(p).name: sha256(returned(p)) for p in back}}, indent=2), encoding="utf-8")
    print(json.dumps(people, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("build", "check", "evaluate"))
    {"build": build, "check": check, "evaluate": evaluate}[parser.parse_args().action]()
