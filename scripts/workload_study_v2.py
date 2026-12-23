"""A larger timed workload study, version 2 (prepared 23 Dec 2026; asked by the project guide, point 42).

Version 1 (scripts/workload_study_v1.py) had 40 alerts and two reviewers, and only 15 of its alerts were attacks, so it said
little about missed attacks. Version 2 keeps its design and form, with four changes fixed before any alert is seen:
  1 80 alerts instead of 40: 40 attacks and 40 normal flows, drawn at random (seed 20261224) from the official test file,
    none used in any earlier study (all earlier keys, workload v1 and severity round 4 included), no two with the same field
    values. Blocks A and B of 40 each hold 20 attacks and 20 normal flows. Half attacks is more than a SOC sees; it is chosen
    so that missed attacks can be counted, and the report must say so.
  2 Up to four reviewers: reviewers 1 and 2 are required; reviewers 3 and 4, if there are two more people, repeat the plan
    of 1 and 2 on the same alerts. They should be people who did not do version 1.
  3 "Following TriageMind" is measured on the main choice, attack or normal (the corrected measure of
    scripts/workload_study_followup_v1.py), not on the category.
  4 The paired tests are part of the plan: time per alert (Wilcoxon signed-rank, mean of the reviewers per alert and
    condition) and decision right (exact McNemar, per alert, on the first pair of reviewers).
Design   crossover; each reviewer works alone and sees one alert at a time:
           reviewers 1 and 3   part 1: block A without TriageMind   part 2: block B with TriageMind's output
           reviewers 2 and 4   part 1: block A with TriageMind      part 2: block B without TriageMind
         The dataset category is never shown. With TriageMind the reviewer also sees its category and confidence, severity,
         decision with reasons and the first five techniques (pipeline v6).
Answers  per alert: attack or normal (or cannot tell), close or escalate, the attack type, the severity; the time while the
         alert is on screen and the page is visible; a Pause button stops the clock.
Measures per condition: median and total time, decisions right, attacks closed (false dismissals), category right on attacks;
         per reviewer; following TriageMind when it was right and when it was wrong. Evaluated once, after the files are back.

Usage: python scripts/workload_study_v2.py build | check | evaluate
         build     -> data/human_study_v1/workload_v2/ (forms, PRIVATE_key.csv, manifest.json, COORDINATOR_README.md)
         check     checks the returned files in data/human_study_v1/workload_v2/returned/
         evaluate  -> results/human_study_v1/workload_v2/summary.json, per_answer.csv (runs once)
"""

from __future__ import annotations

import argparse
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
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import prepare_severity_review_pack_v2 as pack  # noqa: E402
from src.evaluation.flow_studies import read_csv  # noqa: E402

PHASE, SEED, PER_BLOCK = "workload_v2", 20261224, 40
PACK, OUT = ROOT / "data/human_study_v1/workload_v2", ROOT / "results/human_study_v1/workload_v2"
TRAIN = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv"
TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
CATEGORIES = ("Normal", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode", "Worms")
LEVELS = ("Low", "Medium", "High", "Critical")
HEADER = ["case_id", "reviewer_id", "part", "condition", "attack", "action", "category", "severity", "seconds", "pauses"]
PLAN = {1: (("A", "alone"), ("B", "with")), 2: (("A", "with"), ("B", "alone")),
        3: (("A", "alone"), ("B", "with")), 4: (("A", "with"), ("B", "alone"))}
REQUIRED = (1, 2)
FEATURES = [c for c in pd.read_csv(TEST, nrows=1).columns if c not in ("id", "label", "attack_cat")]

GUIDE = """
<h2>What you do</h2>
<p>You are a security analyst. For each network alert, decide <b>whether it is an attack</b>, <b>whether you would close it or escalate it</b>
for investigation, <b>what type of attack</b> it is and <b>how severe</b> it is. Work at your normal pace, as you would at work.</p>
<p>The study has two parts of 40 alerts. In one part you see only the alert. In the other part you also see the suggestion of
<b>TriageMind</b>, the tool we built. TriageMind can be wrong: decide for yourself.</p>
<h2>Rules</h2>
<ul><li>Work alone. Do not talk about the alerts with anyone, do not use any AI tool and do not search the internet.</li>
<li>One alert is shown at a time. The page measures how long each alert is on the screen. If you need a break, press <b>Pause</b>;
the clock stops and the alert is hidden. Switching to another window also stops the clock.</li>
<li>You cannot go back to an earlier alert. That keeps the times honest.</li>
<li>When you are done, press <b>Download my answers</b> and send the file without opening it in Excel. If the page is closed by
mistake, open it again in the same browser: it continues where you stopped.</li></ul>
<h2>The answers</h2>
<ul><li><b>Attack or normal:</b> choose "cannot tell" only if the evidence really does not allow a choice.</li>
<li><b>Close or escalate:</b> close means no one needs to look at it again; escalate means it goes to investigation.</li>
<li><b>Attack type:</b> the UNSW-NB15 categories, explained below; choose "not sure" if you cannot tell.</li>
<li><b>Severity:</b> Low, Medium, High or Critical, as in the severity review.</li></ul>
<p>It takes about 60 to 90 minutes. You may stop between the two parts and continue later in the same browser.</p>
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def studied() -> set[int]:
    """Every official test flow of any earlier study key (severity rounds, workload v1, ...)."""
    flows = set()
    for key in (ROOT / "data/human_study_v1").glob("**/PRIVATE_key.csv"):
        if PACK in key.parents:
            continue
        frame = pd.read_csv(key)
        if "official_test_id" in frame.columns:
            flows |= set(frame["official_test_id"].dropna().astype(int))
    return flows


def select(test: pd.DataFrame) -> pd.DataFrame:
    pool = test.drop(index=sorted(studied() & set(test.index)))
    pool = pool[~pool.duplicated(subset=FEATURES, keep=False)]
    half = PER_BLOCK // 2
    attacks = pool[pool["label"] == 1].sample(n=2 * half, random_state=SEED)
    normal = pool[pool["label"] == 0].sample(n=2 * half, random_state=SEED)
    chosen = pd.concat([attacks.iloc[:half], normal.iloc[:half], attacks.iloc[half:], normal.iloc[half:]])
    chosen = chosen.assign(block=["A"] * PER_BLOCK + ["B"] * PER_BLOCK)
    chosen["case_id"] = ["WL-" + hashlib.sha256(f"{PHASE}:{i}".encode()).hexdigest()[:8].upper() for i in chosen.index]
    return chosen


def triagemind(chosen: pd.DataFrame) -> pd.DataFrame:
    from src.pipeline.flow_triage import FlowTriagePipeline

    pipe = FlowTriagePipeline.from_defaults(load_retriever=True)
    rows = []
    for flow_id, row in chosen.iterrows():
        r = pipe.triage(row[FEATURES].to_dict(), flow_id=str(row["case_id"]))
        rows.append({"official_test_id": flow_id, "tm_category": r["attack_category"]["predicted"], "tm_probability": r["attack_category"]["probability"],
                     "tm_severity": r["severity"]["severity"], "tm_critical_reason": r["severity"].get("critical_reason") or "",
                     "tm_decision": r["decision"]["outcome"], "tm_reasons": " | ".join(r["decision"]["reasons"]),
                     "tm_selected": (r["selected_technique"] or {}).get("technique_id", ""),
                     "tm_candidates": " | ".join(f"{c['technique_id']} {c['name']}" for c in r["mitre_candidates"]),
                     "pipeline_version": r["pipeline_version"]})
    return pd.DataFrame(rows).set_index("official_test_id")


def tm_box(t: pd.Series) -> str:
    e = html.escape
    critical = f" ({e(t['tm_critical_reason'])})" if t["tm_critical_reason"] else ""
    selected = f"<br>Selected technique: <b>{e(t['tm_selected'])}</b>" if t["tm_selected"] else ""
    return ('<div class="tm"><h3>TriageMind suggests</h3>'
            f"<p>Attack type: <b>{e(t['tm_category'])}</b> ({t['tm_probability']:.0%} sure)<br>Severity: <b>{e(t['tm_severity'])}</b>{critical}<br>"
            f"Decision: <b>{e(t['tm_decision'])}</b>{selected}</p>"
            f"<p class=\"note\">Why: {e(t['tm_reasons'])}</p>"
            f"<details><summary>The five techniques it found</summary><p class=\"note\">{e(t['tm_candidates']).replace(' | ', '<br>')}</p></details>"
            '<p class="note">TriageMind can be wrong. Decide for yourself.</p></div>')


def questions(case_id: str) -> str:
    e = html.escape(case_id)

    def radios(field: str, values) -> str:
        return "".join(f'<label><input type="radio" name="{e}__{field}" value="{v}" data-field="{field}"> {t}</label>' for v, t in values)

    options = '<option value="">choose…</option>' + "".join(f'<option value="{c}">{c}</option>' for c in CATEGORIES[1:]) + \
        '<option value="not sure">not sure</option><option value="not an attack">not an attack</option>'
    return ('<div class="answer"><h3>Your decision</h3>'
            f'<div class="q"><b>1. Is this an attack?</b>{radios("attack", (("attack", "Attack"), ("normal", "Normal traffic"), ("cannot tell", "Cannot tell")))}</div>'
            f'<div class="q"><b>2. What do you do with the alert?</b>{radios("action", (("close", "Close it"), ("escalate", "Escalate for investigation")))}</div>'
            f'<div class="q"><b>3. Attack type</b><select data-field="category">{options}</select></div>'
            f'<div class="q"><b>4. Severity</b>{radios("severity", ((v, v) for v in LEVELS))}</div>'
            '<button type="button" class="save">Save and next</button></div>')


def card(index: int, case_id: str, row: pd.Series, normal: pd.DataFrame, ordered: dict, extra: str) -> str:
    text = pack.card_html(index, PER_BLOCK, case_id, row, normal, ordered, False)
    panel = pack.answer_panel(case_id)
    if text.count(panel) != 1:
        raise RuntimeError("Card layout changed")
    text = text.replace(panel, f'<div class="side">{extra}{questions(case_id)}</div>')
    return text.replace('<span class="badge" data-badge="' + html.escape(case_id) + '">not answered</span>', "")


CSS = pack.CSS + """
.case{display:none} .case.show{display:block} .side{align-self:start;position:sticky;top:64px} .side .answer{position:static}
.tm{background:#fff8e1;border:1px solid #f0d48a;border-radius:6px;padding:8px 12px;margin-bottom:10px} .tm h3{margin-top:2px}
.screen{background:#fff;border:1px solid #d9dde3;border-radius:6px;padding:16px;margin:16px 0} .screen button,.save{background:#3b6fb6;color:#fff;border:0;border-radius:4px;padding:8px 14px;font-size:15px;cursor:pointer}
#paused{display:none} .hidden{display:none}
"""

JS = r"""
(function () {
  'use strict';
  var KEY = 'triagemind-' + PHASE + '-reviewer' + SLOT, selfTest = location.hash === '#selftest';
  var state = JSON.parse((!selfTest && localStorage.getItem(KEY)) || 'null') || { reviewer_id: '', at: -1, answers: {}, ms: {}, pauses: {} };
  var shownAt = null, paused = false;
  function save() { if (!selfTest) localStorage.setItem(KEY, JSON.stringify(state)); }
  function $(s, r) { return (r || document).querySelector(s); }
  function all(s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); }
  function caseEl(i) { return document.getElementById('case-' + ORDER[i].id); }
  function running() { return shownAt !== null && !paused && !document.hidden; }
  function stopClock() { if (shownAt !== null) { var c = ORDER[state.at].id; state.ms[c] = (state.ms[c] || 0) + (Date.now() - shownAt); shownAt = null; save(); } }
  function startClock() { if (state.at >= 0 && state.at < ORDER.length && !paused && !document.hidden) shownAt = Date.now(); }
  function progress() { $('#progress').textContent = Math.min(Math.max(state.at, 0), ORDER.length) + ' / ' + ORDER.length + ' done'; }
  function show() {
    all('.case').forEach(function (el) { el.classList.remove('show'); });
    all('.screen').forEach(function (el) { el.classList.add('hidden'); });
    progress();
    if (state.at < 0) { $('#start').classList.remove('hidden'); return; }
    if (state.at >= ORDER.length) { $('#end').classList.remove('hidden'); return; }
    if (state.at === PART1 && !state.part2) { $('#between').classList.remove('hidden'); return; }
    caseEl(state.at).classList.add('show'); window.scrollTo(0, 0); startClock();
  }
  function read(el) {
    var a = {};
    ['attack', 'action', 'severity'].forEach(function (f) { var c = $('input[data-field="' + f + '"]:checked', el); a[f] = c ? c.value : ''; });
    a.category = $('select[data-field="category"]', el).value;
    return a;
  }
  function next() {
    var el = caseEl(state.at), a = read(el);
    if (!a.attack || !a.action || !a.category || !a.severity) { alert('Please answer all four questions.'); return; }
    stopClock(); state.answers[ORDER[state.at].id] = a; state.at += 1; save(); show();
  }
  function csvCell(v) { v = String(v == null ? '' : v); return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
  function csv() {
    var lines = [HEADER.join(',')];
    ORDER.forEach(function (o, i) {
      var a = state.answers[o.id]; if (!a) return;
      lines.push([o.id, state.reviewer_id, i < PART1 ? 1 : 2, o.condition, a.attack, a.action, a.category, a.severity,
                  ((state.ms[o.id] || 0) / 1000).toFixed(1), state.pauses[o.id] || 0].map(csvCell).join(','));
    });
    return lines.join('\n') + '\n';
  }
  function download() {
    stopClock(); startClock();
    var blob = new Blob(['\ufeff' + csv()], { type: 'text/csv;charset=utf-8' }), link = document.createElement('a');
    link.href = URL.createObjectURL(blob); link.download = FILENAME; document.body.appendChild(link); link.click(); link.remove();
  }
  $('#reviewer').value = state.reviewer_id;
  $('#reviewer').addEventListener('input', function (e) { state.reviewer_id = e.target.value.trim(); save(); });
  $('#begin').addEventListener('click', function () {
    if (!state.reviewer_id) { alert('Please type your initials first (top left).'); return; }
    state.at = 0; save(); show();
  });
  $('#begin2').addEventListener('click', function () { state.part2 = true; save(); show(); });
  all('.save').forEach(function (b) { b.addEventListener('click', next); });
  $('#download').addEventListener('click', download);
  $('#pause').addEventListener('click', function () {
    if (state.at < 0 || state.at >= ORDER.length) return;
    if (!paused) { stopClock(); paused = true; var c = ORDER[state.at].id; state.pauses[c] = (state.pauses[c] || 0) + 1; save();
                   caseEl(state.at).classList.remove('show'); $('#paused').style.display = 'block'; $('#pause').textContent = 'Continue'; }
    else { paused = false; $('#paused').style.display = 'none'; $('#pause').textContent = 'Pause'; show(); }
  });
  document.addEventListener('visibilitychange', function () { if (document.hidden) stopClock(); else if (!paused) startClock(); });
  window.addEventListener('beforeunload', stopClock);
  if (selfTest) {
    state.reviewer_id = 'TEST'; state.at = 0; state.part2 = true;
    ORDER.forEach(function (o, i) {
      var el = caseEl(i);
      all('input[data-field="attack"]', el)[i % 3].checked = true; all('input[data-field="action"]', el)[i % 2].checked = true;
      $('select[data-field="category"]', el).selectedIndex = 1 + (i % 11); all('input[data-field="severity"]', el)[i % 4].checked = true;
      state.at = i; shownAt = Date.now() - 1000 * (i + 1); next();
    });
    var out = document.getElementById('selftest-result'); out.hidden = false; out.textContent = csv();
  } else { show(); }
})();
"""


def page(slot: int, order: list[dict], cards: list[str], guide_html: str) -> str:
    constants = (f"var PHASE = {json.dumps(PHASE)}, SLOT = {slot}, ORDER = {json.dumps(order)}, PART1 = {PER_BLOCK}, "
                 f"HEADER = {json.dumps(HEADER)}, FILENAME = {json.dumps(f'reviewer_{slot}_{PHASE}.csv')};")
    first, second = ("without" if c == "alone" else "with" for _, c in PLAN[slot])
    title = f"Triage study · {2 * PER_BLOCK} alerts · Reviewer {slot}"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>{CSS}</style></head>
<body>
<header class="bar"><h1>{title}</h1>
<span>Reviewer ID: <input id="reviewer" placeholder="your initials" autocomplete="off"></span>
<span id="progress"></span><button id="pause" type="button">Pause</button>
<button id="download" type="button">Download my answers</button></header>
<main>
<details class="guidebox" open><summary>Guide — read this before you start (click to open or close)</summary>{guide_html}</details>
<div class="screen hidden" id="start"><p><b>Part 1: {PER_BLOCK} alerts {first} TriageMind's suggestion.</b> Type your initials at the top, then start.
The clock runs only while an alert is on the screen.</p><button id="begin" type="button">Start part 1</button></div>
<div class="screen hidden" id="between"><p><b>Part 1 is done.</b> You may take a short break now; the clock is stopped.</p>
<p><b>Part 2: {PER_BLOCK} other alerts {second} TriageMind's suggestion.</b></p><button id="begin2" type="button">Start part 2</button></div>
<div class="screen hidden" id="end"><p><b>All {2 * PER_BLOCK} alerts are done. Thank you!</b> Press <b>Download my answers</b> and send the file.</p></div>
<div class="screen" id="paused"><p><b>Paused.</b> The clock is stopped. Press <b>Continue</b> at the top when you are ready.</p></div>
{"".join(cards)}
<pre id="selftest-result" hidden></pre>
</main>
<script>{constants}</script>
<script>{JS}</script>
</body></html>
"""


def build() -> None:
    if PACK.exists():
        raise SystemExit(f"Already built: {PACK}")
    train, test = pd.read_csv(TRAIN, low_memory=False), pd.read_csv(TEST, low_memory=False).set_index("id")
    chosen = select(test)
    tm = triagemind(chosen)
    normal = train[train["attack_cat"] == "Normal"]
    ordered = {f: np.sort(normal[f].to_numpy(float)) for f, _, _ in pack.FIELDS if f not in pack.CATEGORICAL}
    guide = GUIDE + "<h2>Attack types of the dataset</h2><table class=\"guide\">" + "".join(
        f"<tr><td><b>{c}</b></td><td>{html.escape(pack.CATEGORY_DEFINITIONS.get(c, ''))}</td></tr>" for c in CATEGORIES[1:]) + "</table>"
    rng = random.Random(SEED)
    for slot, parts in PLAN.items():
        order, cards = [], []
        for block, condition in parts:
            ids = list(chosen.index[chosen["block"] == block])
            rng.shuffle(ids)
            for i, flow in enumerate(ids, start=1):
                cid = chosen.loc[flow, "case_id"]
                order.append({"id": cid, "condition": condition})
                cards.append(card(i, cid, chosen.loc[flow], normal, ordered, tm_box(tm.loc[flow]) if condition == "with" else ""))
        text = page(slot, order, cards, guide)
        for word in ("official_test_id", "attack_cat", "PRIVATE", "dataset_label"):
            if word in text:
                raise RuntimeError(f"Blinding check failed: {word}")
        for flow in chosen.index:
            if f"Dataset attack category: {chosen.loc[flow, 'attack_cat']}" in text:
                raise RuntimeError("Blinding check failed: a dataset category is shown")
        folder = PACK / f"reviewer_{slot}"
        folder.mkdir(parents=True)
        (folder / f"triage_study_{PHASE}_reviewer_{slot}.html").write_text(text, encoding="utf-8")
    (PACK / "returned").mkdir()
    key = chosen[["case_id", "block", "attack_cat", "label"]].rename(columns={"attack_cat": "dataset_attack_cat", "label": "dataset_label"}).join(tm)
    key.rename_axis("official_test_id").reset_index().to_csv(PACK / "PRIVATE_key.csv", index=False)
    (PACK / "manifest.json").write_text(json.dumps({
        "phase": PHASE, "built_local": datetime.now().isoformat(timespec="seconds"), "seed": SEED, "plan": {str(k): v for k, v in PLAN.items()},
        "key_sha256": sha256(PACK / "PRIVATE_key.csv"),
        "pipeline": {p: sha256(ROOT / p) for p in ("configs/flow_pipeline_v6.json", "configs/flow_risk_v6.json")},
        "forms_sha256": {f.name: sha256(f) for f in PACK.glob("reviewer_*/*.html")}}, indent=2), encoding="utf-8")
    (PACK / "COORDINATOR_README.md").write_text(
        "# Triage study (workload)\n\nGive reviewer_1/... to reviewer 1 and reviewer_2/... to reviewer 2, two different people. "
        "Reviewers 1 and 2 are required; give reviewer_3/... and reviewer_4/... to two more people if there are any, ideally people "
        "who did not do version 1. Do not give anyone PRIVATE_key.csv or manifest.json, and do not tell them which alerts are "
        f"attacks or that half of them are. Save the returned files unchanged as returned/reviewer_<n>_{PHASE}.csv, then run "
        "`python scripts/workload_study_v2.py check` and, when the files are complete, `python scripts/workload_study_v2.py evaluate` "
        "(once).\n", encoding="utf-8")
    print("built", PACK, "| categories:", chosen["attack_cat"].value_counts().to_dict(), "| TriageMind decisions:", tm["tm_decision"].value_counts().to_dict())


def returned(slot: int) -> Path:
    return PACK / "returned" / f"reviewer_{slot}_{PHASE}.csv"


def key() -> pd.DataFrame:
    return pd.read_csv(PACK / "PRIVATE_key.csv").set_index("case_id")


def problems(rows: list[dict], slot: int) -> list[str]:
    table, out = key(), []
    if not rows or list(rows[0]) != HEADER:
        return [f"columns are {list(rows[0]) if rows else 'missing'}"]
    seen = [r["case_id"] for r in rows]
    if sorted(seen) != sorted(table.index):
        out.append(f"{len(set(seen))} of {len(table)} alerts answered")
    plan = dict(PLAN[slot])
    for r in rows:
        c = r["case_id"]
        if c not in table.index:
            continue
        if r["condition"] != plan[table.loc[c, "block"]]:
            out.append(f"{c}: condition {r['condition']}")
        if r["attack"] not in ("attack", "normal", "cannot tell") or r["action"] not in ("close", "escalate") or r["severity"] not in LEVELS \
                or r["category"] not in (*CATEGORIES[1:], "not sure", "not an attack"):
            out.append(f"{c}: an answer is missing or unknown")
        if not re.fullmatch(r"\d+(\.\d)?", r["seconds"]) or float(r["seconds"]) <= 0:
            out.append(f"{c}: time {r['seconds']!r}")
    if len({r["reviewer_id"].strip().lower() for r in rows}) != 1:
        out.append("more than one reviewer ID")
    return out


def check() -> None:
    for slot in PLAN:
        if not returned(slot).exists():
            print(f"reviewer {slot}: not returned yet" + ("" if slot in REQUIRED else " (optional)"))
            continue
        found = problems(read_csv(returned(slot)), slot)
        print(f"reviewer {slot}: {len(found)} problems", found[:10])


def evaluate() -> dict:
    if OUT.exists():
        raise SystemExit(f"Already evaluated: {OUT}")
    manifest = json.loads((PACK / "manifest.json").read_text(encoding="utf-8"))
    if sha256(PACK / "PRIVATE_key.csv") != manifest["key_sha256"]:
        raise SystemExit("The key changed after the forms were built")
    table = key()
    slots = [*REQUIRED, *([3, 4] if returned(3).exists() and returned(4).exists() else [])]
    if any(not returned(s).exists() for s in REQUIRED):
        raise SystemExit("Reviewers 1 and 2 are required")
    if (returned(3).exists() or returned(4).exists()) and len(slots) == 2:
        raise SystemExit("Reviewers 3 and 4 come as a pair: wait for the other file, or remove the one that is there")
    frames = []
    for slot in slots:
        found = problems(read_csv(returned(slot)), slot)
        if found:
            raise SystemExit(f"reviewer {slot}: {found[:5]}")
        frames.append(pd.DataFrame(read_csv(returned(slot))).assign(slot=slot))
    ids = [f["reviewer_id"].iloc[0].strip().lower() for f in frames]
    if len(set(ids)) != len(ids):
        raise SystemExit("Two files have the same reviewer ID")
    answers = pd.concat(frames, ignore_index=True).join(table, on="case_id")
    answers["seconds"] = answers["seconds"].astype(float)
    attack = answers["dataset_label"] == 1
    answers["decision_right"] = np.where(attack, answers["attack"] == "attack", answers["attack"] == "normal")
    answers["action_right"] = np.where(attack, answers["action"] == "escalate", answers["action"] == "close")
    answers["category_right"] = answers["category"] == answers["dataset_attack_cat"]
    answers["tm_says"] = np.where(answers["tm_category"] == "Normal", "normal", "attack")
    answers["tm_right"] = answers["tm_says"] == np.where(attack, "attack", "normal")
    answers["follows_tm"] = answers["attack"] == answers["tm_says"]

    def measures(part: pd.DataFrame) -> dict:
        attacks = part[part["dataset_label"] == 1]
        return {"answers": len(part), "median_seconds": float(part["seconds"].median()), "mean_seconds": float(part["seconds"].mean()),
                "total_minutes": float(part["seconds"].sum() / 60), "decision_right": float(part["decision_right"].mean()),
                "cannot_tell": float((part["attack"] == "cannot tell").mean()), "action_right": float(part["action_right"].mean()),
                "attacks_closed": [int((attacks["action"] == "close").sum()), len(attacks)],
                "category_right_on_attacks": float(attacks["category_right"].mean()) if len(attacks) else None}

    by_condition = {c: measures(p) for c, p in answers.groupby("condition")}
    by_reviewer = {f"reviewer {s}": {c: measures(q) for c, q in p.groupby("condition")} for s, p in answers.groupby("slot")}
    paired = answers.pivot_table(index="case_id", columns="condition", values="seconds", aggfunc="mean")
    difference = paired["alone"] - paired["with"]
    test = wilcoxon(paired["alone"], paired["with"])
    first = answers[answers["slot"].isin(REQUIRED)].pivot_table(index="case_id", columns="condition", values="decision_right",
                                                                  aggfunc="first").astype(bool)
    only_with, only_alone = int((first["with"] & ~first["alone"]).sum()), int((first["alone"] & ~first["with"]).sum())
    with_tm = answers[answers["condition"] == "with"]

    def following(part: pd.DataFrame) -> dict:
        return {"answers": len(part), "followed": int(part["follows_tm"].sum()), "cannot_tell": int((part["attack"] == "cannot tell").sum()),
                "went_against": int(((part["attack"] != part["tm_says"]) & (part["attack"] != "cannot tell")).sum())}
    tm_alone = table.assign(right=(table["tm_category"] == table["dataset_attack_cat"]),
                            no_attack_said=table["tm_decision"] == "No attack indicated")
    summary = {"experiment": PHASE, "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "alerts": len(table), "by_condition": by_condition, "by_reviewer": by_reviewer,
               "paired_seconds": {"median_alone_minus_with": float(difference.median()), "mean_alone_minus_with": float(difference.mean()),
                                  "median_ratio_with_over_alone": float(paired["with"].median() / paired["alone"].median()),
                                  "wilcoxon_statistic": float(test.statistic), "wilcoxon_p_two_sided": float(test.pvalue)},
               "reviewers": len(slots),
               "decision_right_mcnemar_first_pair": {"right_only_with": only_with, "right_only_alone": only_alone,
                                                     "exact_p_two_sided": float(binomtest(only_with, only_with + only_alone, 0.5).pvalue)
                                                     if only_with + only_alone else None},
               "following_triagemind_on_attack_or_normal": {"when_triagemind_was_wrong": following(with_tm[~with_tm["tm_right"]]),
                                                            "when_triagemind_was_right": following(with_tm[with_tm["tm_right"]])},
               "triagemind_on_these_alerts": {"category_right": float(tm_alone["right"].mean()),
                                              "attacks_said_no_attack": int((tm_alone["no_attack_said"] & (tm_alone["dataset_label"] == 1)).sum())},
               "returned_sha256": {returned(s).name: sha256(returned(s)) for s in slots}}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    answers.drop(columns=["tm_reasons", "tm_candidates", "tm_critical_reason"]).to_csv(OUT / "per_answer.csv", index=False)
    print(json.dumps({k: summary[k] for k in ("by_condition", "paired_seconds", "decision_right_mcnemar_first_pair",
                                              "following_triagemind_on_attack_or_normal", "triagemind_on_these_alerts")}, indent=1, default=float))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("build", "check", "evaluate"))
    {"build": build, "check": check, "evaluate": evaluate}[parser.parse_args().action]()
