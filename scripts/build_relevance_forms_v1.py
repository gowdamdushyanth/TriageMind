"""HTML forms for the ATT&CK relevance study down to rank 10 (scripts/relevance_app_top10_v1.py).

The study was prepared as two CSV files. These pages show the same 231 rows, grouped by alert, with the alert's fields and the
official ATT&CK definitions beside them, and download the same CSV with the reviewer's ratings. The techniques of an alert are
in the order of their numbers, so the page shows no rank; it does not say where a technique came from. Nothing is filled in.

Usage: python scripts/build_relevance_forms_v1.py   -> data/human_study_v1/relevance_app_top10_v1/reviewer_<n>_form.html
"""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from build_grounding_forms_v1 import BASE, RUN, guide_parts  # noqa: E402
from evaluate_flow_retrieval_queries_v1 import FORM_FIELDS  # noqa: E402
from src.evaluation.flow_studies import read_csv  # noqa: E402

PACK = ROOT / "data/human_study_v1/relevance_app_top10_v1"

STYLE = """
*{box-sizing:border-box} body{margin:0;font:16px/1.5 system-ui,"Segoe UI",sans-serif;color:#1f2937;background:#f3f4f6}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #d1d5db;padding:10px 16px;display:flex;flex-wrap:wrap;gap:10px;align-items:center;z-index:1}
header input[type=text]{width:90px;padding:4px 6px} main{max-width:960px;margin:18px auto;padding:0 14px}
.card{background:#fff;border:1px solid #d1d5db;border-radius:8px;padding:16px 20px;margin-bottom:16px}
h2{font-size:20px;margin:0 0 4px} h3{font-size:17px;margin:0 0 6px} .soft{color:#4b5563;font-size:14px}
table{border-collapse:collapse;width:100%;font-size:14px} td,th{border:1px solid #e5e7eb;padding:4px 8px;text-align:left;vertical-align:top}
td.v{font-family:ui-monospace,Consolas,monospace;white-space:nowrap} td.m{color:#4b5563}
button,.label{cursor:pointer;border:1px solid #9ca3af;background:#fff;border-radius:6px;padding:6px 12px;font:inherit}
button:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #2563eb;outline-offset:1px}
.rate{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0} .rate button{flex:1;min-width:150px;padding:10px}
button.on{background:#1d4ed8;color:#fff;border-color:#1d4ed8} .comment{width:100%;padding:6px 8px;font:inherit}
.nav{display:flex;justify-content:space-between;gap:10px;margin-bottom:30px} .def p{margin:6px 0} summary{cursor:pointer;font-weight:600}
#bar{height:6px;background:#e5e7eb;width:100%} #fill{height:6px;background:#1d4ed8;width:0} #msg{color:#92400e}
"""

SCRIPT = r"""
(function () {
  'use strict';
  var selfTest = location.hash === '#selftest', CHOICES = [['0', '0 = Not relevant'], ['1', '1 = Partly relevant'], ['2', '2 = Clearly relevant']];
  var state = { id: '', at: 0, answers: {} }, $ = function (i) { return document.getElementById(i); };
  function make(tag, text, cls) { var e = document.createElement(tag); if (text) e.textContent = text; if (cls) e.className = cls; return e; }
  function answer(id) { return state.answers[id] || { v: '', c: '' }; }
  function save() { if (selfTest) return; try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) { $('msg').textContent = 'This browser cannot save. Download a backup often.'; } }
  function rated(x) { return /^[012]$/.test(answer(x.item_id).v); }
  function done(c) { return c.items.every(rated); }
  function progress() {
    var n = ITEMS.filter(rated).length; $('fill').style.width = (100 * n / ITEMS.length) + '%';
    $('progress').textContent = n + ' of ' + ITEMS.length + ' rated';
  }
  function show(top) {
    var c = CASES[state.at], fields = $('fields'), list = $('techniques'); fields.textContent = ''; list.textContent = '';
    $('case').textContent = 'Alert ' + (state.at + 1) + ' of ' + CASES.length; $('category').textContent = c.category; $('caseid').textContent = c.case_id;
    c.fields.forEach(function (f) { var r = make('tr'); r.appendChild(make('td', f[0])); r.appendChild(make('td', f[1], 'v')); r.appendChild(make('td', f[2], 'm')); fields.appendChild(r); });
    c.items.forEach(function (x) {
      var card = make('section', '', 'card'), rate = make('div', '', 'rate'), more = make('details'), comment = make('input', '', 'comment');
      card.appendChild(make('h3', x.technique_id + '  ' + x.technique_name));
      more.appendChild(make('summary', 'What this technique means (official text)')); var box = make('div', '', 'def');
      DEFINITIONS[x.technique_id].forEach(function (p) { box.appendChild(make('p', p)); }); more.appendChild(box); more.open = true; card.appendChild(more);
      CHOICES.forEach(function (o) {
        var b = make('button', o[1]); b.type = 'button';
        var paint = function () { [].forEach.call(rate.children, function (k, i) { var on = answer(x.item_id).v === CHOICES[i][0]; k.className = on ? 'on' : ''; k.setAttribute('aria-pressed', on); }); };
        b.onclick = function () { state.answers[x.item_id] = { v: o[0], c: comment.value }; save(); paint(); progress(); };
        rate.appendChild(b); if (rate.children.length === CHOICES.length) paint();
      });
      card.appendChild(make('div', 'How well does this technique fit the alert above?')); card.appendChild(rate);
      comment.type = 'text'; comment.placeholder = 'Comment (optional)'; comment.setAttribute('aria-label', 'Comment for ' + x.technique_id); comment.value = answer(x.item_id).c;
      comment.oninput = function () { state.answers[x.item_id] = { v: answer(x.item_id).v, c: comment.value }; save(); };
      card.appendChild(comment); list.appendChild(card);
    });
    $('next').textContent = state.at === CASES.length - 1 ? 'Finish' : 'Next alert'; progress(); if (top) window.scrollTo(0, $('alert').offsetTop - 90);
  }
  function go(i) { state.at = Math.max(0, Math.min(CASES.length - 1, i)); save(); $('msg').textContent = ''; show(true); }
  function openCase() {
    for (var k = 0; k < CASES.length; k++) { var i = (state.at + k) % CASES.length; if (!done(CASES[i])) { go(i); return; } }
    $('msg').textContent = 'Everything is rated. Press "Download my answers".';
  }
  function next() {
    if (!done(CASES[state.at])) { alert('Please rate every technique of this alert first.'); return; }
    if (state.at === CASES.length - 1) openCase(); else go(state.at + 1);
  }
  function quote(v) { return '"' + String(v == null ? '' : v).replace(/\r?\n|\r/g, ' ').replace(/"/g, '""') + '"'; }
  function csv() {
    return [HEADER.join(',')].concat(ITEMS.map(function (x) {
      var a = answer(x.item_id), r = Object.assign({}, x, { reviewer_id: state.id, relevance: a.v, comment: a.c });
      return HEADER.map(function (h) { return quote(r[h]); }).join(',');
    })).join('\r\n') + '\r\n';
  }
  function parse(text) {
    var rows = [], row = [], field = '', inside = false; text = text.replace(/^\ufeff/, '');
    for (var i = 0; i < text.length; i++) {
      var ch = text[i];
      if (inside) { if (ch === '"') { if (text[i + 1] === '"') { field += '"'; i++; } else inside = false; } else field += ch; }
      else if (ch === '"') inside = true; else if (ch === ',') { row.push(field); field = ''; }
      else if (ch === '\n') { row.push(field); rows.push(row); row = []; field = ''; } else if (ch !== '\r') field += ch;
    }
    if (field || row.length) { row.push(field); rows.push(row); } return rows;
  }
  function load(text) {
    var rows = parse(text), at = {}, known = {}, n = 0; (rows[0] || []).forEach(function (h, i) { at[h] = i; });
    if (at.item_id === undefined || at.relevance === undefined) return -1;
    ITEMS.forEach(function (x) { known[x.item_id] = true; });
    rows.slice(1).forEach(function (r) {
      var id = r[at.item_id], v = r[at.relevance] || '';
      if (known[id] && /^[012]$/.test(v)) { state.answers[id] = { v: v, c: r[at.comment] || '' }; n++; }
      state.id = state.id || r[at.reviewer_id] || '';
    });
    return n;
  }
  function download() {
    if (!state.id) { alert('Please type your ID at the top first.'); $('rid').focus(); return; }
    var left = ITEMS.length - ITEMS.filter(rated).length, link = make('a');
    link.href = URL.createObjectURL(new Blob([csv()], { type: 'text/csv;charset=utf-8' }));
    link.download = left ? FILENAME.replace('.csv', '_unfinished.csv') : FILENAME;
    document.body.appendChild(link); link.click(); setTimeout(function () { URL.revokeObjectURL(link.href); link.remove(); }, 1500);
    $('msg').textContent = left ? 'Backup saved. ' + left + ' techniques still need a rating.' : 'Finished. Send ' + FILENAME + ' back.';
  }
  if (!selfTest) { try { var old = JSON.parse(localStorage.getItem(KEY)); if (old && old.answers) state = old; } catch (e) { /* first visit */ } }
  $('back').onclick = function () { go(state.at - 1); }; $('next').onclick = next; $('open').onclick = openCase; $('download').onclick = download;
  $('rid').value = state.id; $('rid').oninput = function () { state.id = $('rid').value.trim(); save(); };
  $('file').onchange = function () {
    var f = $('file').files[0], reader = new FileReader(); if (!f) return;
    reader.onload = function () { var n = load(String(reader.result)); $('msg').textContent = n < 0 ? 'That is not an answers file.' : 'Loaded ' + n + ' ratings.'; $('rid').value = state.id; save(); show(); };
    reader.readAsText(f); $('file').value = '';
  };
  show();
  if (selfTest) {  // clicks a rating for every technique, writes the CSV, reads it back
    state.id = 'SELFTEST'; var k = 0;
    CASES.forEach(function (c, i) { state.at = i; show(); document.querySelectorAll('#techniques .rate').forEach(function (r) { r.children[k++ % 3].click(); }); });
    state.answers[ITEMS[0].item_id].c = 'a "quoted", comma';
    var text = csv(), sorted = function () { return JSON.stringify(ITEMS.map(function (x) { return answer(x.item_id); })); }, before = sorted();
    state.answers = {}; var n = load(text), out = make('pre', text); out.id = 'selftest';
    document.title = 'SELFTEST ' + (k === ITEMS.length && n === ITEMS.length && sorted() === before ? 'PASS' : 'FAIL'); document.body.appendChild(out);
  }
})();
"""


def definitions() -> dict[str, list[str]]:
    text = (PACK / "TECHNIQUE_DEFINITIONS.md").read_text(encoding="utf-8")
    parts = re.split(r"^## (T\d{4}(?:\.\d{3})?) .*$", text, flags=re.M)[1:]
    return {t: [p.strip() for p in body.split("\n\n") if p.strip() and not p.strip().startswith("https://attack.mitre.org")]
            for t, body in zip(parts[::2], parts[1::2])}


def cases(rows: list[dict], glossary: dict[str, str]) -> list[dict]:
    evidence = {r["case_id"]: r["evidence"] for r in read_csv(PACK / "relevance_cases.csv")}
    out = []
    for case in dict.fromkeys(r["case_id"] for r in rows):
        _, category, *lines = evidence[case].split("\n")
        fields = []
        for line in lines:
            label, value = line.rsplit(": ", 1)
            name = label.split(" ")[0]
            note = label[len(name):].strip().removeprefix("(").removesuffix(")").replace("\x92", "\u2019")
            fields.append([name, value, glossary.get(name) or note])
        out.append({"case_id": case, "category": category.rsplit(": ", 1)[1], "fields": fields,
                    "items": sorted((r for r in rows if r["case_id"] == case), key=lambda r: r["technique_id"])})
    return out


def page(slot: int, rows: list[dict], glossary: dict[str, str]) -> str:
    items = [{k: r[k] for k in ("item_id", "case_id", "technique_id", "technique_name")} for r in rows]
    embed = lambda value: json.dumps(value, ensure_ascii=False).replace("</", "<\\/")  # noqa: E731
    title = f"ATT&CK relevance review: reviewer {slot}"
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{html.escape(title)}</title><style>{STYLE}</style></head><body>
<header><strong>{html.escape(title)}</strong><label>Your ID <input type="text" id="rid" autocomplete="off" placeholder="R{slot}"></label>
<span id="progress"></span><button id="open" type="button">Next unfinished alert</button>
<button id="download" type="button">Download my answers</button>
<label class="label">Load answers <input id="file" type="file" accept=".csv" hidden></label><span id="msg" role="status"></span>
<div id="bar"><div id="fill"></div></div></header><main>
<details class="card" open><summary>Read this first</summary>
<p>Each page shows one network alert and a few MITRE ATT&amp;CK techniques (known ways attackers work). For each technique, decide
how well it fits <b>that alert</b>:</p>
<ul><li><b>0</b> = not relevant</li><li><b>1</b> = partly relevant</li><li><b>2</b> = clearly relevant</li></ul>
<p>There are {len(rows)} techniques to rate, on {len({r['case_id'] for r in rows})} alerts.</p>
<ul><li>Type your ID at the top first: <b>R{slot}</b>.</li>
<li>Work alone. Do not discuss the alerts with the other reviewer, and do not use ChatGPT, Gemini or any other AI tool.</li>
<li>All techniques of an alert may be 0. More than one may be 2. Use the alert and the official text, and decide for yourself.</li>
<li>Answers are saved in this browser, so you can stop and come back on the same computer. Download a backup after every sitting.</li>
<li>At the end, press <b>Download my answers</b> and send the file back. Do not open it in Excel.</li></ul></details>
<section class="card" id="alert"><h2 id="case"></h2><p>Attack type recorded in the dataset: <b id="category"></b> <span class="soft" id="caseid"></span></p>
<table><thead><tr><th>Field</th><th>Value</th><th>What it means</th></tr></thead><tbody id="fields"></tbody></table></section>
<div id="techniques"></div>
<div class="nav"><button id="back" type="button">Previous alert</button><button id="next" type="button">Next alert</button></div></main>
<script>var ITEMS={embed(items)},CASES={embed(cases(items, glossary))},DEFINITIONS={embed(definitions())},HEADER={embed(list(FORM_FIELDS))},
FILENAME={embed(f"reviewer_{slot}_relevance_top10.csv")},KEY={embed(f"triagemind-relevance-top10-{slot}")};</script>
<script>{SCRIPT}</script></body></html>"""


def main() -> None:
    _, glossary = guide_parts(BASE / RUN)
    for slot in (1, 2):
        target = PACK / f"reviewer_{slot}_form.html"
        if target.exists():
            raise SystemExit(f"{target.name} already exists; this script never overwrites it.")
        rows = read_csv(PACK / f"reviewer_{slot}_relevance.csv")
        target.write_text(page(slot, rows, glossary), encoding="utf-8")
        print(f"Give reviewer {slot} only this file: {target.relative_to(ROOT).as_posix()} ({len(rows)} ratings)")


if __name__ == "__main__":
    main()
