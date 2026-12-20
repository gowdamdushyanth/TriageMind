"""Click-through HTML forms for the grounding review, and a checker for the returned files.

The Gemini run writes blank CSV forms (reviewer_1_claims.csv, reviewer_2_claims.csv). These pages show the same rows,
one statement at a time, with the same guide, and download a CSV with the same columns.

  python scripts/build_grounding_forms_v1.py                               build both reviewers' pages
  python scripts/build_grounding_forms_v1.py --receive FILE --reviewer 1   check a returned file and put it in place
  python scripts/build_grounding_forms_v1.py --adjudication                after both: page for the disagreements only
  python scripts/build_grounding_forms_v1.py --receive FILE --reviewer 3   check and place the adjudicator's file

The condition that wrote a statement is never in a page. The adjudication page does not show the two reviewers'
answers, so the third answer is independent. Nothing is ever filled in by this script.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.evaluation.flow_studies import read_csv  # noqa: E402
from src.evaluation.grounding_metrics import REVIEWER_FIELDS, YES_NO  # noqa: E402

RUN = "gemini_20261213_102830"
BASE = ROOT / "data/human_study_v1/grounding"
FIXED = REVIEWER_FIELDS[:6]  # the columns a reviewer must not change
ADJUDICATION_FIELDS = ("item_id", "final_judgement", "adjudicator_id", "comment")


# The guide explains these fields in pairs; the page shows one field per line, so each needs its own words.
PAIRED = {"spkts": "Packets sent by the source", "dpkts": "Packets sent back by the destination",
          "sbytes": "Bytes sent by the source", "dbytes": "Bytes sent back by the destination",
          "smean": "Average size of packets from the source (bytes)",
          "dmean": "Average size of packets from the destination (bytes)",
          "sloss": "Source packets retransmitted or dropped", "dloss": "Destination packets retransmitted or dropped",
          "sload": "Source sending speed (bits per second)", "dload": "Destination sending speed (bits per second)",
          "sinpkt": "Average time between source packets (milliseconds)",
          "dinpkt": "Average time between destination packets (milliseconds)",
          "sjit": "Source jitter (milliseconds)", "djit": "Destination jitter (milliseconds)",
          "synack": "TCP set-up time from SYN to SYN-ACK (seconds)", "ackdat": "TCP set-up time from SYN-ACK to ACK (seconds)",
          "swin": "Source TCP window value", "dwin": "Destination TCP window value",
          "stcpb": "Source TCP starting sequence number (random)", "dtcpb": "Destination TCP starting sequence number (random)",
          "sttl": "Source time-to-live value", "dttl": "Destination time-to-live value"}


def judgement_column(row: dict) -> str:
    return "recommendation_supported" if row["claim_type"] == "recommendation" else "supported_by_cited_evidence"


def guide_parts(folder: Path) -> tuple[str, dict[str, str]]:
    """The guide's rules for judging as HTML, and its glossary as field -> meaning."""
    from prepare_severity_review_pack_v2 import md_to_html

    text = (folder / "REVIEWER_GUIDE_GROUNDING.md").read_text(encoding="utf-8")
    start, end = text.index("## What a row shows"), text.index("## For the coordinator")
    glossary = {}
    section = text[text.index("## Glossary of flow fields"):end]
    single, repeated = section.split("Repetition counts.", 1)
    for block, prefix in ((single, ""), (repeated, "of the last 100 connections, how many ")):
        for names, meaning in re.findall(r"^\| ((?:`\w+`(?:, )?)+) \| (.+?) \|$", block, re.M):
            for name in re.findall(r"`(\w+)`", names):
                glossary[name] = prefix + meaning.replace("`", "")
    return md_to_html(text[start:end]), {**glossary, **PAIRED}


STYLE = """
*{box-sizing:border-box} body{margin:0;font:16px/1.5 system-ui,"Segoe UI",sans-serif;color:#1f2937;background:#f3f4f6}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #d1d5db;padding:10px 16px;display:flex;flex-wrap:wrap;gap:10px;align-items:center;z-index:1}
header input[type=text]{width:90px;padding:4px 6px} main{max-width:860px;margin:18px auto;padding:0 14px}
.card{background:#fff;border:1px solid #d1d5db;border-radius:8px;padding:18px 20px;margin-bottom:16px}
.kind{color:#4b5563;font-size:14px} .claim{font-size:20px;line-height:1.45;margin:8px 0 16px}
table{border-collapse:collapse;width:100%;font-size:14px} td,th{border:1px solid #e5e7eb;padding:6px 8px;text-align:left;vertical-align:top}
td.v{font-family:ui-monospace,Consolas,monospace;font-size:15px} td.m{color:#4b5563}
.answers{display:flex;gap:12px;margin:18px 0 10px} .answers button{flex:1;padding:14px;font-size:18px}
button{cursor:pointer;border:1px solid #9ca3af;background:#fff;border-radius:6px;padding:6px 12px;font:inherit}
button:focus-visible,input:focus-visible{outline:3px solid #2563eb;outline-offset:1px}
button.on{background:#1d4ed8;color:#fff;border-color:#1d4ed8} #comment{width:100%;padding:8px;font:inherit}
.nav{display:flex;justify-content:space-between;gap:10px;margin-top:12px} #bar{height:6px;background:#e5e7eb;width:100%}
#fill{height:6px;background:#1d4ed8;width:0} summary{cursor:pointer;font-weight:600} #msg{color:#92400e} .label{border:1px solid #9ca3af;border-radius:6px;padding:6px 12px;cursor:pointer}
"""

SCRIPT = r"""
(function () {
  'use strict';
  var QUESTION = {
    summary_claims: ['Statement', 'Is everything in this statement supported by the cited lines?'],
    observed_facts: ['Statement', 'Is everything in this statement supported by the cited lines?'],
    hypotheses: ['Possible explanation', 'Is it worded as a possibility, and do the cited lines give a real reason to consider it?'],
    recommendation: ['Recommended action', 'Given only the cited lines, would a careful analyst take this step now?']
  };
  var selfTest = location.hash === '#selftest';
  var state = { id: '', at: 0, answers: {} }, $ = function (i) { return document.getElementById(i); };
  function answer(i) { return state.answers[ITEMS[i].item_id] || { v: '', c: '' }; }
  function save() { if (selfTest) return; try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) { $('msg').textContent = 'This browser cannot save. Download a backup often.'; } }
  function count() { return ITEMS.filter(function (x) { var a = state.answers[x.item_id]; return a && (a.v === 'yes' || a.v === 'no'); }).length; }
  function cell(tag, text, cls) { var e = document.createElement(tag); e.textContent = text; if (cls) e.className = cls; return e; }
  function show() {
    var x = ITEMS[state.at], a = answer(state.at), q = QUESTION[x.claim_type], body = $('evidence');
    $('kind').textContent = q[0] + ' ' + (state.at + 1) + ' of ' + ITEMS.length + '  (' + x.item_id + ')';
    $('claim').textContent = x.claim_text; $('question').textContent = q[1]; body.textContent = '';
    x.cited_evidence_text.split(' || ').forEach(function (line) {
      var cut = line.indexOf(': '), text = line.slice(cut + 2), name = text.split(':')[0], row = document.createElement('tr');
      row.appendChild(cell('td', text, 'v'));
      row.appendChild(cell('td', line.slice(0, 6) === 'ATTACK' ? 'ATT&CK technique suggested by a search step (not proof)' :
        name === 'Predicted attack category' || name === 'Attack probability' ? 'A prediction by the classifier, not an observation' : (GLOSSARY[name] || ''), 'm'));
      body.appendChild(row);
    });
    $('yes').className = a.v === 'yes' ? 'on' : ''; $('no').className = a.v === 'no' ? 'on' : '';
    $('yes').setAttribute('aria-pressed', a.v === 'yes'); $('no').setAttribute('aria-pressed', a.v === 'no');
    $('comment').value = a.c; progress();
  }
  function progress() { var n = count(); $('progress').textContent = n + ' of ' + ITEMS.length + ' answered'; $('fill').style.width = (100 * n / ITEMS.length) + '%'; return n; }
  function go(i) { state.at = Math.max(0, Math.min(ITEMS.length - 1, i)); save(); show(); }
  function choose(v) { state.answers[ITEMS[state.at].item_id] = { v: v, c: $('comment').value }; save(); if (state.at < ITEMS.length - 1) go(state.at + 1); else show(); }
  function nextOpen() { for (var k = 0; k < ITEMS.length; k++) { var i = (state.at + k) % ITEMS.length; if (!answer(i).v) { go(i); return; } } $('msg').textContent = 'Every statement is answered. Download your answers.'; }
  function quote(v) { return '"' + String(v == null ? '' : v).replace(/\r?\n|\r/g, ' ').replace(/"/g, '""') + '"'; }
  function csv() {
    var lines = [HEADER.join(',')];
    ITEMS.forEach(function (x) {
      var a = state.answers[x.item_id] || { v: '', c: '' }, r = Object.assign({}, x, { reviewer_id: state.id, adjudicator_id: state.id, comment: a.c, final_judgement: a.v });
      r[x.claim_type === 'recommendation' ? 'recommendation_supported' : 'supported_by_cited_evidence'] = a.v;
      lines.push(HEADER.map(function (h) { return quote(r[h]); }).join(','));
    });
    return lines.join('\r\n') + '\r\n';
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
    if (at.item_id === undefined) return -1;
    ITEMS.forEach(function (x) { known[x.item_id] = true; });
    var get = function (r, h) { return at[h] === undefined ? '' : (r[at[h]] || ''); };
    rows.slice(1).forEach(function (r) {
      var v = get(r, 'final_judgement') || get(r, 'supported_by_cited_evidence') || get(r, 'recommendation_supported');
      if (known[r[at.item_id]] && (v === 'yes' || v === 'no')) { state.answers[r[at.item_id]] = { v: v, c: get(r, 'comment') }; n++; }
      state.id = state.id || get(r, 'reviewer_id') || get(r, 'adjudicator_id');
    });
    return n;
  }
  function download() {
    if (!state.id) { alert('Please type your reviewer ID at the top first.'); $('rid').focus(); return; }
    var left = ITEMS.length - count(), link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([csv()], { type: 'text/csv;charset=utf-8' })); link.download = FILENAME;
    document.body.appendChild(link); link.click(); setTimeout(function () { URL.revokeObjectURL(link.href); link.remove(); }, 1500);
    $('msg').textContent = left ? 'Backup saved. ' + left + ' statements still need an answer.' : 'Finished. Send ' + FILENAME + ' to the coordinator.';
  }
  if (!selfTest) { try { var old = JSON.parse(localStorage.getItem(KEY)); if (old && old.answers) state = old; } catch (e) { /* first visit */ } }
  $('yes').onclick = function () { choose('yes'); }; $('no').onclick = function () { choose('no'); };
  $('back').onclick = function () { go(state.at - 1); }; $('next').onclick = function () { go(state.at + 1); };
  $('open').onclick = nextOpen; $('download').onclick = download; $('rid').value = state.id;
  $('rid').oninput = function () { state.id = $('rid').value.trim(); save(); };
  $('comment').oninput = function () { state.answers[ITEMS[state.at].item_id] = { v: answer(state.at).v, c: $('comment').value }; save(); };
  $('file').onchange = function () {
    var f = $('file').files[0], reader = new FileReader(); if (!f) return;
    reader.onload = function () { var n = load(String(reader.result)); $('msg').textContent = n < 0 ? 'That is not an answers file.' : 'Loaded ' + n + ' answers.'; $('rid').value = state.id; save(); show(); };
    reader.readAsText(f); $('file').value = '';
  };
  document.addEventListener('keydown', function (e) {
    if (e.target.tagName === 'INPUT' || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === 'y' || e.key === 'Y') choose('yes'); else if (e.key === 'n' || e.key === 'N') choose('no');
    else if (e.key === 'ArrowLeft') go(state.at - 1); else if (e.key === 'ArrowRight') go(state.at + 1);
  });
  show();
  if (selfTest) {
    state.id = 'SELFTEST'; ITEMS.forEach(function (x, i) { state.answers[x.item_id] = { v: i % 2 ? 'yes' : 'no', c: i ? '' : 'a "quoted", comma' }; });
    var text = csv(), before = JSON.stringify(state.answers); state.answers = {}; var n = load(text);
    document.title = 'SELFTEST ' + (n === ITEMS.length && JSON.stringify(state.answers) === before ? 'PASS' : 'FAIL');
    var out = document.createElement('pre'); out.id = 'selftest'; out.textContent = document.title + '\n' + text; document.body.appendChild(out);
  }
})();
"""


def page(title: str, items: list[dict], header: tuple[str, ...], filename: str, storage_key: str, guide: str,
         glossary: dict[str, str], definitions: str) -> str:
    data = [{k: row[k] for k in FIXED} for row in items]
    embed = lambda value: json.dumps(value, ensure_ascii=False).replace("</", "<\\/")  # noqa: E731
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{html.escape(title)}</title><style>{STYLE}</style></head><body>
<header><strong>{html.escape(title)}</strong><label>Your ID <input type="text" id="rid" autocomplete="off"></label>
<span id="progress"></span><button id="open" type="button">Next unanswered</button>
<button id="download" type="button">Download my answers</button>
<label class="label">Load answers <input id="file" type="file" accept=".csv" hidden></label><span id="msg" role="status"></span>
<div id="bar"><div id="fill"></div></div></header><main>
<details class="card" open><summary>Read this first</summary>
<p>An AI model looked at one network connection and wrote statements about it. For each statement, decide whether the
<b>cited lines shown under it</b> support it. One wrong or unsupported detail makes the answer <b>No</b>.</p>
<ul><li>Work alone. Do not discuss statements with the other reviewer, and do not use ChatGPT, Gemini or any other AI tool.</li>
<li>Press <b>Y</b> or <b>N</b>, or click. The page then moves to the next statement. The arrow keys go back and forward.</li>
<li>Answers are saved in this browser. Download a backup after every sitting, and send the last one to the coordinator.</li>
<li>A comment is optional. If you answer No, a few words saying why help.</li></ul></details>
<section class="card"><div class="kind" id="kind"></div><div class="claim" id="claim"></div>
<table><thead><tr><th>Cited line</th><th>What it means</th></tr></thead><tbody id="evidence"></tbody></table>
<p id="question" style="margin:16px 0 0;font-weight:600"></p>
<div class="answers"><button id="yes" type="button">Yes (Y)</button><button id="no" type="button">No (N)</button></div>
<label>Comment (optional)<input id="comment" type="text"></label>
<div class="nav"><button id="back" type="button">Back</button><button id="next" type="button">Skip / next</button></div></section>
<details class="card"><summary>Full guide: how to decide, with examples</summary>{guide}</details>
<details class="card"><summary>ATT&amp;CK technique definitions</summary>{definitions}</details></main>
<script>var ITEMS={embed(data)},GLOSSARY={embed(glossary)},HEADER={embed(list(header))},FILENAME={embed(filename)},KEY={embed(storage_key)};</script>
<script>{SCRIPT}</script></body></html>"""


def write_page(folder: Path, name: str, **content) -> None:
    from prepare_severity_review_pack_v2 import md_to_html

    guide, glossary = guide_parts(folder)
    target = folder / "forms" / name
    if target.exists():
        raise SystemExit(f"{target.relative_to(ROOT)} already exists; this script never overwrites it.")
    target.parent.mkdir(exist_ok=True)
    definitions = md_to_html((folder / "TECHNIQUE_DEFINITIONS.md").read_text(encoding="utf-8"))
    target.write_text(page(guide=guide, glossary=glossary, definitions=definitions, **content), encoding="utf-8")
    print(f"Give the reviewer only this file: {target.relative_to(ROOT).as_posix()} ({len(content['items'])} statements)")


def disagreements(folder: Path) -> list[dict]:
    forms = [read_csv(folder / f"reviewer_{n}_claims.csv") for n in (1, 2)]
    for n, rows in enumerate(forms, 1):
        if any(row[judgement_column(row)].strip().lower() not in YES_NO for row in rows):
            raise SystemExit(f"Reviewer {n}'s form is not complete yet.")
    second = {row["item_id"]: row for row in forms[1]}
    answer = lambda row: row[judgement_column(row)].strip().lower()  # noqa: E731
    return [row for row in forms[0] if answer(row) != answer(second[row["item_id"]])]


def problems_in(returned: list[dict], expected: list[dict], slot: int, other_ids: set[str]) -> list[str]:
    """Everything that stops a returned file from being used; empty when it is complete and untouched."""
    found = []
    by_id = {row.get("item_id", ""): row for row in returned}
    if len(by_id) != len(returned) or set(by_id) != {row["item_id"] for row in expected}:
        return ["the file does not hold exactly the form's statements"]
    id_column = "adjudicator_id" if slot == 3 else "reviewer_id"
    ids = {(row.get(id_column) or "").strip() for row in returned}
    if len(ids) != 1 or "" in ids:
        found.append("the reviewer ID must be filled in and the same on every row")
    elif {i.lower() for i in ids} & {i.lower() for i in other_ids}:
        found.append("this reviewer ID was already used by another reviewer")
    unanswered = changed = misplaced = 0
    for row in expected:
        given = by_id[row["item_id"]]
        if slot == 3:
            unanswered += (given.get("final_judgement") or "").strip().lower() not in YES_NO
            continue
        column = judgement_column(row)
        unused = ({"recommendation_supported", "supported_by_cited_evidence"} - {column}).pop()
        unanswered += (given.get(column) or "").strip().lower() not in YES_NO
        misplaced += bool((given.get(unused) or "").strip())
        changed += any((given.get(name) or "") != row[name] for name in FIXED)
    for number, text in ((unanswered, "without a yes or no"), (misplaced, "answered in the wrong column"),
                         (changed, "with changed statement or evidence text")):
        if number:
            found.append(f"{number} rows {text}")
    return found


def receive(folder: Path, source: Path, slot: int) -> None:
    names = {1: "reviewer_1_claims.csv", 2: "reviewer_2_claims.csv", 3: "adjudication.csv"}
    target = folder / names[slot]
    current = read_csv(target)
    if any((row.get("reviewer_id") or row.get("adjudicator_id") or "").strip() for row in current):
        raise SystemExit(f"{target.name} is already filled in; nothing was changed.")
    expected = disagreements(folder) if slot == 3 else current
    others = {(row.get("reviewer_id") or "").strip() for n in (1, 2) if n != slot
              for row in read_csv(folder / names[n])} - {""}
    returned = read_csv(source)
    found = problems_in(returned, expected, slot, others)
    if found:
        raise SystemExit("NOT ACCEPTED, nothing was changed:\n- " + "\n- ".join(found))
    archive = folder / "returned" / names[slot]
    archive.parent.mkdir(exist_ok=True)
    if archive.exists():
        raise SystemExit(f"{archive.relative_to(ROOT)} already exists; nothing was changed.")
    archive.write_bytes(source.read_bytes())
    fields = ADJUDICATION_FIELDS if slot == 3 else REVIEWER_FIELDS
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(returned)
    print(f"ACCEPTED: {len(returned)} answers saved in {target.relative_to(ROOT).as_posix()}")
    print("When both reviewers are in, run: python scripts/evaluate_flow_human_study_v1.py grounding")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default=RUN)
    parser.add_argument("--adjudication", action="store_true")
    parser.add_argument("--receive", type=Path)
    parser.add_argument("--reviewer", type=int, choices=(1, 2, 3), help="3 = the adjudicator")
    args = parser.parse_args()
    folder = BASE / args.run
    if args.receive:
        if not args.reviewer:
            parser.error("--receive needs --reviewer 1, 2 or 3")
        receive(folder, args.receive, args.reviewer)
    elif args.adjudication:
        items = disagreements(folder)
        if not items:
            raise SystemExit("The reviewers agree on every statement; no adjudication is needed.")
        write_page(folder, "adjudicator_form.html", title="Grounding review: third reviewer", items=items,
                   header=ADJUDICATION_FIELDS, filename="grounding_adjudicator.csv",
                   storage_key=f"triagemind-grounding-{args.run}-3")
    else:
        for slot in (1, 2):
            write_page(folder, f"reviewer_{slot}_form.html", title=f"Grounding review: reviewer {slot}",
                       items=read_csv(folder / f"reviewer_{slot}_claims.csv"), header=REVIEWER_FIELDS,
                       filename=f"grounding_reviewer_{slot}.csv", storage_key=f"triagemind-grounding-{args.run}-{slot}")


if __name__ == "__main__":
    main()
