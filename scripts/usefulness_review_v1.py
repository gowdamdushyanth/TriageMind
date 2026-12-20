"""Are Gemini's explanations relevant and useful? A short review by two people (synopsis objective 2). 20 Dec 2026.

The grounding review asked whether each statement is supported. It did not ask whether an answer helps an analyst.

Plan, fixed before anyone rates:
- 30 of the 60 flows with saved answers, drawn at random within each attack type (seed 20261220). Both answers of a flow
  are rated, the one written with ATT&CK evidence (RAG) and the one written without it: 60 answers. No new Gemini run.
- Two people rate every answer alone, from 1 (poor) to 5 (very good), on
    relevance   Is it about this connection, and not general advice that fits any alert?
    usefulness  Does it help an analyst decide what to do next?
- The page never says how an answer was written. Candidate numbers are removed from the text, and the answer's list of
  limits is left out, because 13 of the RAG lists mention "retrieved candidates".
- Result: mean of the two raters per answer; difference RAG minus no RAG over the 30 flows with a 95% interval (10,000
  bootstrap samples of flows) and a Wilcoxon signed-rank test; agreement as quadratic weighted kappa.

  python scripts/usefulness_review_v1.py                               build the two pages (never overwrites)
  python scripts/usefulness_review_v1.py --receive FILE --reviewer 1   check a returned file and put it in place
  python scripts/usefulness_review_v1.py --score                       after both are in

Nothing is ever filled in by this script.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from build_grounding_forms_v1 import STYLE, guide_parts  # noqa: E402
from src.evaluation.agreement import cohen_kappa  # noqa: E402
from src.evaluation.flow_studies import read_csv  # noqa: E402

RUN = ROOT / "results/generation_evaluation_v1/gemini_20261213_102830"
GUIDE = ROOT / "data/human_study_v1/grounding/gemini_20261213_102830"
FOLDER = ROOT / "data/human_study_v1/usefulness"
OUT = ROOT / "results/human_study_v1/usefulness"
SEED, FLOWS = 20261220, 30
QUESTIONS = ("relevance", "usefulness")
FIELDS = ("item_id", "reviewer_id", *QUESTIONS, "comment")
SECTIONS = (("summary_claims", "Summary"), ("observed_facts", "What was observed"), ("hypotheses", "What it could mean"),
            ("mitre_mappings", "Possible ATT&CK techniques"), ("recommended_actions", "Recommended steps"))


def plain(text: str) -> str:
    """Without reference numbers, which would show how the answer was written."""
    text = re.sub(r"\s*[\[(](?:(?:ATTACK-CAND|LOG-L)-?\d+[,;\s]*)+[\])]", "", text)
    return re.sub(r"\s+", " ", re.sub(r"\b(?:ATTACK-CAND|LOG-L)-?\d+\b", "", text)).strip()


def answer_text(response: str) -> dict[str, list[str]]:
    parsed = json.loads(response.strip().removeprefix("```json").removesuffix("```"))
    shown = {}
    for key, label in SECTIONS:
        lines = []
        for item in parsed.get(key) or []:
            if key == "mitre_mappings":
                lines.append(f"{item.get('technique_id')} {item.get('technique_name')}")
            else:
                lines.append(plain(item.get("text", "")) + (f" (Uncertain because: {plain(item['uncertainty'])})" if item.get("uncertainty") else ""))
        shown[label] = [line for line in lines if line]
    return shown


def choose_flows(types: dict[str, str], count: int, seed: int) -> list[str]:
    """Equal shares per attack type as far as possible, at random within a type."""
    rng, groups = random.Random(seed), {}
    for flow, kind in sorted(types.items()):
        groups.setdefault(kind, []).append(flow)
    for flows in groups.values():
        rng.shuffle(flows)
    chosen = []
    while len(chosen) < count:
        for kind in sorted(groups):
            if groups[kind] and len(chosen) < count:
                chosen.append(groups[kind].pop())
    return chosen


def build_items() -> tuple[list[dict], list[dict]]:
    """(what the pages show, the private key)"""
    runs = {}
    for condition in ("rag", "llm_only"):
        with (RUN / f"generations_{condition}.jsonl").open(encoding="utf-8") as stream:
            runs[condition] = {row["flow_id"]: row for row in map(json.loads, stream)}
    chosen = choose_flows({flow: row["attack_category"]["predicted"] for flow, row in runs["rag"].items()}, FLOWS, SEED)
    pairs = [(flow, condition) for flow in chosen for condition in runs]
    random.Random(SEED + 1).shuffle(pairs)
    items, key = [], []
    for number, (flow, condition) in enumerate(pairs, 1):
        row = runs[condition][flow]
        items.append({"item_id": f"USE-{number:03d}", "card": [line["text"] for line in row["evidence"]["flow_evidence_card"]],
                      "answer": answer_text(row["generation"]["response_text"])})
        key.append({"item_id": items[-1]["item_id"], "flow_id": flow, "condition": condition})
    return items, key


SCRIPT = r"""
(function () {
  'use strict';
  var state = { id: '', at: 0, answers: {} }, $ = function (i) { return document.getElementById(i); };
  function one(i) { var id = ITEMS[i].item_id; return state.answers[id] || (state.answers[id] = { relevance: '', usefulness: '', comment: '' }); }
  function done(a) { return a && a.relevance && a.usefulness; }
  function save() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) { $('msg').textContent = 'This browser cannot save. Download a backup often.'; } }
  function add(parent, tag, text, cls) { var e = document.createElement(tag); if (text) e.textContent = text; if (cls) e.className = cls; parent.appendChild(e); return e; }
  function progress() { var n = ITEMS.filter(function (x) { return done(state.answers[x.item_id]); }).length; $('progress').textContent = n + ' of ' + ITEMS.length + ' answered'; $('fill').style.width = (100 * n / ITEMS.length) + '%'; return n; }
  function buttons(name) {
    var box = $(name), a = one(state.at); box.textContent = '';
    [1, 2, 3, 4, 5].forEach(function (v) {
      var b = add(box, 'button', String(v), a[name] === String(v) ? 'on' : ''); b.type = 'button'; b.setAttribute('aria-pressed', a[name] === String(v));
      b.onclick = function () { a[name] = String(v); save(); buttons(name); progress(); };
    });
  }
  function show() {
    var x = ITEMS[state.at], box = $('answer'), card = $('card'); $('kind').textContent = 'Answer ' + (state.at + 1) + ' of ' + ITEMS.length + '  (' + x.item_id + ')';
    box.textContent = ''; card.textContent = '';
    Object.keys(x.answer).forEach(function (title) { add(box, 'h3', title); var list = add(box, 'ul'); (x.answer[title].length ? x.answer[title] : ['Nothing given.']).forEach(function (t) { add(list, 'li', t); }); });
    x.card.forEach(function (line) { var row = add(card, 'tr'), name = line.split(':')[0]; add(row, 'td', line, 'v'); add(row, 'td', GLOSSARY[name] || '', 'm'); });
    QUESTIONS.forEach(buttons); $('comment').value = one(state.at).comment; progress(); window.scrollTo(0, 0);
  }
  function go(i) { state.at = Math.max(0, Math.min(ITEMS.length - 1, i)); save(); show(); }
  function quote(v) { return '"' + String(v || '').replace(/[\r\n]+/g, ' ').replace(/"/g, '""') + '"'; }
  function csv() { return [FIELDS.join(',')].concat(ITEMS.map(function (x, i) { var a = one(i); return [x.item_id, state.id, a.relevance, a.usefulness, a.comment].map(quote).join(','); })).join('\r\n') + '\r\n'; }
  $('back').onclick = function () { go(state.at - 1); }; $('next').onclick = function () { go(state.at + 1); };
  $('open').onclick = function () { for (var k = 0; k < ITEMS.length; k++) { var i = (state.at + k) % ITEMS.length; if (!done(state.answers[ITEMS[i].item_id])) { go(i); return; } } $('msg').textContent = 'Every answer is rated. Download your ratings.'; };
  $('download').onclick = function () {
    if (!state.id) { alert('Please type your name or ID at the top first.'); $('rid').focus(); return; }
    var left = ITEMS.length - progress(), link = document.createElement('a'); link.href = URL.createObjectURL(new Blob([csv()], { type: 'text/csv;charset=utf-8' }));
    link.download = FILENAME; document.body.appendChild(link); link.click(); link.remove();
    $('msg').textContent = left ? 'Backup saved. ' + left + ' answers still need both ratings.' : 'Finished. Send ' + FILENAME + ' to the coordinator.';
  };
  try { var old = JSON.parse(localStorage.getItem(KEY)); if (old && old.answers) state = old; } catch (e) { /* first visit */ }
  $('rid').value = state.id; $('rid').oninput = function () { state.id = $('rid').value.trim(); save(); };
  $('comment').oninput = function () { one(state.at).comment = $('comment').value; save(); };
  show();
})();
"""


def page(items: list[dict], slot: int, glossary: dict[str, str]) -> str:
    embed = lambda value: json.dumps(value, ensure_ascii=False).replace("</", "<\\/")  # noqa: E731
    title = f"Usefulness review: reviewer {slot}"
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{html.escape(title)}</title><style>{STYLE} h3{{margin:14px 0 2px;font-size:16px}} ul{{margin:4px 0 0;padding-left:22px}}</style></head><body>
<header><strong>{html.escape(title)}</strong><label>Your ID <input type="text" id="rid" autocomplete="off"></label>
<span id="progress"></span><button id="open" type="button">Next unanswered</button>
<button id="download" type="button">Download my ratings</button><span id="msg" role="status"></span>
<div id="bar"><div id="fill"></div></div></header><main>
<details class="card" open><summary>Read this first</summary>
<p>An AI model explained a network alert to a security analyst. Rate each explanation twice, from 1 to 5.</p>
<ul><li><b>Relevance.</b> 1 = general text that would fit any alert. 3 = partly about this connection. 5 = clearly about this connection and its values.</li>
<li><b>Usefulness.</b> 1 = does not help to decide what to do next. 3 = helps a little. 5 = a clear and sensible next step that follows from what was seen.</li>
<li>Judge the content, not the length or the language. The values of the connection are at the bottom of each page.</li>
<li>Some explanations belong to the same connection. Rate each one for itself.</li>
<li>Work alone, and do not use ChatGPT, Gemini or any other AI tool.</li>
<li>Ratings are saved in this browser. Download them when you finish and send the file to the coordinator.</li></ul></details>
<section class="card"><div class="kind" id="kind"></div><div id="answer"></div></section>
<section class="card"><b>Relevance: is it about this connection?</b><div class="answers" id="relevance"></div>
<b>Usefulness: does it help to decide the next step?</b><div class="answers" id="usefulness"></div>
<label>Comment (optional)<input id="comment" type="text"></label>
<div class="nav"><button id="back" type="button">Back</button><button id="next" type="button">Next</button></div></section>
<details class="card"><summary>Values of this connection</summary><table><tbody id="card"></tbody></table></details></main>
<script>var ITEMS={embed(items)},GLOSSARY={embed(glossary)},FIELDS={embed(FIELDS)},QUESTIONS={embed(QUESTIONS)},FILENAME="usefulness_reviewer_{slot}.csv",KEY="triagemind-usefulness-{slot}";</script>
<script>{SCRIPT}</script></body></html>"""


def problems_in(returned: list[dict], item_ids: list[str], other_id: str) -> list[str]:
    if sorted(row.get("item_id", "") for row in returned) != sorted(item_ids):
        return ["the file does not hold exactly the form's answers"]
    ids = {(row.get("reviewer_id") or "").strip() for row in returned}
    found = [] if len(ids) == 1 and "" not in ids else ["the reviewer ID must be filled in and the same on every row"]
    if other_id and {i.lower() for i in ids} == {other_id.lower()}:
        found.append("this reviewer ID was already used by the other reviewer")
    missing = sum((row.get(q) or "") not in {"1", "2", "3", "4", "5"} for row in returned for q in QUESTIONS)
    return found + ([f"{missing} ratings are missing or not 1 to 5"] if missing else [])


def score(first: list[dict], second: list[dict], key: list[dict]) -> dict:
    ratings = [{row["item_id"]: row for row in rows} for rows in (first, second)]
    rng, result = np.random.default_rng(SEED), {}
    for question in QUESTIONS:
        mean = {}
        for row in key:
            mean.setdefault(row["flow_id"], {})[row["condition"]] = np.mean([int(r[row["item_id"]][question]) for r in ratings])
        rag, plain_llm = (np.array([m[c] for m in mean.values()]) for c in ("rag", "llm_only"))
        gap = rag - plain_llm
        samples = gap[rng.integers(0, len(gap), (10_000, len(gap)))].mean(axis=1)
        pair = [[r[row["item_id"]][question] for row in key] for r in ratings]
        result[question] = {"rag": float(rag.mean()), "llm_only": float(plain_llm.mean()), "difference": float(gap.mean()),
                            "ci95": [float(v) for v in np.quantile(samples, [.025, .975])],
                            "wilcoxon_p": float(wilcoxon(gap).pvalue) if gap.any() else 1.0,
                            "agreement_quadratic_kappa": cohen_kappa(*pair, labels=("1", "2", "3", "4", "5"), weights="quadratic")}
    return {"experiment": "usefulness_review_v1", "plan": __doc__, "flows": len(key) // 2, "answers": len(key), "raters": 2, "results": result}


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--receive", type=Path)
    parser.add_argument("--reviewer", type=int, choices=(1, 2))
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    key_file, files = FOLDER / "PRIVATE_key.csv", {n: FOLDER / f"returned/usefulness_reviewer_{n}.csv" for n in (1, 2)}
    if args.receive:
        if not args.reviewer:
            parser.error("--receive needs --reviewer 1 or 2")
        target, other = files[args.reviewer], files[3 - args.reviewer]
        if target.exists():
            raise SystemExit(f"{target.name} is already there; nothing was changed.")
        found = problems_in(read_csv(args.receive), [r["item_id"] for r in read_csv(key_file)], read_csv(other)[0]["reviewer_id"] if other.exists() else "")
        if found:
            raise SystemExit("NOT ACCEPTED, nothing was changed:\n- " + "\n- ".join(found))
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(args.receive.read_bytes())
        print(f"ACCEPTED: {target.relative_to(ROOT).as_posix()}")
    elif args.score:
        if not all(f.exists() for f in files.values()):
            raise SystemExit("AWAITING_HUMAN_ANNOTATION: both files are needed.")
        if OUT.exists():
            raise SystemExit(f"Refusing to overwrite {OUT}")
        result = score(read_csv(files[1]), read_csv(files[2]), read_csv(key_file))
        OUT.mkdir(parents=True)
        (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result["results"], indent=1))
    else:
        if FOLDER.exists():
            raise SystemExit(f"{FOLDER.relative_to(ROOT)} already exists; this script never overwrites it.")
        items, key = build_items()
        glossary = guide_parts(GUIDE)[1]
        FOLDER.mkdir(parents=True)
        write_csv(key_file, key, ("item_id", "flow_id", "condition"))
        for slot in (1, 2):
            target = FOLDER / f"usefulness_reviewer_{slot}.html"
            target.write_text(page(items, slot, glossary), encoding="utf-8")
            print(f"Give reviewer {slot} only this file: {target.relative_to(ROOT).as_posix()} ({len(items)} answers)")


if __name__ == "__main__":
    main()
