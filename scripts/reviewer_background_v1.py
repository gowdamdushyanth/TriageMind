"""A short background questionnaire for the reviewers (23 Dec 2026; asked by the project guide, point 26).

The report can say only what the team was told: the reviewers are interns and a security analyst, chosen by a mutual contact,
with no formal selection criteria. This questionnaire asks the reviewers themselves, so the report can give their background in
their own answers. It asks no name, e-mail or employer. Each reviewer gives the same reviewer ID as on their rating forms.

build    writes data/human_study_v1/reviewer_background/reviewer_background_form.html: one page that works offline, with no AI and
         no network access. "Save my answers" downloads a CSV that also records when the page was opened and when it was saved.
receive  python scripts/reviewer_background_v1.py receive <file>: checks a returned CSV (header, one reviewer ID, consent given,
         every required answer from the allowed choices) and copies it unchanged to returned/ under its reviewer ID. A faulty
         file is refused and nothing is copied.
summary  counts per answer over all returned files -> results/reviewer_background_v1/summary.json. Free-text answers are
         listed as written; nothing is scored.

Usage: python scripts/reviewer_background_v1.py build | receive <file> | summary
"""

from __future__ import annotations

import csv
import html
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data/human_study_v1/reviewer_background"
FORM = FOLDER / "reviewer_background_form.html"
RETURNED = FOLDER / "returned"
OUT = ROOT / "results/reviewer_background_v1"
FORMS = ["severity, first round (300 alerts)", "severity, later round (150 alerts)", "severity, third round (80 alerts)",
         "severity, fourth round (80 alerts)", "ATT&CK relevance", "grounding of statements", "usefulness of explanations",
         "timed workload study", "a third-person (adjudication) form"]
QUESTIONS = [  # (field, question, kind, choices, required)
    ("reviewer_id", "Your reviewer ID: the same ID you wrote on your rating forms.", "text", None, True),
    ("role", "Your current role.", "choice", ["SOC or security analyst", "security engineer", "incident responder",
                                               "intern in security", "student", "other"], True),
    ("role_other", "If 'other': your role in a few words.", "text", None, False),
    ("years", "Years of work in security operations or incident response.", "choice",
     ["none", "less than 1", "1 to 2", "3 to 5", "more than 5"], True),
    ("alert_triage", "Have you triaged IDS, IPS or SIEM alerts as part of your work?", "choice",
     ["never", "a few times", "regularly"], True),
    ("attack_familiarity", "How well do you know MITRE ATT&CK?", "choice",
     ["not at all", "I have read about it", "I use it in my work"], True),
    ("flow_familiarity", "How well do you know network flow records (NetFlow, Zeek, UNSW-NB15-style fields)?", "choice",
     ["not at all", "somewhat", "well"], True),
    ("training", "Security training or certificates, if any (for example a course or a certificate name). Optional.", "text", None, False),
    ("forms_filled", "Which TriageMind forms did you fill? Tick all that apply.", "multi", FORMS, True),
    ("ai_or_search_used", "Did you use an AI tool or a web search to decide any rating?", "choice", ["no", "yes"], True),
    ("ai_or_search_detail", "If yes: what, and for which form.", "text", None, False),
    ("discussed", "Did you discuss your ratings with another reviewer before you sent your form?", "choice", ["no", "yes"], True),
    ("discussed_detail", "If yes: what was discussed.", "text", None, False),
    ("time_per_form", "Roughly how long did one form take you? Optional.", "text", None, False),
    ("consent", "I agree that these answers, without my name, are reported in the project report.", "choice", ["I agree"], True),
]
HEADER = [q[0] for q in QUESTIONS] + ["form_opened_utc", "saved_utc"]


def build() -> None:
    if FORM.exists():
        raise SystemExit(f"Already built: {FORM}")
    parts = []
    for i, (field, question, kind, choices, required) in enumerate(QUESTIONS, start=1):
        star = ' <span class="req">(required)</span>' if required else ""
        block = f'<div class="q" data-field="{field}" data-kind="{kind}" data-required="{int(required)}"><p><b>{i}.</b> {html.escape(question)}{star}</p>'
        if kind == "text":
            block += f'<input type="text" name="{field}" maxlength="300">'
        else:
            kind_attr = "checkbox" if kind == "multi" else "radio"
            block += "".join(f'<label><input type="{kind_attr}" name="{field}" value="{html.escape(c)}"> {html.escape(c)}</label>' for c in choices)
        parts.append(block + "</div>")
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>TriageMind reviewer background</title>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<style>body{{font-family:Georgia,serif;max-width:46rem;margin:2rem auto;padding:0 1rem;line-height:1.5;color:#1d2433}}
.q{{border:1px solid #ccd3df;border-radius:8px;padding:.6rem 1rem;margin:.8rem 0}} label{{display:block;margin:.15rem 0}}
input[type=text]{{width:100%;padding:.35rem;font:inherit}} .req{{color:#a33;font-size:.9em}} button{{font:inherit;padding:.5rem 1.2rem}}
#msg{{margin-top:1rem;font-weight:bold}}</style></head><body>
<h1>TriageMind: a few questions about you</h1>
<p>Thank you for rating alerts for this student project. These questions help us describe the reviewers in our report.
We do not ask your name, e-mail address or employer. Please answer alone, then click <b>Save my answers</b> and send the
downloaded file back the same way you sent your rating forms. It takes about three minutes. This page works offline and
sends nothing anywhere.</p>
{''.join(parts)}
<button id="save" type="button">Save my answers</button><div id="msg"></div>
<script>
const HEADER = {json.dumps(HEADER)};
const OPENED = new Date().toISOString();
function value(q) {{
  const kind = q.dataset.kind, field = q.dataset.field;
  if (kind === "text") return q.querySelector("input").value.trim();
  return Array.from(q.querySelectorAll("input:checked")).map(i => i.value).join("; ");
}}
function cell(v) {{ return '"' + String(v).replace(/"/g, '""').replace(/[\\r\\n]+/g, " ") + '"'; }}
document.getElementById("save").addEventListener("click", () => {{
  const row = {{}}, missing = [];
  document.querySelectorAll(".q").forEach(q => {{
    row[q.dataset.field] = value(q);
    if (q.dataset.required === "1" && !row[q.dataset.field]) missing.push(q.querySelector("b").textContent);
  }});
  const msg = document.getElementById("msg");
  if (missing.length) {{ msg.textContent = "Please answer question(s) " + missing.join(" ") + " first."; return; }}
  row.form_opened_utc = OPENED; row.saved_utc = new Date().toISOString();
  const text = HEADER.join(",") + "\\r\\n" + HEADER.map(h => cell(row[h] || "")).join(",") + "\\r\\n";
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([text], {{type: "text/csv"}}));
  link.download = "reviewer_background_" + row.reviewer_id.replace(/[^A-Za-z0-9_-]/g, "_") + ".csv";
  link.click();
  msg.textContent = "Saved. Please send the downloaded file back. Thank you!";
}});
</script></body></html>"""
    FOLDER.mkdir(parents=True, exist_ok=True)
    FORM.write_text(page, encoding="utf-8")
    (FOLDER / "COORDINATOR_README.md").write_text(
        "# Reviewer background questionnaire\n\n"
        "1. Send `reviewer_background_form.html` to each reviewer, through the same contact as their rating forms.\n"
        "2. Each reviewer answers alone and sends back one CSV. Do not open or edit it in Excel.\n"
        "3. Check and place each file: `python scripts/reviewer_background_v1.py receive <file>`. A faulty file is refused.\n"
        "4. When all are back: `python scripts/reviewer_background_v1.py summary` -> `results/reviewer_background_v1/summary.json`.\n\n"
        "The form asks no name, e-mail or employer. Keep the returned files as received.\n", encoding="utf-8")
    print(f"Wrote {FORM}")


def problems(rows: list[dict]) -> list[str]:
    if len(rows) != 1:
        return [f"expected one answer row, found {len(rows)}"]
    row, found = rows[0], []
    for field, _, kind, choices, required in QUESTIONS:
        answer = (row.get(field) or "").strip()
        if required and not answer:
            found.append(f"{field}: no answer")
        if answer and choices:
            given = [a.strip() for a in answer.split(";")] if kind == "multi" else [answer]
            found += [f"{field}: {a!r} is not one of the choices" for a in given if a not in choices]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", (row.get("reviewer_id") or "").strip()):
        found.append("reviewer_id: use 1 to 40 letters, digits, '_' or '-'")
    for stamp in ("form_opened_utc", "saved_utc"):
        try:
            datetime.fromisoformat((row.get(stamp) or "").replace("Z", "+00:00"))
        except ValueError:
            found.append(f"{stamp}: not a time")
    return found


def receive(path: Path) -> None:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != HEADER:
            raise SystemExit("Refused: the header is not the form's header (was the file edited?)")
        rows = list(reader)
    found = problems(rows)
    if found:
        raise SystemExit("Refused: " + "; ".join(found))
    target = RETURNED / f"reviewer_background_{rows[0]['reviewer_id'].strip()}.csv"
    if target.exists():
        raise SystemExit(f"Refused: {target.name} was already received")
    RETURNED.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
    print(f"Accepted and copied unchanged to {target}")


def summary() -> dict:
    files = sorted(RETURNED.glob("reviewer_background_*.csv"))
    if not files:
        raise SystemExit("No returned file yet.")
    rows = []
    for path in files:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            rows += list(csv.DictReader(stream))
    counts = {}
    for field, _, kind, choices, _ in QUESTIONS:
        if choices and field not in ("consent",):
            counts[field] = {c: sum(c in [a.strip() for a in (r.get(field) or "").split(";")] for r in rows) for c in choices}
    result = {"experiment": "reviewer_background_v1", "created_local": datetime.now().isoformat(timespec="seconds"),
              "reviewers": len(rows), "counts": counts,
              "free_text": {f: [r[f] for r in rows if (r.get(f) or "").strip()] for f, _, k, _, _ in QUESTIONS if k == "text" and f != "reviewer_id"},
              "files": [p.name for p in files]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "build":
        build()
    elif len(sys.argv) == 3 and sys.argv[1] == "receive":
        receive(Path(sys.argv[2]))
    elif len(sys.argv) == 2 and sys.argv[1] == "summary":
        summary()
    else:
        raise SystemExit(__doc__)
