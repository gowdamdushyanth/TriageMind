"""Ten knowledge questions for the three reviewers (plan of 28 Dec 2026, before any answer; guide's point 26).

Why      The report can say who the reviewers are only in their own words (reviewer_background_v1). Studies that work with annotators often accept a person who
         answers at least 7 of 10 test questions correctly. The three reviewers were not tested before they rated.
Form     ten questions about network traffic, alerts and MITRE ATT&CK that have one well-known answer, four choices and "I do not know", in a fixed mixed order. About five
         minutes, offline. The right answers are not in the form. It also asks whether something was looked up.
Reading  fixed before: a reviewer "passes" with at least 7 right answers and nothing looked up. Every reviewer's number is reported, also a low one.
Use      none of the ratings is removed or weighted by the result. It only says how much the three people knew AFTER they had rated.
Limits   It comes after the ratings, so it is no selection of reviewers. Ten questions are few, and nobody watches the person who answers.

Usage: python scripts/reviewer_knowledge_v1.py build | receive <file> | summary
"""

from __future__ import annotations

import csv
import html
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER, OUT = ROOT / "data/human_study_v1/reviewer_knowledge", ROOT / "results/reviewer_knowledge_v1"
UNKNOWN, PASS = "I do not know", 7
QUESTIONS = [  # question, choices, position of the right one
    ("One computer sends a single small TCP packet (SYN) to hundreds of different ports of a server. What is this most likely?", ["A file download", "A port scan", "A video call", "A software update"], 1),
    ("What does a network flow record (such as NetFlow) normally NOT contain?", ["The number of packets", "The start time", "The text of the messages that were sent", "The number of bytes"], 2),
    ("An alarm goes off, but nothing harmful happened. What is this called?", ["A true positive", "A true negative", "A false negative", "A false positive"], 3),
    ("In MITRE ATT&CK, what does technique T1110 stand for?", ["Brute Force", "Phishing", "Data Encrypted for Impact", "Valid Accounts"], 0),
    ("In MITRE ATT&CK, to which tactic does Network Denial of Service (T1498) belong?", ["Discovery", "Persistence", "Impact", "Collection"], 2),
    ("A TCP connection ends with FIN packets from both sides. What does this mean?", ["The connection was closed in the normal way", "The server crashed", "The connection was never opened", "A firewall blocked it"], 0),
    ("Which service normally uses UDP port 53?", ["E-mail (SMTP)", "Web pages (HTTP)", "File transfer (FTP)", "Name lookup (DNS)"], 3),
    ("In MITRE ATT&CK, what does technique T1046, Network Service Discovery, describe?", ["Deleting log files", "Finding out which services run on other machines", "Sending stolen data out", "Changing passwords"], 1),
    ("An attacker sends small UDP requests with the victim's address as the sender. Many servers send large answers to the victim. What is this?",
     ["A man-in-the-middle attack", "SQL injection", "A reflection and amplification attack", "Password guessing"], 2),
    ("In MITRE ATT&CK, Exploit Public-Facing Application (T1190) is listed under which tactic?", ["Initial Access", "Exfiltration", "Lateral Movement", "Impact"], 0),
]
HEADER = ["reviewer_id", *[f"q{n}" for n in range(1, len(QUESTIONS) + 1)], "looked_up", "form_opened_utc", "saved_utc"]


def page() -> str:
    parts = []
    for n, (question, choices, _) in enumerate(QUESTIONS, 1):
        parts.append(f'<fieldset data-field="q{n}"><legend>{n}. {html.escape(question)}</legend>'
                     + "".join(f'<label><input type="radio" name="q{n}" value="{html.escape(c)}"> {html.escape(c)}</label>' for c in [*choices, UNKNOWN]) + "</fieldset>")
    parts.append('<fieldset data-field="looked_up"><legend>Did you look anything up, or ask a person or an AI tool, for these answers?</legend>'
                 + "".join(f'<label><input type="radio" name="looked_up" value="{c}"> {c}</label>' for c in ("no", "yes")) + "</fieldset>")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>TriageMind: ten questions</title>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<style>body{{font-family:Georgia,serif;max-width:46rem;margin:2rem auto;padding:0 1rem;line-height:1.5;color:#1d2433}}
fieldset{{border:1px solid #ccd3df;border-radius:8px;margin:.9rem 0;padding:.6rem 1rem}} legend{{font-weight:bold}} label{{display:block;margin:.2rem 0}}
input[type=text]{{padding:.35rem;font:inherit}} button{{font:inherit;padding:.5rem 1.2rem}} #msg{{margin-top:1rem;font-weight:bold}}</style></head><body>
<h1>TriageMind: ten short questions</h1>
<p>Thank you for rating alerts for this student project. These ten questions take about five minutes. They help us describe in our report how much the reviewers know about this field.
Please answer alone and from memory, without a search or an AI tool. "{UNKNOWN}" is a good answer when you are not sure. The page works offline and sends nothing anywhere.</p>
<p><label>Your usual reviewer ID (R1, R2 or R3): <input type="text" id="who" maxlength="40"></label></p>
{''.join(parts)}
<button id="save" type="button">Download my answers</button><div id="msg"></div><pre id="selftest" hidden></pre>
<script>
const HEADER = {json.dumps(HEADER)}, OPENED = new Date().toISOString(), TEST = location.hash === "#selftest";
const cell = v => '"' + String(v).replace(/"/g, '""') + '"';
function answers() {{
  const row = {{reviewer_id: document.getElementById("who").value.trim(), form_opened_utc: OPENED, saved_utc: new Date().toISOString()}};
  document.querySelectorAll("fieldset").forEach(f => {{ const c = f.querySelector("input:checked"); row[f.dataset.field] = c ? c.value : ""; }});
  return row;
}}
function save() {{
  const row = answers(), open = HEADER.filter(h => !row[h]), msg = document.getElementById("msg");
  if (open.length) {{ msg.textContent = "Still open: " + open.map(h => h === "reviewer_id" ? "your reviewer ID" : h === "looked_up" ? "the last question" : "question " + h.slice(1)).join(", "); return ""; }}
  const text = HEADER.join(",") + "\\r\\n" + HEADER.map(h => cell(row[h])).join(",") + "\\r\\n";
  if (!TEST) {{
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([text], {{type: "text/csv"}}));
    link.download = "reviewer_knowledge_" + row.reviewer_id.replace(/[^A-Za-z0-9_-]/g, "_") + ".csv";
    link.click();
  }}
  msg.textContent = "Saved. Please send the downloaded file back. Thank you!";
  return text;
}}
document.getElementById("save").addEventListener("click", save);
if (TEST) {{
  const out = document.getElementById("selftest"), before = save(); document.getElementById("who").value = "SELFTEST";
  document.querySelectorAll("fieldset").forEach(f => f.querySelector("input").click());
  out.hidden = false; out.textContent = (before ? "ACCEPTED AN EMPTY FORM\\n" : "") + save(); document.title = "SELFTEST DONE";
}}
</script></body></html>"""


def read(path: Path) -> dict:
    """The one row of a returned file, or ValueError."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    if reader.fieldnames != HEADER or len(rows) != 1:
        raise ValueError("this is not one filled form")
    row = {k: (v or "").strip() for k, v in rows[0].items()}
    if row["reviewer_id"].upper() not in {"R1", "R2", "R3"}:
        raise ValueError("the reviewer ID must be R1, R2 or R3")
    for n, (_, choices, _) in enumerate(QUESTIONS, 1):
        if row[f"q{n}"] not in [*choices, UNKNOWN]:
            raise ValueError(f"question {n}: not one of the choices")
    if row["looked_up"] not in ("no", "yes"):
        raise ValueError("the last question is open")
    seconds = (datetime.fromisoformat(row["saved_utc"].replace("Z", "+00:00")) - datetime.fromisoformat(row["form_opened_utc"].replace("Z", "+00:00"))).total_seconds()
    if seconds < 20:
        raise ValueError(f"filled in {seconds:.0f} seconds: too fast for a person who reads the questions")
    return {**row, "reviewer_id": row["reviewer_id"].upper(), "minutes": round(seconds / 60, 1)}


def score(row: dict) -> dict:
    right = [row[f"q{n}"] == choices[place] for n, (_, choices, place) in enumerate(QUESTIONS, 1)]
    return {"right": sum(right), "of": len(right), "not_known": sum(row[f"q{n}"] == UNKNOWN for n in range(1, len(right) + 1)), "wrong_or_not_known": [n for n, ok in enumerate(right, 1) if not ok],
            "looked_up": row["looked_up"], "minutes": row["minutes"], "passes": sum(right) >= PASS and row["looked_up"] == "no"}


def main() -> None:
    action = sys.argv[1]
    if action == "build":
        FOLDER.mkdir(parents=True, exist_ok=True)
        (FOLDER / "ten_questions.html").write_text(page(), encoding="utf-8")
        print("built", FOLDER / "ten_questions.html")
    elif action == "receive":
        path = Path(sys.argv[2])
        target = FOLDER / "returned" / f"reviewer_knowledge_{read(path)['reviewer_id']}.csv"
        if target.exists():
            raise SystemExit("A form of this reviewer is already there. The first one counts.")
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(path, target)
        print("received", target.name)
    else:
        if (OUT / "summary.json").exists():
            raise SystemExit("Already scored.")
        people = {r["reviewer_id"]: score(r) for r in map(read, sorted((FOLDER / "returned").glob("*.csv")))}
        if set(people) != {"R1", "R2", "R3"}:
            raise SystemExit(f"Forms so far: {sorted(people)}. All three are needed.")
        OUT.mkdir(parents=True)
        (OUT / "summary.json").write_text(json.dumps({"experiment": "reviewer_knowledge_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "reviewers": people}, indent=2), encoding="utf-8")
        print(json.dumps(people, indent=1))


if __name__ == "__main__":
    main()
