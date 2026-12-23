"""Does the app's priority table match how people combine flow severity with the importance of the target? (23 Dec 2026)

Asked by the project guide (point 18): include asset criticality and business impact in severity wherever feasible. The app
lets the analyst give the importance of the targeted machine and shows a priority for the organisation (src/risk/priority.py):
Low importance one level lower, Medium the same, High one level higher, Critical one level higher and at least High. No data
set has asset information, so the table was fixed by hand and is not validated. This form tests it with people.

Cases  48 = 4 flow severities x 4 importances x 3. The flow severity of each case is the final human label of a different
       rated alert (12 per level, drawn from the 530 alerts with a complete label, seed 20261225). The target is one of 12
       machines of an imagined company's asset register, 3 per importance; each machine appears once per flow severity.
       The order is shuffled once (same seed). Every case shows the alert in one line, its flow severity and the target.
Form   one offline HTML page per reviewer (no AI, no network; answers kept in the browser while working). For each case the
       reviewer picks the priority for this company (Low, Medium, High or Critical) and gives a short reason. The table, the
       app's answer and the word "rule" never appear on the page.
Score  per reviewer: exact agreement of the table with the reviewer, and of the baseline "priority = flow severity" (no
       importance); the difference with a paired bootstrap 95% interval (2,000 draws, seed 20261225). Also agreement within one
       level, Cohen's kappa (linear weights) between the two reviewers, and, per importance, the mean change the reviewers make
       to the flow severity (the table the reviewers imply), with a bootstrap 95% interval.
Rule   (fixed before any answer) the table is "supported" if for both reviewers its gain over the baseline has a 95% interval
       above 0; "partly supported" if for one; "not supported" otherwise. The app's table is not changed by this study; if it
       is not supported, the report says so and gives the table the reviewers imply as a suggestion, untested.

build     writes data/human_study_v1/priority_v1/ (reviewer_1/, reviewer_2/, PRIVATE_key.csv, manifest.json, returned/)
check     problems in returned/reviewer_N_priority.csv
evaluate  the single evaluation, once both files are back -> results/human_study_v1/priority_v1/

Usage: python scripts/priority_validation_v1.py build | check | evaluate
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.risk.priority import IMPORTANCE, LEVELS, organisational_priority  # noqa: E402

PHASE, SEED, DRAWS, PER_CELL = "priority", 20261225, 2000, 3
PACK = ROOT / "data/human_study_v1/priority_v1"
OUT = ROOT / "results/human_study_v1/priority_v1"
TABLE_CODE = ROOT / "src/risk/priority.py"
HEADER = ["reviewer_id", "case_id", "priority", "reason", "form_opened_utc", "saved_utc"]
ASSETS = {  # an imagined company's asset register: what the business loses if the machine is harmed
    "Low": ["A test virtual machine with no real data; it is rebuilt every week.",
            "The printer on the guest Wi-Fi network.",
            "A screen in the reception area that shows a welcome slide show."],
    "Medium": ["A staff laptop used for e-mail and office documents.",
               "The IT team's internal wiki (how-to pages, no customer or staff data).",
               "A shared meeting-room computer used for video calls."],
    "High": ["The public web shop server (customer orders; an outage stops sales).",
             "The company's e-mail server.",
             "The file server with HR and salary documents."],
    "Critical": ["The domain controller (sign-in for every staff account).",
                 "The payment database server (card payments and customer accounts).",
                 "The backup server that holds the backups of every system."],
}
LEVEL_TEXT = {
    "Low": "Low: unusual but probably harmless, or no sign of an attack. Log it; look at it in a routine check.",
    "Medium": "Medium: suspicious or malicious attempt with no sign of success and limited impact. Review when time permits.",
    "High": "High: likely malicious, with signs of success or serious impact. Review the same day.",
    "Critical": "Critical: strong signs of compromise or severe impact. Respond immediately.",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_sha256(path: Path) -> str:
    """SHA-256 of a source file with Windows line endings read as Unix ones, so a git checkout that changes them is not a change."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def alert_line(flow: pd.Series) -> str:
    service = str(flow["service"]).strip()
    where = f"{flow['proto']}" + (f"/{service}" if service not in ("", "-") else "")
    label = "Flow labelled Normal in the data set" if flow["attack_cat"] == "Normal" else f"{flow['attack_cat']} alert"
    return (f"{label}, {where}; connection state {flow['state']}; {int(flow['sbytes']):,} bytes sent, "
            f"{int(flow['dbytes']):,} bytes back; {int(flow['ct_dst_src_ltm'])} recent flows between the same two machines.")


def select() -> pd.DataFrame:
    import prepare_severity_review_pack_v2 as pack  # noqa: PLC0415
    import select_critical_rule_v6 as rule  # noqa: PLC0415

    alerts = rule.table()
    flows = pd.read_csv(pack.TEST, low_memory=False).set_index("id")
    rng, rows = random.Random(SEED), []
    for severity in LEVELS:
        pool = sorted(alerts.loc[alerts["label"] == severity, "flow"].astype(int).tolist())
        chosen = rng.sample(pool, PER_CELL * len(IMPORTANCE))
        for i, importance in enumerate(IMPORTANCE):
            for j in range(PER_CELL):
                flow = chosen[i * PER_CELL + j]
                rows.append({"official_test_id": flow, "flow_severity": severity, "importance": importance,
                             "asset": ASSETS[importance][j], "alert": alert_line(flows.loc[flow]),
                             "table_priority": organisational_priority(severity, importance)["priority"], "baseline_priority": severity})
    rng.shuffle(rows)
    frame = pd.DataFrame(rows)
    frame.insert(0, "case_id", ["PRI-" + hashlib.sha256(f"{SEED}:{r['official_test_id']}:{r['asset']}".encode()).hexdigest()[:10].upper()
                                for r in rows])
    if frame["case_id"].duplicated().any() or frame["official_test_id"].duplicated().any() or len(frame) != 48:
        raise RuntimeError("Selection check failed")
    return frame


def page(slot: int, cases: pd.DataFrame) -> str:
    cards = []
    for n, case in enumerate(cases.itertuples(), start=1):
        options = "".join(f'<label><input type="radio" name="{case.case_id}" value="{level}"> {level}</label>' for level in LEVELS)
        cards.append(f"""<div class="case" data-case="{case.case_id}"><h3>Case {n} of {len(cases)} <small>{case.case_id}</small></h3>
<p><b>Alert:</b> {html.escape(case.alert)}</p>
<p><b>Flow severity</b> (agreed by independent reviewers from the flow record alone): <b>{case.flow_severity}</b></p>
<p><b>Targeted machine</b> (from the company's asset register): {html.escape(case.asset)} Importance in the register: <b>{case.importance}</b>.</p>
<p>Priority for this company:</p><div class="opts">{options}</div>
<p>Reason (one short sentence):</p><input type="text" class="why" maxlength="300"></div>""")
    levels = "".join(f"<li>{html.escape(LEVEL_TEXT[level])}</li>" for level in LEVELS)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>TriageMind priority review, reviewer {slot}</title>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<style>body{{font-family:Georgia,serif;max-width:50rem;margin:2rem auto;padding:0 1rem;line-height:1.5;color:#1d2433}}
.case{{border:1px solid #ccd3df;border-radius:8px;padding:.4rem 1rem .8rem;margin:1rem 0}} .opts label{{margin-right:1.4rem}}
input[type=text]{{width:100%;padding:.35rem;font:inherit}} small{{color:#667;font-weight:normal}} button{{font:inherit;padding:.5rem 1.2rem}}
#msg{{font-weight:bold}} .bar{{position:sticky;top:0;background:#fff;padding:.5rem 0;border-bottom:1px solid #ccd3df}}</style></head><body>
<h1>TriageMind: priority for a company ({len(cases)} cases)</h1>
<p>Each case is a network alert that has already been rated by two independent reviewers. Their <b>flow severity</b> says how
serious the alert looks from the network record alone. Now imagine you work for the company in the case: you also know
<b>which machine was targeted</b> and how important it is to the company. Decide the <b>priority this alert should get in the
company's queue</b>. There is no right answer to find; we want your judgement. Work alone and do not discuss cases.</p>
<p>The four levels, used both for the flow severity and for your priority:</p><ul>{levels}</ul>
<p>Please answer every case and give a short reason. Your answers stay in this browser while you work. Click <b>Download my
answers</b> at the end (and whenever you stop) and send the file back the way you received this form. It takes about 30 to 40
minutes. The page works offline and sends nothing anywhere.</p>
<div class="bar">Your reviewer ID (the same as on your other forms): <input type="text" id="rid" maxlength="40" style="width:12rem">
<button id="save" type="button">Download my answers</button> <span id="msg"></span></div>
{''.join(cards)}
<script>
const HEADER = {json.dumps(HEADER)}, STORE = "triagemind_{PHASE}_v1_reviewer_{slot}";
const saved = JSON.parse(localStorage.getItem(STORE) || "{{}}");
const OPENED = saved.__opened || new Date().toISOString();
function keep() {{
  const state = {{__opened: OPENED, __rid: document.getElementById("rid").value}};
  document.querySelectorAll(".case").forEach(c => {{
    const pick = c.querySelector("input:checked");
    state[c.dataset.case] = [pick ? pick.value : "", c.querySelector(".why").value];
  }});
  localStorage.setItem(STORE, JSON.stringify(state));
}}
document.getElementById("rid").value = saved.__rid || "";
document.querySelectorAll(".case").forEach(c => {{
  const old = saved[c.dataset.case];
  if (old) {{ if (old[0]) c.querySelector(`input[value="${{old[0]}}"]`).checked = true; c.querySelector(".why").value = old[1]; }}
}});
document.addEventListener("input", keep); document.addEventListener("change", keep);
function cell(v) {{ return '"' + String(v).replace(/"/g, '""').replace(/[\\r\\n]+/g, " ") + '"'; }}
document.getElementById("save").addEventListener("click", () => {{
  keep();
  const rid = document.getElementById("rid").value.trim(), msg = document.getElementById("msg"), now = new Date().toISOString();
  if (!/^[A-Za-z0-9_-]{{1,40}}$/.test(rid)) {{ msg.textContent = "Please type your reviewer ID first (letters, digits, _ or -)."; return; }}
  let open = 0, lines = [HEADER.join(",")];
  document.querySelectorAll(".case").forEach(c => {{
    const pick = c.querySelector("input:checked"), why = c.querySelector(".why").value.trim();
    if (!pick || !why) open++;
    lines.push([rid, c.dataset.case, pick ? pick.value : "", why, OPENED, now].map(cell).join(","));
  }});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([lines.join("\\r\\n") + "\\r\\n"], {{type: "text/csv"}}));
  link.download = "reviewer_{slot}_{PHASE}.csv"; link.click();
  msg.textContent = open ? `Saved. ${{open}} case(s) still need a priority or a reason.` : "Saved. All cases are answered: please send the file back.";
}});
</script></body></html>"""


def build() -> None:
    if PACK.exists():
        raise FileExistsError(f"Refusing to overwrite {PACK}")
    cases = select()
    forms = {}
    for slot in (1, 2):
        text = page(slot, cases)
        for word in ("table_priority", "baseline", "official_test_id", "one level", "rule", "PRIVATE", "the app"):
            if word.lower() in text.lower():
                raise RuntimeError(f"Blinding check failed: {word!r}")
        folder = PACK / f"reviewer_{slot}"
        folder.mkdir(parents=True)
        forms[slot] = folder / f"priority_review_reviewer_{slot}.html"
        forms[slot].write_text(text, encoding="utf-8")
    (PACK / "returned").mkdir()
    cases.to_csv(PACK / "PRIVATE_key.csv", index=False)
    (PACK / "COORDINATOR_README.md").write_text(
        "# Priority review: 48 cases (coordinator)\n\n"
        "Purpose: test the app's table that combines flow severity with the importance of the target (guide point 18).\n\n"
        "1. Send reviewer 1 only `reviewer_1/priority_review_reviewer_1.html` and reviewer 2 only the reviewer 2 form. They work alone.\n"
        "2. Do not tell them how the app combines the two, or what answers are expected.\n"
        "3. Save the files they send back, unchanged, as `returned/reviewer_1_priority.csv` and `returned/reviewer_2_priority.csv`.\n"
        "4. `python scripts/priority_validation_v1.py check`. If it lists problems, send the file back to that reviewer.\n"
        "5. `python scripts/priority_validation_v1.py evaluate`. It runs once.\n\n"
        "Never send `PRIVATE_key.csv` or `manifest.json` to a reviewer. Never edit a returned file.\n", encoding="utf-8")
    manifest = {"created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__, "seed": SEED,
                "table_code_sha256": code_sha256(TABLE_CODE), "key_sha256": sha256(PACK / "PRIVATE_key.csv"),
                "forms_sha256": {p.name: sha256(p) for p in forms.values()}}
    (PACK / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("built", PACK, "with", len(cases), "cases;", pd.crosstab(cases["flow_severity"], cases["importance"]).to_dict())


def returned(slot: int) -> Path:
    return PACK / "returned" / f"reviewer_{slot}_{PHASE}.csv"


def problems(slot: int, expected: list[str]) -> list[str]:
    with returned(slot).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != HEADER:
            return ["the header is not the form's header (was the file edited?)"]
        rows = list(reader)
    found = []
    if [r["case_id"] for r in rows] != expected:
        found.append("the cases are not the form's cases in the form's order")
    if len({r["reviewer_id"].strip() for r in rows}) != 1:
        found.append("more than one reviewer ID")
    found += [f"{r['case_id']}: priority {r['priority']!r}" for r in rows if r["priority"] not in LEVELS]
    found += [f"{r['case_id']}: no reason" for r in rows if not r["reason"].strip()]
    return found


def check() -> None:
    expected = pd.read_csv(PACK / "PRIVATE_key.csv")["case_id"].tolist()
    for slot in (1, 2):
        if not returned(slot).exists():
            print(f"reviewer {slot}: not returned yet")
            continue
        found = problems(slot, expected)
        print(f"reviewer {slot}: {len(found)} problem(s)", found[:10])


def evaluate() -> dict:
    if OUT.exists():
        raise SystemExit(f"Already evaluated: {OUT}")
    manifest = json.loads((PACK / "manifest.json").read_text(encoding="utf-8"))
    if code_sha256(TABLE_CODE) != manifest["table_code_sha256"] or sha256(PACK / "PRIVATE_key.csv") != manifest["key_sha256"]:
        raise SystemExit("The table code or the key changed after the forms were built")
    key = pd.read_csv(PACK / "PRIVATE_key.csv")
    answers = {}
    for slot in (1, 2):
        if not returned(slot).exists() or problems(slot, key["case_id"].tolist()):
            raise SystemExit(f"Reviewer {slot}: not returned or not complete; run check")
        answers[slot] = pd.read_csv(returned(slot), dtype=str, keep_default_na=False).set_index("case_id").loc[key["case_id"]]
    ids = [answers[s]["reviewer_id"].iloc[0] for s in (1, 2)]
    if ids[0].strip().lower() == ids[1].strip().lower():
        raise SystemExit("Both files carry the same reviewer ID")
    index = {level: i for i, level in enumerate(LEVELS)}
    table, base = key["table_priority"].map(index).to_numpy(), key["baseline_priority"].map(index).to_numpy()
    flow = key["flow_severity"].map(index).to_numpy()
    rng = np.random.default_rng(SEED)
    sample = rng.integers(0, len(key), (DRAWS, len(key)))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    per_reviewer, gains_above_zero, shifts = {}, 0, {}
    for slot in (1, 2):
        given = answers[slot]["priority"].map(index).to_numpy()
        hit_table, hit_base = (table == given).astype(float), (base == given).astype(float)
        gain = (hit_table - hit_base)[sample].mean(axis=1)
        per_reviewer[f"reviewer_{slot}"] = {
            "table_exact": float(hit_table.mean()), "baseline_exact": float(hit_base.mean()),
            "table_minus_baseline": float((hit_table - hit_base).mean()), "table_minus_baseline_95": ci(gain),
            "table_within_one": float((abs(table - given) <= 1).mean()), "baseline_within_one": float((abs(base - given) <= 1).mean())}
        gains_above_zero += ci(gain)[0] > 0
    both = np.vstack([answers[s]["priority"].map(index).to_numpy() for s in (1, 2)])
    for importance in IMPORTANCE:
        rows = np.flatnonzero(key["importance"].to_numpy() == importance)
        change = (both[:, rows] - flow[rows]).ravel()
        draws = [rng.choice(change, len(change)).mean() for _ in range(DRAWS)]
        table_change = float((table[rows] - flow[rows]).mean())
        shifts[importance] = {"reviewers_mean_change": float(change.mean()), "ci95": ci(draws), "table_mean_change": table_change,
                              "reviewers_changes": {int(k): int(v) for k, v in zip(*np.unique(change, return_counts=True))}}
    from sklearn.metrics import cohen_kappa_score  # noqa: PLC0415
    summary = {"experiment": "priority_validation_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__,
               "cases": len(key), "per_reviewer": per_reviewer,
               "reviewers_exact_agreement": float((both[0] == both[1]).mean()),
               "reviewers_kappa_linear": float(cohen_kappa_score(both[0], both[1], weights="linear")),
               "change_by_importance": shifts,
               "reading": {2: "supported", 1: "partly supported", 0: "not supported"}[gains_above_zero],
               "returned_sha256": {returned(s).name: sha256(returned(s)) for s in (1, 2)}}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame({"case_id": key["case_id"], "flow_severity": key["flow_severity"], "importance": key["importance"],
                  "table": key["table_priority"], "reviewer_1": answers[1]["priority"].to_numpy(),
                  "reviewer_2": answers[2]["priority"].to_numpy()}).to_csv(OUT / "per_case.csv", index=False)
    print(json.dumps({k: summary[k] for k in ("per_reviewer", "reviewers_kappa_linear", "reading")}, indent=1))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("build", "check", "evaluate"))
    {"build": build, "check": check, "evaluate": evaluate}[parser.parse_args().action]()
