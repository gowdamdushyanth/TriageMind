"""Severity main round with 300 cases (owner's request, 12 Dec 2026): the original 200 + 100 more.

The original design (D1) had 200 main cases: per dataset category, positions 5-24 of a seeded
shuffle of the train-disjoint, de-duplicated official test rows (scripts/prepare_flow_human_study_v1.py,
seed 20261211; positions 1-4 are the pilot). This script reproduces that shuffle exactly, checks
that it gives back the stored pilot and main cases, and adds positions 25-34 (10 more per category,
100 in total). No pilot case is reused. The 300 cases are put in one seeded random order (seed
20261212), so the added cases are not all at the end of the form.

Presentation is identical to pack v2 (same evidence cards, same guide and rubric), apart from the
case count and time estimate in the guide. No model is loaded; no model output, risk score or
component value appears in any reviewer file. Creates no labels. Refuses to overwrite.

Output: data/human_study_v1/severity_v2_main300/, results/human_study_v1/pack_manifest_severity_v2_main300.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_severity_review_pack_v2 as pack  # noqa: E402

V1_KEY = ROOT / "data/human_study_v1/severity/PRIVATE_key.csv"
OUT = ROOT / "data/human_study_v1/severity_v2_main300"
MANIFEST = ROOT / "results/human_study_v1/pack_manifest_severity_v2_main300.json"
POINTER = ROOT / "data/human_study_v1/severity_v2/MAIN_ROUND_IS_IN_severity_v2_main300.txt"
SEED = 20261211          # original selection seed (must not change)
ORDER_SEED = 20261212    # order of the 300 cases in the form
PILOT, MAIN, EXTRA = 4, 20, 10
STORAGE_OLD, STORAGE_NEW = "'triagemind-severity-v2-'", "'triagemind-severity-v2-main300-'"

GUIDE_CHANGES = [
    ("The main set (200 cases) comes after the pilot has been checked.", "The main set (300 cases) comes after the pilot has been checked."),
    ("the main set about 5–7 hours over several sittings.", "the main set about 7–10 hours over several sittings. Click **Download my answers** at the end of every sitting as a backup."),
]

README = """# Severity main round (300 cases): coordinator instructions

Reviewers receive only their own folder: `reviewer_1/main/` or `reviewer_2/main/`. Nothing else.

- 300 cases = the original 200 main cases + 100 added on 12 Dec 2026 (10 per dataset category, drawn by continuing the same seeded order). No pilot case is repeated. Same evidence cards, guide and rubric as the pilot.
- Each form saves answers in the browser under its own name, so it cannot mix with the pilot or the earlier 200-case form.
- About 7–10 hours per rater group. Ask the groups to click **Download my answers** at the end of every sitting and to send the final file made by that button (not a file made any other way).

## When the files come back

Save them as `returned/reviewer_1_main.csv` and `returned/reviewer_2_main.csv`, then run:

```powershell
.venv\\Scripts\\python.exe scripts\\evaluate_flow_human_study_v1.py check-severity --phase main
.venv\\Scripts\\python.exe scripts\\evaluate_flow_human_study_v1.py severity --phase main
```

The second command writes `adjudication_queue.csv` in its results folder. The adjudicator reads those cases in `adjudicator/cases_main_readonly.html`, fills `adjudication_main.csv` (adjudicator_id, final_severity, final_sufficiency, note) for those cases only, and the command is run again.

## Rules

- Never send `PRIVATE_key.csv`, the `adjudicator/` folder, the other group's files or any TriageMind output to a rater.
- Never fill in or change a rater's answers. If `check-severity` lists problems, send the file back to that group to fix.
- Freeze the risk-model settings (decision D2) before the groups start.
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def case_id(flow_id: int) -> str:
    return "SEV-" + hashlib.sha256(f"{SEED}:{flow_id}".encode()).hexdigest()[:10].upper()


def select(train: pd.DataFrame, test: pd.DataFrame) -> tuple[list[int], list[int], list[int]]:
    """Reproduce the v1 selection exactly and continue it (same code path as prepare_flow_human_study_v1.py)."""
    features = [c for c in train.columns if c not in ("id", "label", "attack_cat")]
    train_keys = set(pd.util.hash_pandas_object(train[features], index=False).tolist())
    test = test.assign(_vec=pd.util.hash_pandas_object(test[features], index=False).values)
    unseen = test[~test["_vec"].isin(train_keys)].drop_duplicates("_vec")
    rng = random.Random(SEED)
    pilot, main, extra = [], [], []
    for category in sorted(unseen["attack_cat"].unique()):
        ids = sorted(unseen.loc[unseen["attack_cat"] == category, "id"].tolist())
        rng.shuffle(ids)
        if len(ids) < PILOT + MAIN + EXTRA:
            raise ValueError(f"{category}: only {len(ids)} eligible rows")
        pilot += ids[:PILOT]
        main += ids[PILOT:PILOT + MAIN]
        extra += ids[PILOT + MAIN:PILOT + MAIN + EXTRA]
    return pilot, main, extra


def main() -> None:
    for target in (OUT, MANIFEST, POINTER):
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite {target}")
    train = pd.read_csv(pack.TRAIN, low_memory=False)
    test = pd.read_csv(pack.TEST, low_memory=False)
    pilot, main_ids, extra = select(train, test)

    v1 = pd.read_csv(V1_KEY)
    if set(pilot) != set(v1.loc[v1["phase"] == "pilot", "official_test_id"]) or \
            set(main_ids) != set(v1.loc[v1["phase"] == "main", "official_test_id"]):
        raise RuntimeError("Could not reproduce the stored v1 selection; stopping")
    if {case_id(i) for i in main_ids} != set(v1.loc[v1["phase"] == "main", "case_id"]):
        raise RuntimeError("Case-ID formula does not reproduce the stored main case IDs")
    if set(extra) & (set(pilot) | set(main_ids)):
        raise RuntimeError("Added cases overlap the pilot or the original main cases")

    flows = main_ids + extra
    random.Random(ORDER_SEED).shuffle(flows)
    by_id = test.set_index("id")
    original = set(main_ids)
    key_rows = [{"case_id": case_id(f), "phase": "main", "official_test_id": int(f),
                 "dataset_attack_cat": by_id.loc[f, "attack_cat"], "dataset_label": int(by_id.loc[f, "label"]),
                 "selection": "original_200" if f in original else "added_100"} for f in flows]
    ids = [r["case_id"] for r in key_rows]
    if len(set(ids)) != 300:
        raise RuntimeError("Case IDs are not unique")

    normal = train[train["attack_cat"] == "Normal"]
    normal_sorted = {f: np.sort(normal[f].to_numpy(dtype=float)) for f, _, _ in pack.FIELDS if f not in pack.CATEGORICAL}
    cards = [pack.card_html(i, len(flows), c, by_id.loc[f], normal, normal_sorted, True)
             for i, (c, f) in enumerate(zip(ids, flows), start=1)]
    guide_md = pack.GUIDE_MD
    for old, new in GUIDE_CHANGES:
        if guide_md.count(old) != 1:
            raise RuntimeError(f"Guide text not found once: {old}")
        guide_md = guide_md.replace(old, new)
    guide_html = pack.md_to_html(guide_md)

    OUT.mkdir(parents=True)
    (OUT / "returned").mkdir()
    (OUT / "returned" / "PUT_RETURNED_CSV_FILES_HERE.txt").write_text(
        "Save the groups' downloaded files here as reviewer_1_main.csv and reviewer_2_main.csv.\n", encoding="utf-8")
    guide_page = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Severity Review Guide v2</title>'
                  f'<style>{pack.CSS} main{{max-width:900px}}</style></head><body><main>{guide_html}</main></body></html>')
    for slot in (1, 2):
        folder = OUT / f"reviewer_{slot}" / "main"
        folder.mkdir(parents=True)
        page = pack.page_html(f"Severity review · main ({len(ids)} cases) · Reviewer {slot}", "main", slot, cards, ids, guide_html)
        if page.count(STORAGE_OLD) != 1:
            raise RuntimeError("Browser storage key not found once")
        page = page.replace(STORAGE_OLD, STORAGE_NEW)
        (folder / f"severity_review_main_reviewer_{slot}.html").write_text(page, encoding="utf-8")
        (folder / "REVIEWER_GUIDE.html").write_text(guide_page, encoding="utf-8")
    (OUT / "adjudicator").mkdir()
    (OUT / "adjudicator" / "cases_main_readonly.html").write_text(
        pack.readonly_html(f"Severity cases · main ({len(ids)}) · read-only", cards), encoding="utf-8")
    with (OUT / "adjudication_main.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case_id", "adjudicator_id", "final_severity", "final_sufficiency", "note"])
        writer.writerows([[c, "", "", "", ""] for c in ids])
    with (OUT / "PRIVATE_key.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(key_rows[0]))
        writer.writeheader()
        writer.writerows(key_rows)
    (OUT / "COORDINATOR_README.md").write_text(README, encoding="utf-8")
    POINTER.write_text("The main round now uses 300 cases (12 Dec 2026). Send the folders in "
                       "data/human_study_v1/severity_v2_main300/, not reviewer_N/main/ in this folder.\n", encoding="utf-8")

    for path in sorted((OUT / "reviewer_1").rglob("*.html")) + sorted((OUT / "reviewer_2").rglob("*.html")):
        text = path.read_text(encoding="utf-8")
        for word in ("PRIVATE_key", "official_test_id", "risk score", "R(x)", "probability", "predicted", "C_A", "added_100", "original_200"):
            if word in text:
                raise RuntimeError(f"Blinding check failed: '{word}' in {path}")
        if path.name.startswith("severity_review") and \
                re.findall(r'data-case="(SEV-[0-9A-F]+)" data-field="factor"', text) != ids:
            raise RuntimeError(f"Case order check failed in {path}")

    files = sorted(p for p in OUT.rglob("*") if p.is_file())
    counts = pd.DataFrame(key_rows).groupby(["dataset_attack_cat", "selection"]).size().unstack(fill_value=0)
    manifest = {
        "created_by": "scripts/prepare_severity_main300_v1.py",
        "cases": len(ids),
        "original_main_cases_kept": len(main_ids),
        "added_cases": len(extra),
        "per_category": {c: {k: int(v) for k, v in row.items()} for c, row in counts.iterrows()},
        "selection": "v1 rule reproduced exactly (seed 20261211, per-category shuffle of train-disjoint de-duplicated test rows); "
                     "added = positions 25-34 per category; no pilot case reused",
        "order_seed": ORDER_SEED,
        "rubric_and_cards": "identical to pack v2 apart from the case count and time estimate in the guide",
        "guide_changes": GUIDE_CHANGES,
        "model_outputs_shown_to_reviewers": False,
        "labels_created_by_script": False,
        "source_sha256": {"train": sha256(pack.TRAIN), "test": sha256(pack.TEST), "v1_key": sha256(V1_KEY)},
        "files_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in files},
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "files_sha256"}, indent=2))


if __name__ == "__main__":
    main()
