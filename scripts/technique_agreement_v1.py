"""When can the analyst trust the technique that Gemini names? (plan of 27 Dec 2026, before this score; guide's points 37 and 38)

Weak spot  With the ATT&CK search (RAG), Gemini names the right technique clearly more often where MITRE changed the numbers (59 against 0 of 98 sentences). Where they did not
           change, 69 against 64 of 98 is too close to call (results/rag_known_techniques_v1). A gain of that size needs about 600 sentences to be shown, so about 130
           new requests to Gemini, which nobody has approved.
Question   The search can help in a second way: as a second opinion. If Gemini's answer (with the search) is also the first technique of the search, is it right
           more often than when it is not? Then the app can tell the analyst which answers need a look.
Data       the saved answers of that test, 196 sentences. No new request. I know how often each way was right, but not how the answers and the search agree.
Signals    "same as the search"      the answer with the search equals the search's first candidate
           "same as without search"  the answer with the search equals the answer without it (costs one more request in real use)
Measure    share of right answers with and without the signal, for all 196 sentences and for each kind apart; exact Fisher test
Reading    a signal "helps" if, over all sentences, answers with it are right at least 15 percentage points more often and p < 0.05 / 2 (two signals), and the direction
           is the same in both kinds
Use        if the first signal helps, the page says beside Gemini's technique whether the search puts it first, with these numbers. No answer is changed or hidden.
Limits     one test with sentences from ATT&CK itself; a log is harder

Usage: python scripts/technique_agreement_v1.py   -> results/technique_agreement_v1/summary.json (one time)
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from scipy.stats import binomtest, fisher_exact

ROOT = Path(__file__).resolve().parents[1]
ITEMS, OUT = ROOT / "results/rag_known_techniques_v1/items.json", ROOT / "results/technique_agreement_v1"
SIGNALS = {"same as the search": lambda i: i["rag"] == i["candidates"][0]["id"], "same as without search": lambda i: i["rag"] == i["alone"]}


def share(rows: list[dict]) -> dict:
    right = sum(i["rag"] == i["right"] for i in rows)
    return {"answers": len(rows), "right": right, "share": right / len(rows) if rows else None, "ci95": list(binomtest(right, len(rows)).proportion_ci(method="wilson")) if rows else None}


def main() -> None:
    if OUT.exists():
        raise SystemExit("Already run.")
    items, result = json.loads(ITEMS.read_text(encoding="utf-8")), {}
    for name, signal in SIGNALS.items():
        parts = {}
        for kind, rows in {"all": items, **{k: [i for i in items if i["kind"] == k] for k in ("changed", "unchanged")}}.items():
            a, b = share([i for i in rows if signal(i)]), share([i for i in rows if not signal(i)])
            parts[kind] = {"with": a, "without": b, "p": float(fisher_exact([[a["right"], a["answers"] - a["right"]], [b["right"], b["answers"] - b["right"]]])[1])}
        gaps = [p["with"]["share"] - p["without"]["share"] for p in parts.values() if p["with"]["answers"] and p["without"]["answers"]]
        parts["helps"] = bool(gaps[0] >= 0.15 and parts["all"]["p"] < 0.025 and min(gaps) > 0)
        result[name] = parts
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps({"experiment": "technique_agreement_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "signals": result}, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
