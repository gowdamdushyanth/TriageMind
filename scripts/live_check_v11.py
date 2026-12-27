"""One real explanation with the finished pipeline v11: does the second reading work with the live service, and how long does it take? (27 Dec 2026)

Not an experiment. Two requests: the explanation of test flow 5316 and the second reading of its claims. The flow record holds no address or name.

Usage: python scripts/live_check_v11.py --approve-2-calls   -> results/live_check_v11/summary.json
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ai.live_generator import make_gemini_generator  # noqa: E402
from src.pipeline.flow_triage import FlowTriagePipeline  # noqa: E402

OUT = ROOT / "results/live_check_v11/summary.json"


def main() -> None:
    if sys.argv[1:] != ["--approve-2-calls"] or OUT.exists():
        raise SystemExit(__doc__)
    table = pd.read_csv(ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv", low_memory=False)
    row = table[table["id"] == 5316].iloc[0].drop(labels=["id", "attack_cat", "label"]).to_dict()
    pipeline, live, seconds = FlowTriagePipeline.from_defaults(), make_gemini_generator(max_calls=2), []

    def timed(prompt: str) -> str:
        started = time.perf_counter()
        answer = live(prompt)
        seconds.append(round(time.perf_counter() - started, 1))
        return answer

    offline, report = pipeline.triage(row, flow_id="5316"), pipeline.triage(row, flow_id="5316", generator=timed)
    pick = lambda r: [r["decision"]["outcome"], r["severity"]["severity"]]  # noqa: E731
    OUT.parent.mkdir(parents=True)
    OUT.write_text(json.dumps({"note": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "requests": live.calls["calls"], "seconds_per_request": seconds,
                               "offline": pick(offline), "with_gemini": pick(report), "generation": report.get("generation")}, indent=2, default=str), encoding="utf-8")
    print(OUT.read_text(encoding="utf-8")[600:9000])


if __name__ == "__main__":
    main()
