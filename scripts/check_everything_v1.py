"""Runs the unit tests and the five interface checks and says what passed. No Gemini call, no change to the saved incidents.

  python scripts/check_everything_v1.py            two checks at a time
  python scripts/check_everything_v1.py --jobs 1   one at a time, for a computer with little free memory

Full output of each check: results/ui_checks/<date>/<check>.log
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / "data/triage_mind.db"
ORIGINAL_MODEL = ROOT / "models/unsw_nb15_multiclass/random_forest.joblib"  # optional: only the sensitivity check needs it
TIME_LIMIT = 900  # seconds for one check
UI_CHECKS = {"flow page": "run_flow_pipeline_ui_smoke_v1", "every page opens": "run_full_app_navigation_smoke_v1",
             "incident page": "run_incident_ui_e2e_v4", "risk inputs": "run_risk_ui_smoke_v1", "sensitivity": "run_sensitivity_ui_smoke_v1"}


def fingerprint() -> str | None:
    return hashlib.sha256(DATABASE.read_bytes()).hexdigest() if DATABASE.is_file() else None


def run(name: str, command: list[str], folder: Path) -> bool:
    # Four threads each: two checks together must not fight over every core.
    quiet = {"TRIAGEMIND_DISABLE_DOTENV": "1", "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "4", "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(ROOT / "tests")}
    environment = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "TRIAGEMIND_ALLOW_LIVE_LLM")} | quiet
    started, log = time.perf_counter(), folder / f"{name.replace(' ', '_')}.log"
    with log.open("w", encoding="utf-8") as out:
        try:
            passed = subprocess.run([sys.executable, *command], cwd=ROOT, env=environment, stdout=out, stderr=subprocess.STDOUT,
                                    timeout=TIME_LIMIT).returncode == 0
        except subprocess.TimeoutExpired:
            passed = False
            out.write(f"\nStopped after {TIME_LIMIT} seconds.\n")
    print(f"{'PASS' if passed else 'FAIL'}  {name:<18} {time.perf_counter() - started:4.0f} s" + ("" if passed else f"   see {log.relative_to(ROOT)}"), flush=True)
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=2)
    jobs = parser.parse_args().jobs
    folder = ROOT / "results/ui_checks" / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    before = fingerprint()
    names = sorted(p.stem for p in (ROOT / "tests").glob("test_*.py"))
    others = [n for n in names if n != "test_app_pages"]  # three parts that do not depend on each other
    checks = [(f"unit tests {n}", ["-m", "unittest", *part]) for n, part in enumerate((["test_app_pages"], others[0::2], others[1::2]), 1)]
    checks += [(name, [f"scripts/{script}.py", "--output-directory", str(folder / script)]) for name, script in UI_CHECKS.items()
               if name != "sensitivity" or ORIGINAL_MODEL.is_file()]
    if not ORIGINAL_MODEL.is_file():
        print("SKIP  sensitivity        needs the original Random Forest (scripts/train_unsw_multiclass.py)", flush=True)
    with ThreadPoolExecutor(max(1, jobs)) as pool:
        passed = list(pool.map(lambda check: run(*check, folder), checks))
    unchanged = fingerprint() == before
    print(f"{'PASS' if unchanged else 'FAIL'}  saved incidents unchanged")
    sys.exit(0 if all(passed) and unchanged else 1)


if __name__ == "__main__":
    main()
