#!/bin/bash
# Fresh-download test (point 30 of the guide's review): exactly what a new user does, following the README, in an empty folder.
#   clone the GitHub copy -> new virtual environment -> pip install -r requirements.txt -> download and check the data
#   -> rebuild the app's models -> all unit tests -> every interface check
# Usage: bash scripts/fresh_download_test_v1.sh <empty work folder> [python 3.13 command]   (about 25 minutes, about 3 GB)
set -e
D="$1/fresh_clone"
PYTHON="${2:-python3.13}"
rm -rf "$D"; mkdir -p "$D"; cd "$D"
t0=$(date +%s); step() { echo "=== $(( $(date +%s) - t0 ))s  $*"; }
step clone; git clone -q https://github.com/gowdamdushyanth/TriageMind repo; cd repo; git log --oneline -1
step venv; "$PYTHON" -m venv .venv
PY=./.venv/Scripts/python.exe; [ -x "$PY" ] || PY=./.venv/bin/python
"$PY" --version
step pip; "$PY" -m pip install -q -r requirements.txt 2>&1 | grep -v "^\[notice\]" | tail -3
step fetch; "$PY" scripts/fetch_and_verify_data_v1.py --download-all < /dev/null 2>&1 | grep -E '"status"|FAIL|Error' | sort | uniq -c
step build; "$PY" scripts/build_app_models_v5.py < /dev/null 2>&1 | grep -v "Loading weights" | tail -8
step tests; "$PY" -m unittest discover -s tests < /dev/null 2>&1 | grep -E "^Ran |^OK|^FAILED|^ERROR:|^FAIL:" | head -20
step checks; "$PY" scripts/check_everything_v1.py < /dev/null 2>&1 | grep -E "PASS|FAIL|SKIP" | head -20
step done
