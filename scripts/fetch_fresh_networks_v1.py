"""Download the recordings of CTU-13 and IoT-23 that were used in scripts/joined_detector_v1.py, and check them (27 Dec 2026).

CTU-13: 13 recordings of botnets in a university network, 2011 (https://www.stratosphereips.org/datasets-ctu13). IoT-23: recordings of infected and of
ordinary devices in a home network, 2018 and 2019 (https://doi.org/10.5281/zenodo.4743746). Both are from the Stratosphere Laboratory of the CTU in Prague.
Only the labelled flow lists are loaded, no program and no packet. About 3.8 GB, to data/datasets/ctu13 and data/datasets/iot23 (git-ignored).
The addresses, sizes and SHA-256 values are in configs/fresh_networks_files_v1.json.

Usage: python scripts/fetch_fresh_networks_v1.py          then: python scripts/joined_detector_v1.py prepare data/datasets
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_uwf_zeekdata_v1 import retry  # noqa: E402


def download(url: str, target: Path) -> None:
    partial = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as stream:
        shutil.copyfileobj(response, stream, 1 << 20)
    partial.replace(target)


def main() -> None:
    for item in json.loads((ROOT / "configs/fresh_networks_files_v1.json").read_text(encoding="utf-8"))["files"]:
        path = ROOT / "data/datasets" / item["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            retry(lambda: download(item["url"], path))
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                raise SystemExit(f"{item['file']}: this is not the file that was used")
        print(item["file"], path.stat().st_size, "checksum right")


if __name__ == "__main__":
    main()
