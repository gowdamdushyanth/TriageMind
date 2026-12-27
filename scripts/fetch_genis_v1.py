"""Download the GeNIS flow files and check them (27 Dec 2026).

GeNIS: network traffic of a small company, recorded on a cyber range from 6 to 12 February 2025, with one name for each flow. The flows were made with
Argus, the tool family of UNSW-NB15. Source: https://doi.org/10.5281/zenodo.14919237, version 1.0.0, licence CC BY 4.0. Cite the data article
https://doi.org/10.1016/j.dib.2025.111487. The files go to data/datasets/genis/ (git-ignored). The checksums are those of the Zenodo record.

Usage: python scripts/fetch_genis_v1.py
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_uwf_zeekdata_v1 import retry  # noqa: E402

OUT, RECORD = ROOT / "data/datasets/genis", "https://zenodo.org/api/records/14919237/files/{}/content"
FILES = {"0-info.zip": "432ada3813f0261ac8b5e371ea4d729e", "2-flows.zip": "063b7a2ec6e6b73cc302151d2b3ba6d7"}


def md5(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()


def download(name: str, target: Path) -> None:
    import shutil
    import urllib.request

    partial = target.with_name(name + ".part")
    with urllib.request.urlopen(RECORD.format(name), timeout=120) as response, partial.open("wb") as stream:
        shutil.copyfileobj(response, stream, 1 << 20)
    partial.replace(target)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = OUT / name
        if not path.exists():
            retry(lambda n=name, p=path: download(n, p))
        if md5(path) != expected:
            raise SystemExit(f"{name}: the checksum is not that of the Zenodo record")
        print(name, path.stat().st_size, "checksum right")


if __name__ == "__main__":
    main()
