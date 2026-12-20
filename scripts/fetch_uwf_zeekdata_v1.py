"""Download the UWF-ZeekData captures (Zeek conn logs labelled with MITRE ATT&CK) and pin their hashes.

Source: https://datasets.uwf.edu/ (University of West Florida), licence CC BY 4.0. Cite the dataset papers.
Captures: UWF-ZeekData24, UWF-ZeekDataFall22, UWF-ZeekDataFall24-2, UWF-ZeekDataSum25-1 (parquet only).
Files go to data/datasets/uwf_zeekdata/<capture>/<week>/ (git-ignored). Existing files are kept.
The manifest with sizes and SHA-256 goes to configs/uwf_zeekdata_manifest_v1.json. If it already exists, every
file is checked against it and nothing is rewritten.

Usage: python scripts/fetch_uwf_zeekdata_v1.py
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://datasets.uwf.edu/data/"
CAPTURES = ("UWF-ZeekData24", "UWF-ZeekDataFall22", "UWF-ZeekDataFall24-2", "UWF-ZeekDataSum25-1")
OUT = ROOT / "data/datasets/uwf_zeekdata"
MANIFEST = ROOT / "configs/uwf_zeekdata_manifest_v1.json"


def retry(action, attempts: int = 5):
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except OSError as error:  # URLError and timeouts
            if attempt == attempts:
                raise
            print(f"retry {attempt}: {error}", flush=True)
            time.sleep(5 * attempt)


def read_page(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8", "replace")


def links(url: str) -> list[str]:
    page = retry(lambda: read_page(url))
    return [html.unescape(h) for h in re.findall(r'href="([^"]+)"', page) if not h.startswith(("..", "/", "?", "http"))]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(job: tuple[str, Path]) -> Path:
    return retry(lambda: download(*job))


def download(url: str, target: Path) -> Path:
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as stream:
            expected = int(response.headers.get("Content-Length") or -1)
            while block := response.read(1 << 20):
                stream.write(block)
        if expected >= 0 and partial.stat().st_size != expected:
            raise OSError(f"Incomplete download: {url}")
        partial.replace(target)
        print("downloaded", target.relative_to(OUT), target.stat().st_size, flush=True)
    return target


def main() -> None:
    jobs = []
    for capture in CAPTURES:
        for week in links(f"{BASE}{capture}/parquet/"):
            folder = urllib.parse.unquote(week).strip("/")
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2} - \d{4}-\d{2}-\d{2}", folder):
                continue
            for name in links(f"{BASE}{capture}/parquet/{week}"):
                clean = urllib.parse.unquote(name)
                if re.fullmatch(r"part-[\w.\-]+\.parquet", clean):
                    jobs.append((f"{BASE}{capture}/parquet/{week}{name}", OUT / capture / folder / clean))
    if not jobs:
        raise RuntimeError("No parquet files found; has the site layout changed?")
    print(len(jobs), "files", flush=True)
    with ThreadPoolExecutor(3) as pool:
        files = sorted(pool.map(fetch, jobs))
    record = {str(p.relative_to(OUT)).replace("\\", "/"): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files}
    if MANIFEST.exists():
        stored = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
        if stored != record:
            raise SystemExit("MISMATCH with " + str(MANIFEST.relative_to(ROOT)))
        print("all files match the manifest")
        return
    MANIFEST.write_text(json.dumps({"source": BASE, "licence": "CC BY 4.0", "captures": CAPTURES, "files": record}, indent=2),
                        encoding="utf-8")
    print("wrote", MANIFEST.relative_to(ROOT), sum(v["bytes"] for v in record.values()), "bytes")


if __name__ == "__main__":
    sys.exit(main())
