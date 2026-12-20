"""Fetch (where licences allow) and verify the public inputs needed to regenerate the results.

    python scripts/fetch_and_verify_data_v1.py --download-all     # everything the main results need
    python scripts/fetch_and_verify_data_v1.py                    # verify only (default, no network)
    python scripts/fetch_and_verify_data_v1.py --download-unsw    # fetch the two UNSW-NB15 partition files (public copy)
    python scripts/fetch_and_verify_data_v1.py --download-attack  # fetch ATT&CK Enterprise 19.2 STIX (GitHub)
    python scripts/fetch_and_verify_data_v1.py --download-encoder # fetch the pinned MiniLM revision (Hugging Face)
    python scripts/fetch_and_verify_data_v1.py --download-commands # fetch Atomic Red Team's attack commands (GitHub, MIT)
    python scripts/fetch_and_verify_data_v1.py --download-rules   # fetch Sigma's detection rules (GitHub, Detection Rule License 1.1)

The attack commands and the detection rules improve the ATT&CK search for typed incidents. They are text only and nothing
runs them, but an antivirus program may still flag the files. Without them the app searches ATT&CK's own examples.

The official UNSW-NB15 page is interactive, so --download-unsw uses a public copy on Hugging Face at a fixed
revision. Its two files are byte-for-byte the official partitions (same SHA-256), but the copy names them the
other way round, which UNSW_FILES corrects. UNSW's terms of use still apply: academic use, and cite the authors.

Every file is checked against the SHA-256 pinned in PINNED below. A
download whose hash does not match is kept beside the target as *.download and is
NOT used. Existing files are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PINNED = {
    "UNSW-NB15 training partition": (
        "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv",
        "bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa"),
    "UNSW-NB15 testing partition": (
        "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv",
        "734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559"),
    "MITRE ATT&CK Enterprise 19.2 (STIX 2.1)": (
        "mitre/enterprise-attack.json",
        "dc1639caa5501d720e280cf1cbd8fbe009884a0c9b3e6e9ed9d0c25166c3d8f4"),
}
EXAMPLES = json.loads((ROOT / "configs/attack_example_search_v2.json").read_text(encoding="utf-8"))
EXAMPLE_FILES = {"commands": "Atomic Red Team commands (optional)", "rules": "Sigma detection rules (optional)"}
PINNED |= {name: (EXAMPLES[f"{key}_file"], EXAMPLES[f"{key}_sha256"]) for key, name in EXAMPLE_FILES.items()}
ATTACK_URL = ("https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/"
              "enterprise-attack/enterprise-attack-19.2.json")
UNSW_URL = "https://huggingface.co/datasets/Mireu-Lab/UNSW-NB15/resolve/3eb02c4a0a29866b7abcb5ef77c45cf4fcc8f6b0/"
UNSW_FILES = {"UNSW-NB15 training partition": "test.csv", "UNSW-NB15 testing partition": "train.csv"}  # names swapped there
UNSW_INSTRUCTIONS = (
    "UNSW-NB15: run this script with --download-unsw, or download 'UNSW_NB15_training-set.csv' and 'UNSW_NB15_testing-set.csv' (the official\n"
    "  partitioned files) from the dataset page https://research.unsw.edu.au/projects/unsw-nb15-dataset\n"
    "  and place them in data/datasets/unsw_nb15/. Cite Moustafa & Slay (2015).")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify() -> dict:
    report = {}
    for name, (relative, expected) in PINNED.items():
        path = ROOT / relative
        if not path.is_file():
            report[name] = {"path": relative, "status": "MISSING"}
        else:
            actual = sha256(path)
            report[name] = {"path": relative, "status": "OK" if actual == expected else "HASH_MISMATCH",
                            **({} if actual == expected else {"expected": expected, "actual": actual})}
    return report


def download(name: str, url: str) -> str:
    relative, expected = PINNED[name]
    target = ROOT / relative
    if target.exists():
        return f"skipped: {relative} already exists (never overwritten)"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".download")
    with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    actual = sha256(temporary)
    if actual != expected:
        return (f"HASH_MISMATCH: kept as {temporary.relative_to(ROOT)} and not used "
                f"(expected {expected}, got {actual}). The upstream file has changed; "
                "check it before using it.")
    temporary.replace(target)
    return f"OK: {relative} downloaded and verified"


def download_encoder() -> str:
    config = json.loads((ROOT / "configs/retrieval_v1.json").read_text(encoding="utf-8"))
    from sentence_transformers import SentenceTransformer

    SentenceTransformer(config["embedding_model"], revision=config["embedding_model_revision"])
    return f"OK: {config['embedding_model']} @ {config['embedding_model_revision']} is in the local Hugging Face cache"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download-all", action="store_true")
    parser.add_argument("--download-unsw", action="store_true")
    parser.add_argument("--download-attack", action="store_true")
    parser.add_argument("--download-encoder", action="store_true")
    parser.add_argument("--download-commands", action="store_true")
    parser.add_argument("--download-rules", action="store_true")
    args = parser.parse_args()
    actions = {}
    if args.download_all or args.download_attack:
        actions["attack_download"] = download("MITRE ATT&CK Enterprise 19.2 (STIX 2.1)", ATTACK_URL)
    if args.download_all or args.download_unsw:
        for name, remote in UNSW_FILES.items():
            actions[name] = download(name, UNSW_URL + remote)
    if args.download_all or args.download_encoder:
        actions["encoder_download"] = download_encoder()
    for key, name in EXAMPLE_FILES.items():
        if args.download_all or getattr(args, f"download_{key}"):
            actions[f"{key}_download"] = download(name, EXAMPLES[f"{key}_url"])
    report = verify()
    print(json.dumps({"actions": actions, "verification": report}, indent=2))
    if report["UNSW-NB15 training partition"]["status"] == "MISSING":
        print("\n" + UNSW_INSTRUCTIONS)
    print("\nOther datasets are only needed for the secondary experiments and are not checked here:\n"
          "  BoT-IoT: https://research.unsw.edu.au/projects/bot-iot-dataset -> data/datasets/bot_iot/raw.zip\n"
          "  ToN-IoT: https://research.unsw.edu.au/projects/toniot-datasets -> "
          "data/datasets/ton_iot/train_test_network.csv\n"
          "  GUIDE (data/datasets/guide/GUIDE_Train.csv), VCDB (data/datasets/vcdb/raw/VCDB-master.zip) and "
          "WitFoo (data/datasets/WitFoo_Precinct6/raw/signals/signals.parquet) are used only by the "
          "earlier alert-severity pilot scripts.")
    sys.exit(0 if all(v["status"] == "OK" or "optional" in name and v["status"] == "MISSING" for name, v in report.items()) else 1)


if __name__ == "__main__":
    main()
