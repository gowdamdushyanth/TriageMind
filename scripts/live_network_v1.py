"""TriageMind on a LIVE network for the first time: your own (plan of 28 Dec 2026, before any recording; guide's point 47).

Why      The detector for a new network (src/pipeline/joined_detector.py) was tested on 14 recordings that researchers had made. Whether it works on a real network that is in use was open.
Where    Only on a network and with two devices that belong to the person who runs this. Never on the network of a college or a company without their written permission.
Record   Part 1, "ordinary": the person works as always. Part 2, "test": the person goes on working, and in between this script makes three harmless scans of the person's OWN second device
         (such as a phone): 300 ports quickly, 60 ports slowly, and 100 connections to one port. It only asks whether a port is open. No password is tried, nothing is sent and nothing is changed.
Privacy  Wireshark's dumpcap keeps the first 80 bytes of each packet, not what the packet carries beyond that. The recording is turned into flows at once and then deleted. The flows hold times, sizes and
         numbers instead of addresses. They stay in data/live_network_v1/ (not in git). Only the measures go into results/.
Flows    packets between the same two ends, at most 60 seconds long, as in UNSW-NB15. The six fields every tool records and the seven counts over the last 100 connections.
Truth    a flow of part 2 is an attack if it goes from this computer to the second device while a scan runs. The script writes down when that is.
Measure  as in the app: learn the ordinary traffic of part 1, then 20 typical flows of part 2 get their true answer (from the script's own notes, not from a person). ROC-AUC over the other flows, mean of 10 repeats and the lowest; the share
         of scan flows found and of ordinary flows marked at 0.5; the same with the ordinary traffic alone. Does the app's warning "another network" appear?
Reading  fixed before: "works on this live network" if the mean ROC-AUC is at least 0.85 and the lowest at least 0.70 (the rule used for GeNIS); "partly" if the mean is at least 0.70; otherwise "does not work".
         Too little traffic (fewer than 500 different ordinary flows or fewer than 100 scan flows) gives no result: it is set aside in its own folder, counted, and recorded again.
Limits   One home network, one day, and scans only. A scan is one of the easier attacks to see.

Usage: python scripts/live_network_v1.py run --second-device 192.168.1.23 --minutes 60 --both-devices-are-mine
       python scripts/live_network_v1.py evaluate   -> results/live_network_v1/summary.json (once)
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import random
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.pipeline import joined_detector, network_check, ordinary_traffic  # noqa: E402

FOLDER, OUT = ROOT / "data/live_network_v1", ROOT / "results/live_network_v1"
KEPT_BYTES, LONGEST, SEED, REPEATS, LEAST_SCANS = 80, 60.0, 20261233, 10, 100
PROTOCOLS = {1: "icmp", 2: "igmp", 6: "tcp", 17: "udp", 58: "ipv6-icmp"}
PACKET_FIELDS = ("frame.time_epoch", "frame.len", "ip.src", "ip.dst", "ipv6.src", "ipv6.dst", "ip.proto", "ipv6.nxt", "tcp.srcport", "tcp.dstport", "udp.srcport", "udp.dstport")
SCANS = (("quick scan", 300, 0.02), ("slow scan", 60, 1.5), ("one port again and again", 100, 0.05))  # name, connections, seconds between two


def tool(name: str) -> str:
    found = shutil.which(name) or next((str(p) for p in (Path(r"C:\Program Files\Wireshark") / f"{name}.exe", Path("/usr/bin") / name) if p.is_file()), None)
    if not found:
        raise SystemExit(f"{name} was not found. It comes with Wireshark (https://www.wireshark.org).")
    return found


def own_device(address: str) -> str:
    """The address of the second device, if it can be one: a private address of the same network, not this computer and not everybody."""
    try:
        place = ipaddress.ip_address(address)
    except ValueError:
        raise SystemExit(f"{address!r} is not an IP address.") from None
    if place.version != 4 or not place.is_private or place.is_loopback or place.is_link_local or place.is_multicast or place.is_unspecified or address.endswith((".255", ".0")):
        raise SystemExit("The second device must be your own device in your home network, such as 192.168.1.23.")
    mine = this_computer(address)
    if address == mine:
        raise SystemExit("This is the address of this computer. Please give the address of the second device.")
    if address.rsplit(".", 1)[0] != mine.rsplit(".", 1)[0]:
        raise SystemExit(f"This computer has the address {mine}. The second device must be in the same home network.")
    if address.endswith(".1"):
        raise SystemExit("An address that ends with .1 is usually the router. Please choose your phone or another computer.")
    return mine


def this_computer(address: str) -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:  # nothing is sent; it only asks which address would be used
        s.connect((address, 9))
        return s.getsockname()[0]


def is_there(address: str) -> bool:
    """Does the second device answer in the home network? One ping, then the address book of this computer."""
    subprocess.run(["ping", "-n" if sys.platform == "win32" else "-c", "2", address], capture_output=True, timeout=30)
    known = subprocess.run(["arp", "-a", address] if sys.platform == "win32" else ["ip", "neigh", "show", address], capture_output=True, text=True, timeout=30).stdout
    return re.search(r"([0-9a-f]{2}[:-]){5}[0-9a-f]{2}", known, re.I) is not None


def interface_of(address: str) -> str:
    """The network card with this address, by its name for dumpcap."""
    listed = json.loads(subprocess.run([tool("dumpcap"), "-D", "-M"], capture_output=True, text=True, timeout=30, check=True).stdout)
    for card in listed:
        for name, about in card.items():
            if address in about.get("addrs", []):
                return name
    raise SystemExit(f"No network card with the address {address} was found.")


def scan(target: str, name: str, times: int, pause: float, rng: random.Random) -> dict:
    """Ask the own second device whether ports are open. Nothing is sent over a connection that opens."""
    ports = rng.sample(range(1, 10_000), times) if name != SCANS[2][0] else [rng.choice((80, 443, 8080))] * times
    begin = time.time()
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.25)
            s.connect_ex((target, port))
        time.sleep(pause)
    return {"name": name, "connections": times, "begin": begin, "end": time.time()}


def packets(path: Path) -> pd.DataFrame:
    text = subprocess.run([tool("tshark"), "-n", "-r", str(path), "-T", "fields", "-E", "separator=/t", "-E", "occurrence=f", *(x for f in PACKET_FIELDS for x in ("-e", f))],
                          capture_output=True, text=True, timeout=600, check=True).stdout
    p = pd.read_csv(StringIO(text), sep="\t", header=None, names=PACKET_FIELDS, dtype=str)
    out = pd.DataFrame({"time": p["frame.time_epoch"].astype(float), "bytes": p["frame.len"].astype(int), "src": p["ip.src"].fillna(p["ipv6.src"]), "dst": p["ip.dst"].fillna(p["ipv6.dst"]),
                        "number": pd.to_numeric(p["ip.proto"].fillna(p["ipv6.nxt"]), errors="coerce"),
                        "sport": pd.to_numeric(p["tcp.srcport"].fillna(p["udp.srcport"]), errors="coerce").fillna(0).astype(int),
                        "dport": pd.to_numeric(p["tcp.dstport"].fillna(p["udp.dstport"]), errors="coerce").fillna(0).astype(int)})
    out = out.dropna(subset=["src", "dst", "number"]).sort_values("time", kind="stable").reset_index(drop=True)
    return out.assign(proto=out["number"].astype(int).map(PROTOCOLS).fillna("other")).drop(columns="number")


def flows_of(p: pd.DataFrame) -> pd.DataFrame:
    """Two-way flows of at most 60 seconds. The side that sends the first packet is the source."""
    open_flows, done = {}, []
    for t, size, src, dst, sport, dport, proto in p[["time", "bytes", "src", "dst", "sport", "dport", "proto"]].itertuples(index=False):
        ends = (src, sport), (dst, dport)
        key = (proto, *sorted(ends))
        flow = open_flows.get(key)
        if flow is None or t - flow["start"] > LONGEST:
            if flow is not None:
                done.append(flow)
            flow = open_flows[key] = {"start": t, "last": t, "src": src, "dst": dst, "sport": sport, "dport": dport, "proto": proto, "spkts": 0, "dpkts": 0, "sbytes": 0, "dbytes": 0}
        side = "s" if ends[0] == (flow["src"], flow["sport"]) else "d"
        flow[f"{side}pkts"] += 1
        flow[f"{side}bytes"] += size
        flow["last"] = t
    f = pd.DataFrame([*done, *open_flows.values()]).sort_values("start", kind="stable").reset_index(drop=True)
    f["dur"] = f["last"] - f["start"]
    return counted(f)


def counted(f: pd.DataFrame) -> pd.DataFrame:
    """The seven counts over the last 100 connections, as for GeNIS."""
    from evaluate_genis_v1 import PORTS, last_100  # noqa: PLC0415

    keys = f.assign(service=f["dport"].map(PORTS).fillna("-"))
    for name, fields in {"ct_srv_src": ("service", "src"), "ct_srv_dst": ("service", "dst"), "ct_dst_ltm": ("dst",), "ct_src_ltm": ("src",), "ct_src_dport_ltm": ("src", "dport"),
                         "ct_dst_sport_ltm": ("dst", "sport"), "ct_dst_src_ltm": ("src", "dst")}.items():
        f[name] = last_100(keys.groupby(list(fields)).ngroup().to_numpy())
    return f


def labelled(f: pd.DataFrame, mine: str, target: str, scans: list[dict]) -> pd.Series:
    during = np.zeros(len(f), bool)
    for s in scans:
        during |= f["start"].between(s["begin"] - 0.5, s["end"] + 0.5).to_numpy()
    return pd.Series((during & (f["src"] == mine) & (f["dst"] == target)).astype(int), index=f.index)


def without_addresses(f: pd.DataFrame) -> pd.DataFrame:
    """Neither addresses nor ports nor the time of day are kept."""
    return f.assign(second=(f["start"] - f["start"].min()).round(1)).drop(columns=["src", "dst", "sport", "dport", "start", "last"])


def record(part: str, interface: str, seconds: int, during=None) -> tuple[pd.DataFrame, list[dict]]:
    path = FOLDER / f"{part}.pcapng"
    capture = subprocess.Popen([tool("dumpcap"), "-q", "-i", interface, "-s", str(KEPT_BYTES), "-a", f"duration:{seconds}", "-w", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(2)
        scans = during() if during else []
        capture.wait(timeout=seconds + 60)
        return flows_of(packets(path)), scans
    finally:
        if capture.poll() is None:
            capture.terminate()
            capture.wait(timeout=10)
        path.unlink(missing_ok=True)  # made by this script a moment ago


def run(target: str, minutes: int) -> None:
    if (FOLDER / "test.csv").exists():
        raise SystemExit(f"A recording exists already in {FOLDER}.")
    if minutes < 15:
        raise SystemExit("Please record at least 15 minutes, better 60.")
    mine = own_device(target)
    if not is_there(target):
        raise SystemExit("The second device does not answer. Wake it up, check that it is in the same WiFi, and look up its address again.")
    interface, second, rng = interface_of(mine), minutes * 20, random.Random(SEED)
    FOLDER.mkdir(parents=True, exist_ok=True)
    print(f"Part 1: please work as always for {minutes - minutes // 3} minutes. Nothing is scanned.", flush=True)
    ordinary, _ = record("ordinary", interface, minutes * 60 - second)
    print(f"Part 2: go on working for {minutes // 3} minutes. The script scans your second device three times.", flush=True)

    def three_scans() -> list[dict]:
        found, begin = [], time.time()
        for i, (name, times, pause) in enumerate(SCANS):
            time.sleep(max(0.0, begin + second * (0.15 + 0.3 * i) - time.time()))
            found.append(scan(target, name, times, pause, rng))
            print(f"  {name} finished", flush=True)
        return found

    test, scans = record("test", interface, second, three_scans)
    test["label"] = labelled(test, mine, target, scans)
    save(ordinary, test, scans, minutes)


def save(ordinary: pd.DataFrame, test: pd.DataFrame, scans: list[dict], minutes: int) -> Path:
    try:
        enough = len(joined_detector.recording(ordinary)) > 0 and int(test["label"].sum()) >= LEAST_SCANS
    except ValueError:
        enough = False
    earlier = len(list(FOLDER.glob("too_small_*")))
    folder = FOLDER if enough else FOLDER / f"too_small_{earlier + 1}"
    folder.mkdir(parents=True, exist_ok=True)
    without_addresses(ordinary).to_csv(folder / "ordinary.csv", index=False)
    without_addresses(test).to_csv(folder / "test.csv", index=False)
    (folder / "about.json").write_text(json.dumps({"date": datetime.now().date().isoformat(), "minutes": minutes, "too_small_before": earlier, "scans": [{k: s[k] for k in ("name", "connections")} for s in scans]}, indent=2), encoding="utf-8")
    print(f"Saved without addresses: {len(ordinary):,} ordinary flows, {len(test):,} flows in part 2, {int(test['label'].sum()):,} of them scans. The recordings were deleted.")
    print("Next: python scripts/live_network_v1.py evaluate" if enough else "This is too little traffic for a result. Please record again, for longer.")
    return folder


def measures(ordinary: pd.DataFrame, test: pd.DataFrame) -> dict:
    from sklearn.metrics import roc_auc_score  # noqa: PLC0415

    known, flows = joined_detector.recording(ordinary), joined_detector.with_counts(test)
    truth, runs = test.loc[flows.index, "label"].to_numpy() == 1, []
    if truth.sum() < LEAST_SCANS:
        raise SystemExit(f"Only {int(truth.sum())} scan flows were recorded. Please record again.")
    flows = flows.reset_index(drop=True)
    for repeat in range(REPEATS):
        asked = joined_detector.flows_to_ask(known, flows, seed=repeat)
        chance, rest = joined_detector.attack_chances(known, flows, {i: bool(truth[i]) for i in asked}, seed=repeat), np.setdiff1d(np.arange(len(flows)), asked)
        chance = np.full(len(flows), 0.5) if chance is None else chance
        runs.append({"scans_among_the_20": int(truth[asked].sum()), "roc_auc": float(roc_auc_score(truth[rest], chance[rest])), "scans_found": float((chance[rest] >= 0.5)[truth[rest]].mean()),
                     "ordinary_marked": float((chance[rest] >= 0.5)[~truth[rest]].mean())})
    mean = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    lowest = min(r["roc_auc"] for r in runs)
    alone, limit = ordinary_traffic.how_unusual(ordinary_traffic.recording(ordinary[list(ordinary_traffic.FIELDS)]), flows)  # the six fields, as the app had them that day
    settings = json.loads((ROOT / "configs/network_check_v1.json").read_text(encoding="utf-8"))
    odd = network_check.load(settings, ROOT).unfamiliar(flows)
    return {"ordinary_flows": len(known), "test_flows": len(flows), "scan_flows": int(truth.sum()), "with_20_answers": {**mean, "roc_auc_lowest": lowest, "repeats": runs},
            "ordinary_traffic_alone": {"roc_auc": float(roc_auc_score(truth, alone)), "scans_above_the_limit": float((alone > limit)[truth].mean()), "ordinary_above_the_limit": float((alone > limit)[~truth].mean())},
            "warning_for_another_network": {"unfamiliar_flows": float(np.mean(odd)), "warned": bool(network_check.file_warning(odd, settings["file_share"], settings["file_at_least"]))},
            "reading": "works on this live network" if mean["roc_auc"] >= 0.85 and lowest >= 0.70 else "partly" if mean["roc_auc"] >= 0.70 else "does not work"}


def evaluate() -> None:
    if OUT.exists():
        raise SystemExit("Already evaluated.")
    found = measures(pd.read_csv(FOLDER / "ordinary.csv"), pd.read_csv(FOLDER / "test.csv"))
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps({"experiment": "live_network_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"),
                                                  "recording": json.loads((FOLDER / "about.json").read_text(encoding="utf-8")), **found}, indent=2), encoding="utf-8")
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("run", "evaluate"))
    parser.add_argument("--second-device", default="")
    parser.add_argument("--minutes", type=int, default=60)
    parser.add_argument("--both-devices-are-mine", action="store_true")
    given = parser.parse_args()
    if given.action == "evaluate":
        evaluate()
    elif not given.both_devices_are_mine:
        raise SystemExit("Only for your own network and your own two devices. If that is so, add --both-devices-are-mine")
    else:
        run(given.second_device, given.minutes)
