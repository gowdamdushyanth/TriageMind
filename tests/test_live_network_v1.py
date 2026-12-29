"""The live-network test, rehearsed with made-up packets. Nothing is recorded and nothing is sent."""

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import live_network_v1 as live  # noqa: E402

ME, PHONE, WEB = "192.168.1.10", "192.168.1.23", "203.0.113."


def packet(t, src, sport, dst, dport, size, proto="tcp"):
    return {"time": t, "bytes": size, "src": src, "dst": dst, "sport": sport, "dport": dport, "proto": proto}


def ordinary(rng, count, begin=0.0):
    rows = []
    for i in range(count):
        t, port, web = begin + i * 1.0, 20_000 + i, WEB + str(rng.integers(1, 200))
        name = rng.random() < 0.4
        for _ in range(1 if name else int(rng.integers(4, 40))):
            rows += [packet(t, ME, port, web, 53 if name else 443, int(rng.integers(60, 600)), "udp" if name else "tcp"),
                     packet(t + 0.02, web, 53 if name else 443, ME, port, int(rng.integers(80, 1500)), "udp" if name else "tcp")]
            t += float(rng.random())
    return rows


def frame(rows):
    return pd.DataFrame(rows).sort_values("time", kind="stable").reset_index(drop=True)


class LiveNetworkTests(unittest.TestCase):
    def test_flows_have_two_directions_and_at_most_60_seconds(self):
        f = live.flows_of(frame([packet(0, ME, 5, WEB + "1", 443, 100), packet(1, WEB + "1", 443, ME, 5, 900), packet(2, ME, 5, WEB + "1", 443, 50), packet(70, ME, 5, WEB + "1", 443, 40)]))
        self.assertEqual(f[["src", "dport", "spkts", "dpkts", "sbytes", "dbytes", "dur"]].values.tolist(), [[ME, 443, 2, 1, 150, 900, 2.0], [ME, 443, 1, 0, 40, 0, 0.0]])
        self.assertEqual(f["ct_dst_ltm"].tolist(), [1, 2])

    def test_only_the_own_scan_is_an_attack(self):
        f = pd.DataFrame({"src": [ME, ME, PHONE, ME], "dst": [PHONE, WEB + "1", ME, PHONE], "start": [10.0, 10.0, 10.0, 99.0]})
        self.assertEqual(live.labelled(f, ME, PHONE, [{"begin": 9, "end": 12}]).tolist(), [1, 0, 0, 0])

    def test_nothing_that_names_a_device_or_a_place_is_saved(self):
        saved = live.without_addresses(live.flows_of(frame(ordinary(np.random.default_rng(1), 30))))
        self.assertFalse({"src", "dst", "sport", "dport", "start", "last"} & set(saved))
        self.assertNotIn("192.168", saved.to_csv())

    def test_only_an_own_device_in_the_home_network(self):
        with patch.object(live, "this_computer", return_value=ME):
            self.assertEqual(live.own_device(PHONE), ME)
            for wrong in ("8.8.8.8", "127.0.0.1", "192.168.1.255", "192.168.1.1", "192.168.7.23", ME, "phone"):
                with self.subTest(wrong), self.assertRaises(SystemExit):
                    live.own_device(wrong)

    def test_whole_run_on_made_up_traffic_and_too_little_traffic(self):
        rng = np.random.default_rng(3)
        first = live.flows_of(frame(ordinary(rng, 900)))
        scans = [packet(300 + i * 0.02, ME, 50_000 + i, PHONE, 1 + i * 7, 66) for i in range(300)]
        second = live.flows_of(frame(ordinary(rng, 600) + scans))
        times = [{"name": "quick scan", "connections": 300, "begin": 300.0, "end": 306.0}]
        second["label"] = live.labelled(second, ME, PHONE, times)
        with tempfile.TemporaryDirectory() as place, patch.object(live, "FOLDER", Path(place)), patch("builtins.print"):
            self.assertEqual(live.save(first, second, times, 60), Path(place))
            with patch.object(live, "REPEATS", 2):
                found = live.measures(pd.read_csv(Path(place) / "ordinary.csv"), pd.read_csv(Path(place) / "test.csv"))
            self.assertEqual(live.save(first.head(50), second, times, 60).name, "too_small_1")
        self.assertEqual(found["scan_flows"], 300)
        self.assertGreater(found["with_20_answers"]["roc_auc"], 0.9)

    def test_packets_are_read_from_a_recording(self):
        try:
            live.tool("tshark")
        except SystemExit:
            self.skipTest("tshark is not installed")
        ip = lambda a: bytes(int(x) for x in a.split("."))  # noqa: E731
        tcp = struct.pack(">HHIIBBHHH", 5555, 443, 0, 0, 0x50, 2, 1024, 0, 0)
        data = b"\2" * 6 + b"\4" * 6 + b"\x08\0" + struct.pack(">BBHHHBBH", 0x45, 0, 40, 1, 0, 64, 6, 0) + ip(ME) + ip(WEB + "1") + tcp
        with tempfile.TemporaryDirectory() as place:
            path = Path(place) / "made_up.pcap"
            path.write_bytes(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 80, 1) + struct.pack("<IIII", 1000, 500_000, len(data), 1400) + data)
            p = live.packets(path)
        self.assertEqual(p.values.tolist(), [[1000.5, 1400, ME, WEB + "1", 5555, 443, "tcp"]])


if __name__ == "__main__":
    unittest.main()
