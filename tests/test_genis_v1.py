"""GeNIS with the field names of UNSW-NB15: counts of the last 100 connections, services from ports, and samples that do not overlap."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import evaluate_genis_v1 as genis  # noqa: E402


def recording(count: int) -> pd.DataFrame:
    raw = pd.DataFrame({theirs: np.arange(count, dtype=float) for theirs in genis.RENAMED.values()})
    return raw.assign(Proto=" TCP", State="FIN ", SrcWin=64256.0, DstWin=np.nan, StartTime=range(count), LastTime=range(count, 0, -1), SrcAddr="a", DstAddr=["b", "c"] * (count // 2), Sport=1000,
                      Dport=["80", "0x7ce9"] * (count // 2), BinaryLabel=1, SubCategoryLabel="dos-hulk")


class GenisTests(unittest.TestCase):
    def test_the_last_100_connections_are_counted(self):
        self.assertEqual(genis.last_100(np.array([1, 1, 2, 1])).tolist(), [1, 2, 1, 3])
        self.assertEqual(genis.last_100(np.zeros(250, int)).max(), 100)
        self.assertEqual(genis.last_100(np.array([5, 5, 5]), window=2).tolist(), [1, 2, 2])

    def test_a_recording_gets_the_fields_of_the_classifier(self):
        flows = genis.prepare(recording(6))
        needed = pd.read_csv(genis.UNSW, nrows=1).columns.drop(["id", "label", "attack_cat"]) if genis.UNSW.exists() else []
        self.assertFalse(set(needed) - set(flows))
        self.assertEqual(flows["start"].tolist(), [5, 4, 3, 2, 1, 0])  # in the order in which they ended
        self.assertEqual(flows["service"].tolist(), ["-", "http"] * 3)  # an ICMP code is no port
        self.assertEqual((flows["proto"][0], flows["state"][0], flows["swin"][0], flows["dwin"][0]), ("tcp", "FIN", 255, 0))
        self.assertEqual(flows["ct_src_ltm"].tolist(), [1, 2, 3, 4, 5, 6])
        self.assertEqual(flows["ct_dst_ltm"].tolist(), [1, 1, 2, 2, 3, 3])
        self.assertFalse(flows.isna().any().any())

    def test_the_common_fields_say_nothing_about_the_laboratory(self):
        self.assertFalse(set(genis.COMMON) & {*genis.LABORATORY, *genis.MISSING, "start", "label", "kind"})
        self.assertEqual(len(genis.COMMON), len(set(genis.COMMON)))

    def test_samples_for_learning_and_testing_do_not_overlap(self):
        flows = pd.DataFrame({"label": [0] * 20_000 + [1] * 2_500, "kind": ["benign-user"] * 20_000 + ["dos-udp"] * 2_500})
        learn, test = genis.balanced(flows, 1, 2)
        self.assertEqual((len(learn), len(test), len(set(learn.index) & set(test.index))), (11_250, 11_250, 0))


if __name__ == "__main__":
    unittest.main()
