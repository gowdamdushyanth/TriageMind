"""The fresh recording of the live home network: the readings, tried with made-up flows, and the saved result."""

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]
import live_network_v1 as first  # noqa: E402

KEPT = first.FOLDER, first.SEED
import live_network_v2 as second  # noqa: E402

first.FOLDER, first.SEED = KEPT  # the import points the shared recorder to the second folder; other tests need the first one
from test_joined_detector import traffic  # noqa: E402


class SecondRecording(unittest.TestCase):
    def test_a_clear_attack_works(self):
        test, bad = traffic(150, 50, 2, counts=True)
        with mock.patch.object(first, "REPEATS", 2):
            found = second.measures(traffic(700, 0, 1, counts=True)[0], test.assign(label=bad.astype(int)))
        self.assertEqual((found["test_flows"], found["scan_flows"], len(found["with_20_answers"]["repeats"])), (200, 50, 2))
        self.assertEqual(found["reading"]["method"], "works")

    def test_shares_are_of_their_own_group(self):
        self.assertEqual(second.share(np.array([True, True, False, True]), np.array([True, True, False, False])), {"scans_marked": 1.0, "ordinary_marked": 0.5})

    def test_the_saved_result_is_reported_as_it_is(self):
        saved = json.loads((ROOT / "results/live_network_v2/summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["reading"], {"method": "works", "learned limit": "not confirmed", "counts without answers": "confirmed"})
        marks = saved["with_20_answers"]["learned_limit"]
        self.assertEqual((round(marks["scans_marked"], 3), round(marks["ordinary_marked"], 3)), (0.964, 0.044))  # the numbers on the pages


if __name__ == "__main__":
    unittest.main()
