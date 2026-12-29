import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.pipeline import ordinary_traffic as o


def flows(count: int, seed: int, busy: float = 1.0) -> pd.DataFrame:
    """Short web visits; ``busy`` multiplies their packets and bytes."""
    rng = np.random.default_rng(seed)
    packets = rng.integers(4, 30, count) * busy
    return pd.DataFrame({"proto": rng.choice(["tcp", "udp"], count), "dur": rng.gamma(2, .3, count), "spkts": packets, "dpkts": packets + rng.integers(0, 5, count),
                         "sbytes": packets * rng.integers(60, 300, count), "dbytes": packets * rng.integers(200, 900, count)})


class TestHowUnusual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.known = flows(300, 9, busy=20).assign(dpkts=0, dbytes=0)

    def test_strange_flows_come_first_and_values_stay_between_0_and_1(self):
        usual, strange = flows(60, 2), flows(60, 3, busy=500).assign(dpkts=0, dbytes=0)
        values, limit = o.how_unusual(flows(600, 1), pd.concat([usual, strange]), self.known)
        self.assertGreater(values[60:].min(), np.median(values[:60]))
        self.assertTrue((values[60:] > limit).mean() > 0.9)
        self.assertTrue((values[:60] > limit).mean() < 0.2)
        self.assertTrue(((values >= 0) & (values <= 1)).all())

    def test_the_same_input_gives_the_same_values(self):
        first, second = (o.how_unusual(flows(500, 1), flows(20, 4), self.known) for _ in range(2))
        np.testing.assert_array_equal(first[0], second[0])
        self.assertEqual(first[1], second[1])

    def test_a_protocol_that_never_occurred_is_unusual(self):
        odd = flows(20, 5).assign(proto="gre")
        values, _ = o.how_unusual(flows(600, 1), pd.concat([flows(20, 5), odd]), self.known)
        self.assertGreater(values[20:].mean(), values[:20].mean())


    def test_the_counts_show_what_one_flow_cannot(self):
        calm, scan = (flows(60, 2).assign(**dict.fromkeys(o.COUNTS, n)) for n in (2, 60))
        ordinary, alerts = flows(600, 1).assign(**dict.fromkeys(o.COUNTS, 2)), pd.concat([calm, scan])
        values, limit = o.how_unusual(ordinary, alerts, self.known)
        self.assertGreater(values[60:].min(), np.median(values[:60]))
        without, _ = o.how_unusual(ordinary, alerts, self.known, counts=False)
        np.testing.assert_allclose(without[:60], without[60:])  # the six fields are the same
        six = [f[list(o.FIELDS)] for f in (ordinary, alerts)]
        np.testing.assert_array_equal(without, o.how_unusual(*six, self.known)[0])  # files without counts give what they gave before


class TestRecording(unittest.TestCase):
    def test_a_recording_keeps_the_counts_if_it_has_them(self):
        self.assertTrue(o.has_counts(o.recording(flows(600, 1).assign(**dict.fromkeys(o.COUNTS, 2)))))
        self.assertEqual(list(o.recording(flows(600, 1)).columns), list(o.FIELDS))

    def test_copies_and_broken_rows_do_not_count(self):
        good = flows(o.LEAST, 1)
        broken = flows(5, 2).assign(dur=-1.0)
        self.assertEqual(len(o.recording(pd.concat([good, good, broken]))), o.LEAST)
        with self.assertRaisesRegex(ValueError, "At least 500"):
            o.recording(pd.concat([flows(100, 1)] * 10))

    def test_missing_fields_are_named(self):
        with self.assertRaisesRegex(ValueError, "Missing: dbytes"):
            o.recording(flows(600, 1).drop(columns="dbytes"))

    def test_a_large_recording_is_cut_to_the_tested_size(self):
        self.assertEqual(len(o.recording(flows(o.MOST + 700, 1))), o.MOST)

    def test_ready_needs_the_file_of_known_attacks(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(o, "KNOWN_ATTACKS", Path(folder, "known.csv")):
            self.assertFalse(o.ready())
            flows(3, 1).to_csv(o.KNOWN_ATTACKS, index=False)
            self.assertTrue(o.ready())


if __name__ == "__main__":
    unittest.main()
