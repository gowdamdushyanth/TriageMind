"""Severity round 6: replays count as one attack, the guide gets its border, and the form tells the reviewers nothing it should not."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import severity_round4_v1 as r4  # noqa: E402

BEFORE = r4.PHASE, r4.PACK, r4.OUT, r4.GUIDE_CHANGES
import severity_round6_v1 as r6  # noqa: E402


class Round6Tests(unittest.TestCase):
    def tearDown(self):
        r4.PHASE, r4.PACK, r4.OUT, r4.GUIDE_CHANGES = BEFORE

    def test_importing_the_script_does_not_move_round_4(self):
        code = "import sys; sys.path[:0]=['.','scripts']; import severity_round4_v1 as a; p=a.PACK; import severity_round6_v1; assert a.PACK==p and a.PHASE=='round4'"
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, timeout=60)

    def test_replays_of_an_attack_are_one_attack(self):
        pool = pd.DataFrame([(1, "Exploits", "http", 500_000), (2, "Exploits", "http", 500_900), (3, "Exploits", "pop3", 500_000), (4, "Exploits", "http", 502_000),
                             (5, "Exploits", "http", 700_100)], columns=["id", "attack_cat", "service", "dbytes"])
        known = [("Exploits", "http", 700_000)]  # rated in an earlier round
        self.assertEqual(r6.new_attacks(pool, known)["id"].tolist(), [1, 3, 4])
        self.assertEqual(len(known), 4)

    def test_the_guide_gets_the_border_and_no_expected_level(self):
        r6.configure(47)
        guide = r4.pack.GUIDE_MD
        for old, new in r4.GUIDE_CHANGES:
            self.assertEqual(guide.count(old), 1, old)
            guide = guide.replace(old, new)
        self.assertEqual(guide.count("## High or Critical? Where the border is"), 1)
        self.assertIn("reviewer_1_round6.csv", guide)
        self.assertNotRegex(r6.BORDER, r"\d{3},?\d{3}|expected level|TriageMind")  # no number of bytes, no hint

    def test_the_reading_is_the_one_of_round_5(self):
        self.assertEqual([r6.reading(*x) for x in ((20, 22), (12, 22), (5, 22), (0, 0))],
                         ["supported", "partly supported", "not supported", "no labelled alerts"])


if __name__ == "__main__":
    unittest.main()
