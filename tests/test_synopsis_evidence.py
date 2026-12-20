import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_synopsis_evidence_v1 as evidence  # noqa: E402


class EffectSizes(unittest.TestCase):
    def test_rank_biserial(self):
        self.assertEqual(evidence.rank_biserial([1, 1, 1], [0, 0.5, 1]), 1.0)  # the tie is dropped
        self.assertEqual(evidence.rank_biserial([0, 0], [1, 0.5]), -1.0)
        self.assertEqual(evidence.rank_biserial([1, 1], [1, 1]), 0.0)
        self.assertAlmostEqual(evidence.rank_biserial([3, 0], [0, 1]), (2 - 1) / 3)

    def test_cohens_h(self):
        self.assertEqual(evidence.cohens_h(0.5, 0.5), 0)
        self.assertAlmostEqual(evidence.cohens_h(1, 0), 3.14159, places=4)


@unittest.skipUnless(all((ROOT / p).is_file() for p in evidence.SOURCES.values()), "needs the saved results")
class SavedTable(unittest.TestCase):
    def test_saved_table_matches_its_sources(self):
        saved = json.loads((evidence.OUT / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["ablation"], json.loads(json.dumps(evidence.ablation_table())))
        self.assertEqual([row["configuration"] for row in saved["ablation"]], ["A1", "A2", "A3", "A4", "A5 (as built)", "A5 (synopsis)"])


if __name__ == "__main__":
    unittest.main()
