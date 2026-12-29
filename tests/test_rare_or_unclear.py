"""The saved results on rare attack types: the reading follows from the numbers and the fixed rules."""

import json
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]


def saved(name: str) -> dict:
    path = ROOT / "results" / name
    if not path.is_file():
        raise unittest.SkipTest(f"{name} is missing")
    return json.loads(path.read_text(encoding="utf-8"))


class RareAttackResultsTests(unittest.TestCase):
    def test_overlap_and_not_rarity_goes_with_the_misses(self):
        data = saved("rare_or_unclear_v1/summary.json")
        types = [t for part in data["types"].values() for t in part.values()]
        self.assertEqual(len(types), 26)
        link = spearmanr([t["purity"] for t in types], [t["recall"] for t in types])[0]
        self.assertAlmostEqual(link, data["overlap_and_recall"]["purity"]["spearman"], places=9)
        self.assertGreater(data["overlap_and_recall"]["purity"]["ci95"][0], 0)
        self.assertEqual(data["reading"], "unclear names decide")
        for name, mean in data["mean_recall_when_rare"].items():
            self.assertAlmostEqual(mean, float(np.mean([t["recall"] for t in data["types"][name].values()])), places=9)
        self.assertGreaterEqual(data["mean_recall_when_rare"]["ton"], 0.80)

    def test_the_port_is_not_used_for_the_first_name_because_worms_loses_too_much(self):
        data = saved("first_name_with_port_v1/choice.json")
        app, port = (data["training_folds"][w]["f1"] for w in ("app", "port"))
        self.assertLess(min(port[k] - app[k] for k in app), -0.01)
        self.assertGreater(data["differences"]["port minus app"]["value"], 0.01)
        self.assertFalse(data["adopted"] or data["test_file_opened"])
        self.assertFalse((ROOT / "results/first_name_with_port_v1/test_report.json").exists())


if __name__ == "__main__":
    unittest.main()
