"""The test with real errors in Gemini's answers. No request is sent here."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import real_errors_v1 as real  # noqa: E402

ITEMS = ROOT / "results/real_errors_v1/items.csv"


def table(errors: int = 10, good: int = 40) -> pd.DataFrame:
    rows = [{"set": s, "kind": k, "good": g} for s, k in (("new statements", "statement"), ("new steps", "step"), ("read before", "statement")) for g in [False] * errors + [True] * good]
    return pd.DataFrame(rows)


class RealErrorsTests(unittest.TestCase):
    @unittest.skipUnless(ITEMS.is_file(), "the saved items are missing")
    def test_items_are_new_and_the_requests_are_counted(self):
        items = pd.read_csv(ITEMS)
        self.assertEqual(items.groupby(["set", "good"]).size().to_dict(), {("new statements", False): 15, ("new statements", True): 135, ("new steps", False): 22, ("new steps", True): 98,
                                                                           ("read before", False): 14, ("read before", True): 186})
        self.assertEqual({m: len(real.batches(items, m)) for m in real.MODELS}, {"gemini": 18, "gemma": 32})
        new = items[items["set"] != "read before"]
        self.assertFalse(set(new["text"]) & set(items.loc[items["set"] == "read before", "text"]))
        self.assertFalse(new.duplicated(["kind", "text", "cited"]).any())
        for rows in real.batches(items, "gemma"):
            text = real.prompt(items.iloc[rows])
            self.assertEqual(text.startswith("You check next steps"), items.iloc[rows[0]]["kind"] == "step")
            self.assertNotIn("good", text.split("[{")[0])

    def test_rules_for_the_three_readings(self):
        items = table()
        wrong, none = ~items["good"].to_numpy(bool), np.zeros(len(items), bool)
        steps = (items["kind"] == "step").to_numpy()
        found = real.evaluate(items, {"app_words": none, "step_reason": none, "gemini": wrong, "gemma": wrong})
        self.assertTrue(found["1 the app's marks hold on real errors"] and found["2 the reader also reads the steps"])
        self.assertFalse(found["3 gemma is added for statements"] or found["3 gemma is added for steps"])  # nothing is left to find
        found = real.evaluate(items, {"app_words": none, "step_reason": none, "gemini": none, "gemma": wrong & steps})
        self.assertFalse(found["1 the app's marks hold on real errors"] or found["2 the reader also reads the steps"] or found["3 gemma is added for statements"])
        self.assertTrue(found["3 gemma is added for steps"])
        self.assertFalse(real.evaluate(items, {"app_words": none, "step_reason": none, "gemini": none, "gemma": ~none})["3 gemma is added for steps"])  # marks everything

    def test_no_request_without_an_explicit_yes(self):
        with patch.object(sys, "argv", ["real_errors_v1.py", "ask"]), patch.object(real, "OUT", Path("does-not-exist")), self.assertRaises(SystemExit) as stopped:
            real.ask()
        self.assertIn("--live-approved", str(stopped.exception))


if __name__ == "__main__":
    unittest.main()
