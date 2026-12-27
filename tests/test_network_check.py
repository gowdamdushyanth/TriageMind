"""The check for flows that do not look like the training data, on made-up flows."""

import ast
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.model_file import record_model
from src.pipeline.network_check import METHODS, NetworkCheck, file_warning, load, shape


def flows(n: int, packets: float, size: float, proto: str = "tcp", seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sent, back = rng.poisson(packets, n) + 1, rng.poisson(packets, n) + 1
    return pd.DataFrame({"proto": proto, "dur": rng.uniform(.1, 1, n), "spkts": sent, "dpkts": back,
                         "sbytes": sent * rng.uniform(.8, 1.2, n) * size, "dbytes": back * rng.uniform(.8, 1.2, n) * size})


class NetworkCheckTests(unittest.TestCase):
    def test_every_method_finds_very_different_flows(self):
        for method in METHODS:
            with self.subTest(method):
                check = NetworkCheck(method).fit(flows(2000, 10, 100))
                check.cutoff = float(np.quantile(check.score(flows(1000, 10, 100, seed=2)), .99))
                self.assertLess(check.unfamiliar(flows(1000, 10, 100, seed=3)).mean(), .05)
                self.assertGreater(check.unfamiliar(flows(200, 500, 1400, seed=4)).mean(), .95)

    def test_an_unknown_protocol_is_always_unfamiliar(self):
        for method in METHODS:
            check = NetworkCheck(method).fit(flows(500, 10, 100))
            check.cutoff = 1e9
            self.assertTrue(check.unfamiliar(flows(5, 10, 100, proto="new")).all())

    def test_the_file_rule_needs_a_count_and_a_share(self):
        few = np.array([True] * 2 + [False] * 8)
        self.assertFalse(file_warning(few, .1, 3))
        self.assertTrue(file_warning(np.array([True] * 3 + [False] * 7), .3, 3))
        self.assertFalse(file_warning(np.array([True] * 3 + [False] * 97), .1, 3))
        self.assertFalse(file_warning(np.array([], bool), .1, 3))

    def test_a_flow_without_packets_back_has_a_shape(self):
        frame = flows(1, 5, 60).assign(dpkts=0, dbytes=0, dur=0)
        self.assertTrue(np.isfinite(shape(frame)).all())

    def test_a_cutoff_is_needed(self):
        with self.assertRaises(ValueError):
            NetworkCheck("range").fit(flows(50, 5, 60)).unfamiliar(flows(1, 5, 60))

    def test_a_changed_or_unrecorded_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path, settings = Path(folder, "check.joblib"), {"model": "check.joblib"}
            self.assertIsNone(load(settings, Path(folder)))
            joblib.dump(NetworkCheck("range").fit(flows(50, 5, 60)), path)
            with self.assertRaisesRegex(ValueError, "No SHA-256"):
                load(settings, Path(folder))
            record_model(path)
            self.assertIsInstance(load(settings, Path(folder)), NetworkCheck)
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "not the recorded one"):
                load(settings, Path(folder))


class LoadingTests(unittest.TestCase):
    def test_no_part_of_the_program_opens_a_model_without_the_hash_check(self):
        root = Path(__file__).resolve().parents[1]
        for path in [*(root / "app").rglob("*.py"), *(root / "src").rglob("*.py")]:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            opens = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                     and (n.value.id, n.attr) in {("joblib", "load"), ("pickle", "load"), ("pickle", "loads"), ("torch", "load")}]
            self.assertLessEqual(len(opens), 1 if path.name == "model_file.py" else 0, f"{path.name}: use src/model_file.py, lines {opens}")


if __name__ == "__main__":
    unittest.main()
