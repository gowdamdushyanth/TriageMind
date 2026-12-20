"""The independent 150-flow severity test: blinding, labels and refusals. Ratings here are invented and stay in a temp folder."""

import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import severity_fresh150_v1 as study  # noqa: E402

LEVELS = ("Low", "Medium", "High", "Critical")


class FinalLabelTests(unittest.TestCase):
    def test_median_and_missing_evidence(self):
        for votes, expected in ((("Low", "High", "Medium"), "Medium"), (("Low", "Critical", "Critical"), "Critical"),
                                (("Low", None, "Low"), "Low"), (("Low", None, "High"), "High"),
                                (("Low", "Medium", None), None), (("Low", None, None), None), ((None, None, "Low"), None)):
            self.assertEqual(study.final_label(*votes), expected, votes)

    def test_wilson(self):
        low, high = study.wilson(8, 10)
        self.assertAlmostEqual(low, 0.4902, places=3)
        self.assertAlmostEqual(high, 0.9433, places=3)
        self.assertIsNone(study.wilson(0, 0))


@unittest.skipUnless((study.PACK / "PRIVATE_key.csv").exists(), "local review pack not present")
class StudyFlowTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp())
        pack = self.temp / "pack"
        (pack / "returned").mkdir(parents=True)
        for name in ("PRIVATE_key.csv", "manifest.json"):
            shutil.copy(study.PACK / name, pack / name)
        for patch in (mock.patch.object(study, "PACK", pack), mock.patch.object(study, "OUT", self.temp / "out")):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(shutil.rmtree, self.temp, True)
        self.cases = list(study.key().index)

    def write(self, slot, answers, reviewer=None):
        with study.returned(slot).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case_id", "reviewer_id", "evidence_sufficiency", "severity", "rater_confidence", "main_factor", "rationale"])
            for case, level in answers.items():
                writer.writerow([case, reviewer or f"T{slot}", "SUFFICIENT" if level else "INSUFFICIENT", level or "", "HIGH", "", "invented"])

    def test_new_flows_were_never_rated(self):
        rated = {int(r["official_test_id"]) for p in study.RATED for r in study.read_csv(p)}
        new = set(study.key()["official_test_id"])
        self.assertEqual(len(new), 150)
        self.assertFalse(new & rated)

    def test_refuses_shared_reviewer_id_and_missing_files(self):
        with self.assertRaises(SystemExit):
            study.first_two()
        self.write(1, dict.fromkeys(self.cases, "Low"), "same")
        self.write(2, dict.fromkeys(self.cases, "Low"), "same")
        with self.assertRaises(SystemExit):
            study.first_two()

    def test_whole_study_with_invented_ratings(self):
        rng = np.random.default_rng(1)
        one = {c: LEVELS[rng.integers(4)] for c in self.cases}
        two = {c: (LEVELS[rng.integers(4)] if i % 5 == 0 else one[c]) for i, c in enumerate(self.cases)}
        two[self.cases[1]] = None
        self.write(1, one)
        self.write(2, two)
        disputed = study.first_two()[2]
        study.third()
        page = next((study.PACK / "reviewer_3").glob("*.html")).read_text(encoding="utf-8")
        self.assertTrue(all(c in page for c in disputed))
        self.assertFalse([c for c in self.cases if c not in disputed and c in page])
        self.assertNotIn("invented", page)
        self.write(3, dict.fromkeys(disputed, "Medium"))
        stub = {k: np.arange(len(self.cases)) % 4 for k in ("v3", "v2", "initial", "always_low")}
        with mock.patch.object(study, "predict", lambda cases: {k: v[:len(cases)] for k, v in stub.items()}):
            summary = study.evaluate()
            self.assertEqual(summary["labelled"], 150)
            self.assertEqual(summary["rated_by_r3"], len(disputed))
            with self.assertRaises(SystemExit):
                study.evaluate()

    def test_refuses_changed_model(self):
        path = study.PACK / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["frozen_sha256"]["configs/flow_risk_v3.json"] = "0"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "no longer an independent test"):
            study.evaluate()


if __name__ == "__main__":
    unittest.main()
