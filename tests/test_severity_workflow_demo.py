"""Tests for the Review 2 severity demonstration scripts and the band edges they rely on."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_severity_workflow_demo_v1 as demo  # noqa: E402
from src.evaluation.flow_studies import (  # noqa: E402
    check_severity_form,
    final_labels,
    parse_severity_form,
    severity_agreement,
    split_dev_test,
)
from src.risk.risk_model import severity_band  # noqa: E402

CASES = [f"SEV-TEST{i:06d}" for i in range(120)]


class TestBandEdges(unittest.TestCase):
    def test_just_below_each_threshold_stays_in_lower_band(self):
        self.assertEqual(severity_band(0.0), "Low")
        self.assertEqual(severity_band(0.2499999), "Low")
        self.assertEqual(severity_band(0.4999999), "Medium")
        self.assertEqual(severity_band(0.7499999), "High")
        self.assertEqual(severity_band(1.0), "Critical")


class TestSyntheticDemonstrationData(unittest.TestCase):
    def test_deterministic_for_a_seed(self):
        self.assertEqual(demo.synthetic_forms(CASES, seed=7), demo.synthetic_forms(CASES, seed=7))
        self.assertNotEqual(demo.synthetic_forms(CASES, seed=7), demo.synthetic_forms(CASES, seed=8))

    def test_every_row_is_labelled_synthetic(self):
        form_a, form_b = demo.synthetic_forms(CASES)
        for form, reviewer in ((form_a, "SYNTHETIC-DEMO-A"), (form_b, "SYNTHETIC-DEMO-B")):
            self.assertEqual({row["reviewer_id"] for row in form}, {reviewer})
            self.assertTrue(all(row["rationale"] == demo.ROW_TEXT for row in form))
            self.assertIn("not a human rating", demo.ROW_TEXT)
        self.assertIn("SYNTHETIC DEMONSTRATION", demo.BANNER)

    def test_synthetic_forms_pass_the_real_checker_and_parser(self):
        form_a, form_b = demo.synthetic_forms(CASES)
        for form in (form_a, form_b):
            self.assertEqual(check_severity_form(form, CASES)["errors"], [])
        r1, r2 = parse_severity_form(form_a, "a"), parse_severity_form(form_b, "b")
        summary, queue = severity_agreement(r1, r2)
        self.assertEqual(summary["cases"], len(CASES))
        self.assertGreater(len(queue), 0)

    def test_synthetic_adjudication_resolves_every_disagreement(self):
        form_a, form_b = demo.synthetic_forms(CASES)
        r1, r2 = parse_severity_form(form_a, "a"), parse_severity_form(form_b, "b")
        _, queue = severity_agreement(r1, r2)
        rows = demo.synthetic_adjudication(queue, CASES)
        adjudicated = [row for row in rows if row["adjudicator_id"]]
        self.assertEqual({row["case_id"] for row in adjudicated}, {q["case_id"] for q in queue})
        self.assertTrue(all(row["adjudicator_id"] == "SYNTHETIC-DEMO-ADJUDICATOR" for row in adjudicated))
        labels = final_labels(r1, r2, rows)
        self.assertEqual(set(labels), set(CASES))
        dev, test = split_dev_test({c: v for c, v in labels.items() if v is not None})
        self.assertFalse(set(dev) & set(test))


class TestAdjudicationSheet(unittest.TestCase):
    def test_sheet_pairs_both_rationales_for_each_disagreement_only(self):
        import evaluate_flow_human_study_v1 as evaluator

        form_a, form_b = demo.synthetic_forms(CASES)
        form_b[0].update(evidence_sufficiency="SUFFICIENT", severity="Critical" if form_a[0]["severity"] != "Critical" else "Low",
                         rationale="reason B")
        form_a[0]["rationale"] = "reason A"
        _, queue = severity_agreement(parse_severity_form(form_a, "a"), parse_severity_form(form_b, "b"))
        sheet = evaluator.adjudication_sheet(queue, {1: form_a, 2: form_b})
        self.assertEqual([row["case_id"] for row in sheet], [q["case_id"] for q in queue])
        first = next(row for row in sheet if row["case_id"] == CASES[0])
        self.assertEqual((first["reviewer_1_rationale"], first["reviewer_2_rationale"]), ("reason A", "reason B"))
        self.assertNotIn("reviewer_id", " ".join(first))


class TestDemonstrationIsolation(unittest.TestCase):
    def test_output_outside_demo_folder_is_refused(self):
        for target in ("data/human_study_v1/severity_v2_main300/returned/x.csv", "configs/flow_risk_v1.json",
                       "results/human_study_v1/severity_main/x.json", "results/severity_workflow_demo_v1_other/x"):
            with self.assertRaises(ValueError):
                demo.assert_demo_output(ROOT / target)
        self.assertTrue(str(demo.assert_demo_output(demo.DEMO_ROOT / "run_x" / "a.json")).endswith("a.json"))

    def test_synthetic_ids_never_match_a_human_pack_form_header_reviewer(self):
        self.assertTrue(all(reviewer.startswith("SYNTHETIC-DEMO") for reviewer in demo.SYNTHETIC_IDS))


if __name__ == "__main__":
    unittest.main()
