"""Tests for the human-study analysis code. All ratings here are SYNTHETIC fixtures, not study data."""

import unittest

from src.evaluation.flow_studies import (
    IncompleteAnnotationError,
    final_labels,
    evaluate_severity_model,
    fit_weights_and_thresholds,
    fit_weights_and_thresholds_joint,
    paired_reciprocal_rank_test,
    parse_relevance_form,
    parse_severity_form,
    relevance_study,
    relevance_study_single_rater,
    severity_agreement,
    split_dev_test,
)


def form(rows, reviewer):
    return [{"case_id": c, "reviewer_id": reviewer, "evidence_sufficiency": s, "severity": v, "rater_confidence": "", "rationale": ""}
            for c, s, v in rows]


class TestSeverityStudy(unittest.TestCase):
    def test_blank_forms_are_refused(self):
        with self.assertRaises(IncompleteAnnotationError):
            parse_severity_form([{"case_id": "A", "reviewer_id": "", "evidence_sufficiency": "", "severity": ""}], "r1")

    def test_same_reviewer_twice_refused(self):
        r = parse_severity_form(form([("A", "SUFFICIENT", "Low")], "x"), "r")
        with self.assertRaises(ValueError):
            severity_agreement(r, r)

    def test_agreement_queue_and_adjudication(self):
        r1 = parse_severity_form(form([("A", "SUFFICIENT", "Low"), ("B", "SUFFICIENT", "High"), ("C", "INSUFFICIENT", "")], "x"), "r1")
        r2 = parse_severity_form(form([("A", "SUFFICIENT", "Low"), ("B", "SUFFICIENT", "Critical"), ("C", "INSUFFICIENT", "")], "y"), "r2")
        summary, queue = severity_agreement(r1, r2)
        self.assertEqual(summary["both_sufficient"], 2)
        self.assertEqual([q["case_id"] for q in queue], ["B"])
        with self.assertRaises(IncompleteAnnotationError):
            final_labels(r1, r2, [])
        labels = final_labels(r1, r2, [{"case_id": "B", "adjudicator_id": "g", "final_severity": "High", "final_sufficiency": "SUFFICIENT"}])
        self.assertEqual(labels, {"A": "Low", "B": "High", "C": None})

    def test_split_is_stratified_and_disjoint(self):
        labels = {f"c{i}": ["Low", "Medium", "High", "Critical"][i % 4] for i in range(40)}
        dev, test = split_dev_test(labels)
        self.assertFalse(set(dev) & set(test))
        self.assertEqual(len(dev), 20)

    def test_fitting_uses_only_given_cases(self):
        components = {f"c{i}": [i / 10, i / 10, 0, 0, 0] for i in range(10)}
        truth = {f"c{i}": ("Low" if i < 3 else "Medium" if i < 5 else "High" if i < 8 else "Critical") for i in range(10)}
        fitted = fit_weights_and_thresholds(components, truth, list(components), step=0.25)
        self.assertAlmostEqual(sum(fitted["weights"].values()), 1.0)
        self.assertEqual(len(fitted["thresholds"]), 3)

    def test_joint_fit_recovers_a_rule_the_sequential_fit_misses(self):
        # The label depends only on the 3rd component, with bands unlike 0.25/0.50/0.75.
        components = {f"c{i}": [1.0, 1.0, i / 40, 0.0, 0.0] for i in range(40)}
        truth = {c: ("Low" if v[2] < 0.10 else "Medium" if v[2] < 0.20 else "High" if v[2] < 0.30 else "Critical")
                 for c, v in components.items()}
        joint = fit_weights_and_thresholds_joint(components, truth, list(components), weight_step=0.5, threshold_step=0.05)
        self.assertEqual(joint["development_macro_f1"], 1.0)
        self.assertGreater(joint["weights"]["E_X"], 0.0)
        self.assertAlmostEqual(sum(joint["weights"].values()), 1.0)
        check = evaluate_severity_model(components, truth, list(components), joint["weights"], joint["thresholds"])
        self.assertEqual(check["accuracy"], 1.0)  # the vectorised score agrees with severity_metrics
        sequential = fit_weights_and_thresholds(components, truth, list(components), step=0.5)
        self.assertLess(sequential["development_macro_f1"], 1.0)

    def test_balanced_accuracy_objective_is_mean_class_recall_of_the_chosen_rule(self):
        values = [0.02 * i for i in range(20)] + [0.40 + 0.02 * i for i in range(10)] + [0.52, 0.56, 0.62, 0.66]
        labels = ["Low"] * 20 + ["Medium"] * 10 + ["High"] * 4
        components = {f"c{i}": [v, 0.0, 0.0, 0.0, 0.0] for i, v in enumerate(values)}
        truth = dict(zip(components, labels))
        cases = list(components)
        fits = {o: fit_weights_and_thresholds_joint(components, truth, cases, weight_step=0.5, threshold_step=0.02,
                                                    objective=o) for o in ("macro_f1", "balanced_accuracy")}
        checks = {o: evaluate_severity_model(components, truth, cases, f["weights"], f["thresholds"]) for o, f in fits.items()}
        recalls = checks["balanced_accuracy"]["recall_by_class"]
        self.assertAlmostEqual(fits["balanced_accuracy"]["development_objective"],
                               (recalls["Low"] + recalls["Medium"] + recalls["High"]) / 3)
        self.assertAlmostEqual(fits["macro_f1"]["development_objective"], fits["macro_f1"]["development_macro_f1"])
        self.assertAlmostEqual(fits["macro_f1"]["development_macro_f1"], checks["macro_f1"]["macro_f1_over_present_classes"])
        self.assertGreaterEqual(checks["balanced_accuracy"]["high_recall"], checks["macro_f1"]["high_recall"])
        with self.assertRaises(ValueError):
            fit_weights_and_thresholds_joint(components, truth, cases, objective="accuracy")


class TestRelevanceStudy(unittest.TestCase):
    def test_metrics_per_condition(self):
        rows = [{"item_id": str(i), "case_id": c, "technique_id": t, "reviewer_id": r, "relevance": v}
                for i, (c, t, v) in enumerate([("A", "T1", "2"), ("A", "T2", "0"), ("B", "T3", "1"), ("B", "T4", "0")])
                for r in ["x"]]
        r1 = parse_relevance_form(rows, "r1")
        r2 = parse_relevance_form([{**row, "reviewer_id": "y"} for row in rows], "r2")
        conditions = [{"case_id": "A", "technique_id": "T2", "condition": "c1", "rank": "1"},
                      {"case_id": "A", "technique_id": "T1", "condition": "c1", "rank": "2"},
                      {"case_id": "B", "technique_id": "T3", "condition": "c1", "rank": "1"},
                      {"case_id": "A", "technique_id": "T1", "condition": "c2", "rank": "1"},
                      {"case_id": "B", "technique_id": "T4", "condition": "c2", "rank": "1"}]
        out = relevance_study(r1, r2, conditions)
        self.assertEqual(out["kappa"], 1.0)
        self.assertEqual(out["rating_counts"]["reviewer_1"], {"0": 2, "1": 1, "2": 1})
        self.assertEqual(out["relevant_items"]["strict_both_raters_ge_1"], 2)
        self.assertAlmostEqual(out["strict_both_raters_ge_1"]["c1"]["mrr"], (0.5 + 1.0) / 2)
        self.assertAlmostEqual(out["strict_both_raters_ge_1"]["c2"]["recall_at_1"], 0.5)
        # per-flow reciprocal ranks: c1 = [0.5, 1.0], c2 = [1.0, 0.0]; the paired difference matches the MRR difference
        paired = out["paired_reciprocal_rank_tests"]["strict_both_raters_ge_1"]["c1 minus c2"]
        self.assertEqual(paired["n"], 2)
        self.assertAlmostEqual(paired["mean_difference"],
                               out["strict_both_raters_ge_1"]["c1"]["mrr"] - out["strict_both_raters_ge_1"]["c2"]["mrr"])

    def test_single_rater_metrics(self):
        rows = [{"item_id": str(i), "case_id": c, "technique_id": t, "reviewer_id": "x", "relevance": v}
                for i, (c, t, v) in enumerate([("A", "T1", "2"), ("A", "T2", "0"), ("B", "T3", "1"), ("B", "T4", "0")])]
        rater = parse_relevance_form(rows, "r")
        conditions = [{"case_id": "A", "technique_id": "T2", "condition": "c1", "rank": "1"},
                      {"case_id": "A", "technique_id": "T1", "condition": "c1", "rank": "2"},
                      {"case_id": "B", "technique_id": "T3", "condition": "c1", "rank": "1"}]
        out = relevance_study_single_rater(rater, conditions)
        self.assertNotIn("kappa", out)
        self.assertEqual(out["raters"], 1)
        self.assertAlmostEqual(out["rater_ge_1"]["c1"]["mrr"], (0.5 + 1.0) / 2)
        self.assertEqual(out["rater_eq_2"]["c1"]["queries_scored"], 1)
        self.assertEqual(out["rater_eq_2"]["c1"]["queries_without_relevant_item"], 1)

    def test_incomplete_relevance_refused(self):
        with self.assertRaises(IncompleteAnnotationError):
            parse_relevance_form([{"item_id": "1", "case_id": "A", "technique_id": "T1", "reviewer_id": "x", "relevance": ""}], "r")

    def test_paired_test(self):
        out = paired_reciprocal_rank_test([1, 0.5, 1, 0.33], [0.5, 0.5, 0.25, 0.33])
        self.assertGreater(out["mean_difference"], 0)
        self.assertIn("wilcoxon_p", out)


if __name__ == "__main__":
    unittest.main()
