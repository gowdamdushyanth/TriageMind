"""Agreement metrics are checked against scikit-learn on SYNTHETIC rating lists (not study data)."""

import unittest

from sklearn.metrics import cohen_kappa_score

from src.evaluation.agreement import (
    SEVERITY_ORDER,
    bootstrap_kappa_ci,
    cohen_kappa,
    confusion,
    percent_agreement,
    severity_metrics,
)

A = ["Low", "Low", "Medium", "High", "Critical", "High", "Medium", "Low", "Critical", "High"]
B = ["Low", "Medium", "Medium", "High", "High", "High", "Low", "Low", "Critical", "Critical"]


class TestAgreement(unittest.TestCase):
    def test_kappa_matches_sklearn(self):
        self.assertAlmostEqual(cohen_kappa(A, B), cohen_kappa_score(A, B, labels=list(SEVERITY_ORDER)))
        for w in ("linear", "quadratic"):
            self.assertAlmostEqual(cohen_kappa(A, B, weights=w), cohen_kappa_score(A, B, labels=list(SEVERITY_ORDER), weights=w))

    def test_perfect_and_undefined(self):
        self.assertEqual(cohen_kappa(A, A), 1.0)
        self.assertIsNone(cohen_kappa(["Low"] * 3, ["Low"] * 3))

    def test_validation(self):
        with self.assertRaises(ValueError):
            cohen_kappa(["Low"], ["Low", "High"])
        with self.assertRaises(ValueError):
            cohen_kappa(["Severe"], ["Low"])
        with self.assertRaises(ValueError):
            cohen_kappa([], [])

    def test_agreement_confusion_and_ci(self):
        self.assertAlmostEqual(percent_agreement(A, B), 0.6)
        self.assertEqual(sum(map(sum, confusion(A, B))), 10)
        low, high = bootstrap_kappa_ci(A, B, replicates=200)
        self.assertLessEqual(low, cohen_kappa(A, B))
        self.assertGreaterEqual(high, cohen_kappa(A, B))

    def test_severity_metrics(self):
        out = severity_metrics(A, B)
        self.assertAlmostEqual(out["accuracy"], 0.6)
        self.assertAlmostEqual(out["high_recall"], 2 / 3)
        self.assertAlmostEqual(out["critical_recall"], 1 / 2)


if __name__ == "__main__":
    unittest.main()
