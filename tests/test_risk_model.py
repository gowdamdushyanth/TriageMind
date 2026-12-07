"""Tests for the TriageMind mathematical risk model."""

import unittest

from src.risk.risk_model import RiskComponents, calculate_risk


class TestRiskModel(unittest.TestCase):

    def components(self, value):
        return RiskComponents(value, value, value, value, value)

    def test_zero_risk_is_low(self):
        result = calculate_risk(self.components(0.0))
        self.assertEqual(result.score, 0.0)
        self.assertEqual(result.severity, "Low")

    def test_quarter_boundary_is_medium(self):
        result = calculate_risk(self.components(0.25))
        self.assertAlmostEqual(result.score, 0.25)
        self.assertEqual(result.severity, "Medium")

    def test_half_boundary_is_high(self):
        result = calculate_risk(self.components(0.50))
        self.assertAlmostEqual(result.score, 0.50)
        self.assertEqual(result.severity, "High")

    def test_three_quarter_boundary_is_critical(self):
        result = calculate_risk(self.components(0.75))
        self.assertAlmostEqual(result.score, 0.75)
        self.assertEqual(result.severity, "Critical")

    def test_all_maximum_is_critical(self):
        result = calculate_risk(self.components(1.0))
        self.assertAlmostEqual(result.score, 1.0)
        self.assertEqual(result.severity, "Critical")

    def test_invalid_component_is_rejected(self):
        invalid = RiskComponents(1.1, 0.2, 0.3, 0.4, 0.5)
        with self.assertRaises(ValueError):
            calculate_risk(invalid)

    def test_weights_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            calculate_risk(self.components(0.5), (0.1, 0.1, 0.1, 0.1, 0.1))

    def test_negative_weights_are_rejected(self):
        with self.assertRaises(ValueError):
            calculate_risk(self.components(0.5), (-0.1, 0.3, 0.3, 0.3, 0.2))


if __name__ == "__main__":
    unittest.main()
