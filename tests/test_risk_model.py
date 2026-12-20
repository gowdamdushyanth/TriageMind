"""Tests for the TriageMind mathematical risk model."""

import unittest
import math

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

    def test_non_finite_boolean_and_non_numeric_components_are_rejected(self):
        for value in (math.nan, math.inf, True, "0.5"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    calculate_risk(RiskComponents(value, 0.2, 0.3, 0.4, 0.5))

    def test_weights_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            calculate_risk(self.components(0.5), (0.1, 0.1, 0.1, 0.1, 0.1))

    def test_negative_weights_are_rejected(self):
        with self.assertRaises(ValueError):
            calculate_risk(self.components(0.5), (-0.1, 0.3, 0.3, 0.3, 0.2))

    def test_weight_sensitivity_matches_the_formula(self):
        components = RiskComponents(0.2, 0.8, 0.4, 0.6, 0.3)
        baseline = calculate_risk(components)
        shifted_weights = (0.25, 0.25, 0.15, 0.20, 0.15)
        shifted = calculate_risk(components, shifted_weights)

        expected_change = 0.05 * (
            components.category_criticality - components.attack_probability
        )
        self.assertAlmostEqual(shifted.score - baseline.score, expected_change)


if __name__ == "__main__":
    unittest.main()
