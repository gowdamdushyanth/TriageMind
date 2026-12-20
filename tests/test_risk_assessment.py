import unittest

from src.risk.risk_assessment import assess_risk_components


class TestRiskAssessment(unittest.TestCase):

    def assess(
        self,
        logs,
        severity="Medium",
        category="Security",
        category_criticality=0.5,
    ):
        return assess_risk_components(
            logs=logs,
            severity=severity,
            confidence=0.80,
            category=category,
            category_criticality=category_criticality,
        )

    def test_risk_score_is_independent_of_supplied_severity(self):
        """Changing supplied severity must not change the risk score."""
        logs = (
            "Ransomware detected; files encrypted; "
            "data exfiltration detected; services unavailable."
        )

        scores = [
            self.assess(logs, severity=severity).result.score
            for severity in [
                "Informational",
                "Low",
                "Medium",
                "High",
                "Critical",
            ]
        ]

        self.assertTrue(
            all(score == scores[0] for score in scores),
            f"Risk scores changed with severity: {scores}",
        )

    def test_risk_score_is_within_valid_range(self):
        """Risk score must be between zero and one."""
        result = self.assess("Repeated failed login attempts detected.")

        self.assertGreaterEqual(result.result.score, 0.0)
        self.assertLessEqual(result.result.score, 1.0)

    def test_risk_assessment_returns_result_and_components(self):
        """Assessment must return a result and five components."""
        result = self.assess("Ransomware detected; files encrypted.")

        self.assertIsNotNone(result.result)
        self.assertIsNotNone(result.components)
        self.assertEqual(
            len(result.result.weights),
            5,
        )

    def test_critical_incident_indicators_raise_risk(self):
        """Severe incident indicators should raise risk relative to routine logs."""
        routine = self.assess(
            "Routine user login and successful logout."
        )
        severe = self.assess(
            "Ransomware detected; files encrypted; "
            "data exfiltration detected; critical services unavailable."
        )

        self.assertGreater(
            severe.result.score,
            routine.result.score,
            "Severe indicators should raise the risk score.",
        )

    def test_evidence_is_returned_for_risk_components(self):
        """The assessment must explain the indicators it matched."""
        result = self.assess(
            "Ransomware detected; files encrypted; services unavailable."
        )

        expected = {
            "attack_probability",
            "category_criticality",
            "exploitability",
            "impact",
            "threat_intensity",
        }

        self.assertEqual(set(result.evidence.keys()), expected)

        for component_evidence in result.evidence.values():
            self.assertTrue(component_evidence)

    def test_assessment_is_marked_provisional(self):
        """Uncalibrated heuristic scores must not be presented as validated."""
        result = self.assess("Repeated failed password attempts.")

        self.assertTrue(result.is_provisional)
        self.assertTrue(result.limitations)

    def test_empty_logs_are_rejected(self):
        """Empty security logs must raise ValueError."""
        with self.assertRaisesRegex(
            ValueError,
            "Security logs must not be empty",
        ):
            self.assess("")

    def test_invalid_severity_is_rejected(self):
        """Unsupported severity values must be rejected."""
        with self.assertRaisesRegex(ValueError, "Unsupported severity"):
            self.assess(
                "Routine login.",
                severity="Urgent",
            )

    def test_invalid_confidence_is_rejected(self):
        """Confidence outside [0, 1] must be rejected."""
        with self.assertRaisesRegex(ValueError, "Confidence"):
            assess_risk_components(
                logs="Routine login.",
                severity="Low",
                confidence=1.5,
                category="Security",
                category_criticality=0.5,
            )

    def test_unknown_category_criticality_is_rejected_not_zero_filled(self):
        with self.assertRaisesRegex(ValueError, "Unknown criticality must remain unspecified"):
            self.assess("Routine login.", category_criticality=None)

    def test_explicit_category_criticality_has_formula_weight(self):
        low = self.assess("Routine login.", category_criticality=0.0)
        high = self.assess("Routine login.", category_criticality=1.0)

        self.assertAlmostEqual(high.result.score - low.result.score, 0.20)

    def test_category_criticality_does_not_change_with_category_name(self):
        first = self.assess(
            "Routine login.", category="Authentication", category_criticality=0.6
        )
        second = self.assess(
            "Routine login.", category="Other", category_criticality=0.6
        )

        self.assertEqual(first.components.category_criticality, 0.6)
        self.assertEqual(second.components.category_criticality, 0.6)
        self.assertAlmostEqual(first.result.score, second.result.score)

    def test_persistence_indicator_is_reported_under_impact_component(self):
        result = self.assess("A scheduled task was created for persistent access.")

        self.assertIn("impact", result.evidence)
        self.assertIn("Persistence behavior indicator", result.evidence["impact"][0])

    def test_empty_category_is_rejected(self):
        """An empty incident category must be rejected."""
        with self.assertRaisesRegex(
            ValueError,
            "Incident category must not be empty",
        ):
            self.assess(
                "Routine login.",
                category=" ",
            )


if __name__ == "__main__":
    unittest.main()
