import unittest

from src.severity.rubric import calculate_research_risk_index, validate_severity_label


class SeverityRubricTests(unittest.TestCase):
    def test_risk_index_requires_sufficient_evidence_and_item_references(self):
        self.assertEqual(
            calculate_research_risk_index(
                2,
                3,
                evidence_sufficient=True,
                likelihood_evidence_ids="E1",
                impact_evidence_ids="E2",
            ),
            37.5,
        )
        self.assertIsNone(
            calculate_research_risk_index(
                2,
                3,
                evidence_sufficient=False,
                likelihood_evidence_ids="E1",
                impact_evidence_ids="E2",
            )
        )
        self.assertIsNone(
            calculate_research_risk_index(
                2,
                3,
                evidence_sufficient=True,
                likelihood_evidence_ids="",
                impact_evidence_ids="E2",
            )
        )

    def test_zero_is_a_valid_evidence_backed_rating_not_missing_data(self):
        self.assertEqual(
            calculate_research_risk_index(
                0,
                4,
                evidence_sufficient=True,
                likelihood_evidence_ids=["E1"],
                impact_evidence_ids=["E2"],
            ),
            0.0,
        )

    def test_severity_label_is_strictly_four_band(self):
        self.assertEqual(validate_severity_label("high"), "HIGH")
        with self.assertRaises(ValueError):
            validate_severity_label("INSUFFICIENT EVIDENCE")

    def test_ratings_are_bounded_integers(self):
        for invalid in (-1, 5, 1.5, True, "unknown"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                calculate_research_risk_index(
                    invalid,
                    2,
                    evidence_sufficient=True,
                    likelihood_evidence_ids="E1",
                    impact_evidence_ids="E2",
                )


if __name__ == "__main__":
    unittest.main()

