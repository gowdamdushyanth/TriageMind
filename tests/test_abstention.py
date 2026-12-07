import unittest

from src.risk.abstention import check_abstention, ABSTENTION_MESSAGE


class TestAbstention(unittest.TestCase):

    def test_below_threshold_requires_review(self):
        result = check_abstention(0.69, 0.70)
        self.assertTrue(result.review_required)
        self.assertEqual(result.message, ABSTENTION_MESSAGE)

    def test_at_threshold_does_not_abstain(self):
        self.assertFalse(check_abstention(0.70, 0.70).review_required)

    def test_above_threshold_does_not_abstain(self):
        self.assertFalse(check_abstention(0.95, 0.70).review_required)

    def test_invalid_confidence_is_rejected(self):
        with self.assertRaises(ValueError):
            check_abstention(1.5)

    def test_invalid_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            check_abstention(0.5, -0.1)


if __name__ == "__main__":
    unittest.main()
