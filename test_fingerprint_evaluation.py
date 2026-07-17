import unittest

from fingerprint.evaluation import error_rates, select_threshold


class EvaluationTests(unittest.TestCase):
    def test_error_rates_use_accept_when_score_reaches_threshold(self):
        far, frr = error_rates([0.8, 0.9], [0.1, 0.2], 0.2)

        self.assertEqual(far, 0.5)
        self.assertEqual(frr, 0.0)

    def test_selects_lowest_frr_threshold_within_far_target(self):
        threshold = select_threshold([0.8, 0.9], [0.1, 0.2], max_far=0.0)
        far, frr = error_rates([0.8, 0.9], [0.1, 0.2], threshold)

        self.assertGreater(threshold, 0.2)
        self.assertEqual((far, frr), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
