"""Analytical checks for the IOCR equations and expansion decisions."""

import unittest

import numpy as np

from iocr import IOCRConfig, OriginalSignal, connected_components, merge_intervals, refine_scores


class IOCRTests(unittest.TestCase):
    def test_maximal_components_include_threshold_equality(self):
        values = np.array([0.7, 0.8, 0.1, 0.7, 0.1, 0.9])
        self.assertEqual(connected_components(values >= 0.7), [(0, 2), (3, 4), (5, 6)])

    def test_no_seed_leaves_scores_unchanged(self):
        values = np.array([0.1, 0.2, 0.3])
        output, details = refine_scores(values)
        np.testing.assert_array_equal(output, values)
        self.assertEqual(details["seeds"], [])
        self.assertEqual(details["merged_intervals"], [])

    def test_outer_mean_weights_actual_number_of_samples(self):
        signal = OriginalSignal([0.2, 0.8, 0.3, 0.4, 0.5], IOCRConfig(context_margin=2))
        inner, outer = signal.means((1, 2))
        self.assertAlmostEqual(inner, 0.8)
        self.assertAlmostEqual(outer, (0.2 + 0.3 + 0.4) / 3)
        self.assertAlmostEqual(signal.means((0, 2))[1], (0.3 + 0.4) / 2)

    def test_empty_context_preserves_singleton(self):
        output, details = refine_scores([0.8], IOCRConfig(gamma=1))
        np.testing.assert_array_equal(output, [0.8])
        self.assertEqual(details["merged_intervals"][0]["mu_out"], 0.8)
        self.assertEqual(details["merged_intervals"][0]["contrast_gain"], 0)

    def test_boundary_threshold_blocks_expansion(self):
        output, details = refine_scores([0.2, 0.8, 0.2])
        self.assertEqual(details["refinements"][0]["refined"], (1, 2))
        np.testing.assert_array_equal(output[[0, 2]], [0.2, 0.2])

    def test_objective_blocks_expansion_even_above_lower_threshold(self):
        _, details = refine_scores([0.4, 0.8, 0.4], IOCRConfig(context_weight=0, epsilon=0.05))
        self.assertEqual(details["refinements"][0]["steps"], [])
        self.assertEqual(details["refinements"][0]["refined"], (1, 2))

    def test_epsilon_and_lower_threshold_equality_are_accepted(self):
        config = IOCRConfig(boundary_threshold=0.5, context_weight=0, epsilon=0.25)
        _, details = refine_scores([0.5, 1.0], config)
        self.assertEqual(details["refinements"][0]["refined"], (0, 2))

    def test_exact_tie_prefers_left(self):
        config = IOCRConfig(context_weight=0, epsilon=0.25)
        _, details = refine_scores([0.5, 1.0, 0.5], config)
        self.assertEqual(details["refinements"][0]["steps"][0]["side"], "left")

    def test_larger_objective_prefers_right(self):
        _, details = refine_scores([0.25, 1.0, 0.5],
                                  IOCRConfig(boundary_threshold=0.2, context_weight=0, epsilon=0.4))
        self.assertEqual(details["refinements"][0]["steps"][0]["side"], "right")

    def test_merge_overlapping_and_adjacent_intervals(self):
        self.assertEqual(merge_intervals([(5, 7), (1, 3), (3, 6), (9, 10)]), [(1, 7), (9, 10)])

    def test_independent_refinement_and_single_boost_after_merging(self):
        original = np.array([0.75, 0.5, 0.75])
        config = IOCRConfig(context_weight=0, epsilon=0.3, gamma=0.25)
        output, details = refine_scores(original, config)
        self.assertEqual(details["seeds"], [(0, 1), (2, 3)])
        self.assertEqual([row["refined"] for row in details["refinements"]], [(0, 3), (0, 3)])
        self.assertEqual(len(details["merged_intervals"]), 1)
        np.testing.assert_array_equal(output, original)
        np.testing.assert_array_equal(original, [0.75, 0.5, 0.75])

    def test_enhancement_gain_does_not_use_lambda(self):
        config = IOCRConfig(context_margin=1, context_weight=5, gamma=0.5)
        output, details = refine_scores([0.25, 0.75, 0.25], config)
        self.assertAlmostEqual(details["merged_intervals"][0]["contrast_gain"], 0.5)
        np.testing.assert_array_equal(output, [0.25, 1, 0.25])

    def test_nonpositive_gain_is_not_applied(self):
        values = [1, 1, 1, 1, 1, 0.25, 0.75, 0.25, 1, 1, 1, 1, 1]
        output, details = refine_scores(values, IOCRConfig(boundary_threshold=0.7, context_margin=6))
        self.assertEqual(output[6], 0.75)
        middle = next(row for row in details["merged_intervals"] if row["interval"] == (6, 7))
        self.assertEqual(middle["contrast_gain"], 0)

    def test_zero_gamma_preserves_values(self):
        values = [0.3, 0.9, 0.3]
        output, _ = refine_scores(values, IOCRConfig(gamma=0))
        np.testing.assert_array_equal(output, values)

    def test_rejects_invalid_parameters_and_scores(self):
        for options in ({"seed_threshold": 0.2}, {"context_margin": 0},
                        {"epsilon": -1}, {"gamma": float("nan")}, {"context_weight": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                IOCRConfig(**options)
        for scores in ([], [float("nan")], [1.1], [[0.2, 0.8]]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                refine_scores(scores)


if __name__ == "__main__":
    unittest.main()
