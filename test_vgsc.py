"""Numerical checks for the VGSC equations and repeated-window frame mapping."""

import unittest

import numpy as np

from vgsc import VGSCConfig, calibrate_scores


class VGSCTests(unittest.TestCase):
    def test_self_exclusion_and_simultaneous_original_scores(self):
        scores = np.array([0.1, 0.5, 0.9])
        result, graph = calibrate_scores(np.eye(3), np.eye(3), scores, VGSCConfig(k=1))
        np.testing.assert_array_equal(graph["neighbor_indices"], [[1], [0], [0]])
        np.testing.assert_allclose(result, [0.3, 0.3, 0.5])
        np.testing.assert_array_equal(scores, [0.1, 0.5, 0.9])

    def test_temperature_multiplies_cosine_not_divides(self):
        visual = np.array([[1, 0], [0, 1], [1, 0]])
        text = np.array([[1, 0], [0, 1], [1, 0]])
        result, graph = calibrate_scores(visual, text, [0.5, 0.1, 0.9],
                                         VGSCConfig(k=2, tau=2, alpha=0))
        p = np.exp(2) / (np.exp(2) + 1)
        np.testing.assert_array_equal(graph["neighbor_indices"][0], [2, 1])
        np.testing.assert_allclose(graph["neighbor_weights"][0], [p, 1 - p])
        self.assertAlmostEqual(result[0], 0.9 * p + 0.1 * (1 - p))

    def test_independent_scalar_reference(self):
        rng = np.random.default_rng(7)
        visual, text = rng.normal(size=(9, 4)), rng.normal(size=(9, 4))
        scores = rng.uniform(size=9)
        config = VGSCConfig(k=3, tau=1.7, alpha=0.4, query_batch_size=2)
        result, graph = calibrate_scores(visual, text, scores, config)
        for i in range(9):
            similarities = {j: float(np.dot(visual[i], text[j]) /
                            (np.linalg.norm(visual[i]) * np.linalg.norm(text[j])))
                            for j in range(9) if j != i}
            neighbors = sorted(similarities, key=lambda j: (-similarities[j], j))[:3]
            exponentials = np.exp(config.tau * np.array([similarities[j] for j in neighbors]))
            weights = exponentials / exponentials.sum()
            expected = config.alpha * scores[i] + (1 - config.alpha) * np.dot(weights, scores[neighbors])
            np.testing.assert_array_equal(graph["neighbor_indices"][i], neighbors)
            np.testing.assert_allclose(graph["neighbor_weights"][i], weights, atol=1e-14)
            self.assertAlmostEqual(result[i], expected, places=13)

    def test_window_mapping_equals_explicit_frame_texts(self):
        rng = np.random.default_rng(12)
        visual, text = rng.normal(size=(8, 3)), rng.normal(size=(3, 3))
        mapping = np.array([0, 0, 0, 1, 1, 1, 2, 2])
        scores = np.array([0.1, 0.1, 0.1, 0.6, 0.6, 0.6, 0.9, 0.9])
        result, graph = calibrate_scores(visual, text, scores, VGSCConfig(k=5, query_batch_size=1), mapping)
        explicit, expected = calibrate_scores(visual, text[mapping], scores, VGSCConfig(k=5))
        np.testing.assert_allclose(result, explicit, atol=1e-14)
        np.testing.assert_array_equal(graph["neighbor_indices"], expected["neighbor_indices"])
        self.assertTrue(np.all(graph["neighbor_indices"] != np.arange(8)[:, None]))

    def test_equal_cosines_choose_ascending_indices_even_if_scores_differ(self):
        _, graph = calibrate_scores(np.ones((4, 2)), np.ones((4, 2)),
                                    [0.1, 0.9, 0.8, 0.7], VGSCConfig(k=2))
        np.testing.assert_array_equal(graph["neighbor_indices"], [[1, 2], [0, 2], [0, 1], [0, 1]])
        np.testing.assert_allclose(graph["neighbor_weights"], 0.5)

    def test_alpha_one_preserves_scores_and_zero_uses_neighborhood(self):
        visual, text, scores = np.eye(3), np.eye(3), np.array([0.2, 0.8, 0.4])
        result, _ = calibrate_scores(visual, text, scores, VGSCConfig(alpha=1))
        np.testing.assert_array_equal(result, scores)
        result, graph = calibrate_scores(visual, text, scores, VGSCConfig(alpha=0))
        np.testing.assert_array_equal(result, graph["neighborhood_scores"])

    def test_identical_embedding_columns_have_exact_ties(self):
        rng = np.random.default_rng(28)
        visual = rng.normal(size=(137, 512))
        text = np.repeat(rng.normal(size=(1, 512)), 18, axis=0)
        mapping = np.arange(137) % 18
        _, graph = calibrate_scores(visual, text, np.linspace(0, 1, 137),
                                    VGSCConfig(k=5, query_batch_size=32), mapping)
        for i, row in enumerate(graph["neighbor_indices"]):
            np.testing.assert_array_equal(row, [j for j in range(137) if j != i][:5])
        np.testing.assert_array_equal(graph["neighbor_relevance"],
                                      np.repeat(graph["neighbor_relevance"][:, :1], 5, axis=1))

    def test_cosine_invariant_to_positive_feature_scaling(self):
        rng = np.random.default_rng(4)
        visual, text = rng.normal(size=(6, 3)), rng.normal(size=(6, 3))
        scores = rng.uniform(size=6)
        result, _ = calibrate_scores(visual, text, scores)
        scaled, _ = calibrate_scores(visual * np.arange(1, 7)[:, None], text * 19, scores)
        np.testing.assert_allclose(result, scaled, atol=1e-14)

    def test_singleton_and_small_video(self):
        result, graph = calibrate_scores([[1, 0]], [[1, 0]], [0.7])
        np.testing.assert_array_equal(result, [0.7])
        self.assertEqual(graph["effective_k"], 0)
        result, graph = calibrate_scores(np.eye(2), np.eye(2), [0, 1])
        np.testing.assert_allclose(result, [0.5, 0.5])
        self.assertEqual(graph["effective_k"], 1)

    def test_weights_sum_to_one_and_scores_are_convex(self):
        rng = np.random.default_rng(15)
        v, e, s = rng.normal(size=(12, 5)), rng.normal(size=(12, 5)), rng.uniform(size=12)
        result, graph = calibrate_scores(v, e, s)
        np.testing.assert_allclose(graph["neighbor_weights"].sum(axis=1), 1, atol=1e-14)
        self.assertTrue(np.all(result >= s.min()) and np.all(result <= s.max()))

    def test_invalid_configuration_and_embeddings(self):
        for kwargs in ({"k": 0}, {"k": 1.5}, {"alpha": 1.1}, {"tau": 0},
                       {"tau": float("nan")}, {"query_batch_size": 0}):
            with self.assertRaises(ValueError):
                VGSCConfig(**kwargs)
        for v, e, s, mapping in (([[0, 0]], [[1, 0]], [0.2], None),
                                 ([[1, 0]], [[1, 0]], [1.2], None),
                                 ([[1, 0]], [[1, 0]], [0.2], [1]),
                                 ([[1, 0]], [[1, 0]], [0.2], [0.0]),
                                 ([[1, 0]], [[1, 0, 0]], [0.2], None)):
            with self.assertRaises(ValueError):
                calibrate_scores(v, e, s, frame_to_explanation=mapping)


if __name__ == "__main__":
    unittest.main()
