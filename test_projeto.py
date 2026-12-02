import unittest

import numpy as np
from sklearn.neural_network import MLPClassifier

from projeto import fit_dea_frontier, make_models, score_against_frontier


class DeaFrontierTests(unittest.TestCase):
    def test_frontier_scores_risk_boundary_and_extrapolation(self):
        reference = np.array([[1.0, 1.0], [2.0, 1.0], [1.0, 2.0]])
        frontier = fit_dea_frontier(reference)
        scores = score_against_frontier(
            frontier,
            np.array([[2.0, 1.0], [2.0, 2.0]]),
        )

        self.assertAlmostEqual(scores[0], 1.0, places=7)
        self.assertGreater(scores[1], 1.0)

    def test_rejects_output_with_no_reference_ray(self):
        reference = np.array([[1.0, 1.0], [2.0, 1.0], [1.0, 2.0]])
        frontier = fit_dea_frontier(reference)
        with self.assertRaisesRegex(ValueError, "cone das saídas"):
            score_against_frontier(frontier, np.array([[0.0, 1.0]]))


class ModelArchitectureTests(unittest.TestCase):
    def test_original_and_compact_mlp_architectures_are_both_available(self):
        models = make_models(seed=42)
        original_mlp = models["MLP"].named_steps["mlpclassifier"]
        compact_mlp = models["MLP compacta"].named_steps["mlpclassifier"]

        self.assertIsInstance(original_mlp, MLPClassifier)
        self.assertEqual(original_mlp.hidden_layer_sizes, (64,))
        self.assertIsInstance(compact_mlp, MLPClassifier)
        self.assertEqual(compact_mlp.hidden_layer_sizes, (32, 16))
        self.assertLess(sum(compact_mlp.hidden_layer_sizes), sum(original_mlp.hidden_layer_sizes))


if __name__ == "__main__":
    unittest.main()
