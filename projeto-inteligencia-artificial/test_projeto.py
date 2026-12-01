import unittest

import numpy as np

from projeto import fit_dea_frontier, score_against_frontier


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


if __name__ == "__main__":
    unittest.main()
