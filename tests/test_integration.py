import unittest

import numpy as np

from src.transformer.model import (
    compute_gradients,
    build_sinusoidal_table,
    evaluate_loss,
    initialize_parameters,
)
from src.transformer.optimizer import train_step


class TestTransformerIntegration(unittest.TestCase):
    def test_forward_gradient_loss_and_training_share_one_consistent_path(self):
        parameters = {
            name: value.astype(np.float64)
            for name, value in initialize_parameters(vocab_size=7, d_model=8, seed=7).items()
        }
        positions = build_sinusoidal_table(3, 8).astype(np.float64)
        token_ids = [0, 1, 2, 3]

        loss_before = evaluate_loss(token_ids, parameters, positions)
        _, gradients = compute_gradients(token_ids, parameters, positions)

        epsilon = 1e-5
        plus = {name: value.copy() for name, value in parameters.items()}
        minus = {name: value.copy() for name, value in parameters.items()}
        plus["embedding"][0, 0] += epsilon
        minus["embedding"][0, 0] -= epsilon
        numerical_gradient = (
            evaluate_loss(token_ids, plus, positions)
            - evaluate_loss(token_ids, minus, positions)
        ) / (2 * epsilon)

        analytical_gradient = float(gradients["embedding"][0, 0])
        self.assertAlmostEqual(analytical_gradient, numerical_gradient, delta=1e-7)

        train_step(token_ids, parameters, positions, learning_rate=0.001)
        loss_after = evaluate_loss(token_ids, parameters, positions)
        self.assertTrue(np.isfinite(loss_before))
        self.assertTrue(np.isfinite(loss_after))
        self.assertLess(loss_after, loss_before)


if __name__ == "__main__":
    unittest.main()
