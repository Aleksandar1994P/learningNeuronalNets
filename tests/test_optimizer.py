import unittest

import numpy as np

from src.transformer.model import compute_gradients, build_sinusoidal_table, evaluate_loss, initialize_parameters
from src.transformer.optimizer import adam_train_step, initialize_adam_state, train_step

class TestOptimizer(unittest.TestCase):
    def test_train_step_updates_parameters_and_returns_finite_loss(self):
        parameters = initialize_parameters(vocab_size=5, d_model=4, seed=3)
        original_parameters = {
            name: value.copy() for name, value in parameters.items()
        }
        positions = build_sinusoidal_table(2, 4)
        _, gradients = compute_gradients([0, 1, 2], parameters, positions)
        learning_rate = 0.001

        loss = train_step(
            [0, 1, 2], parameters, positions, learning_rate=learning_rate
        )

        self.assertTrue(np.isfinite(loss))
        for name, gradient in gradients.items():
            np.testing.assert_allclose(
                parameters[name],
                original_parameters[name] - learning_rate * gradient,
                rtol=1e-6,
                atol=1e-7,
            )

    def test_adam_state_tracks_steps_and_updates_moments(self):
        parameters = initialize_parameters(vocab_size=5, d_model=4, seed=3)
        positions = build_sinusoidal_table(2, 4)
        original_w_out = parameters["w_out"].copy()
        _, gradients = compute_gradients([0, 1, 2], parameters, positions)
        optimizer_state = initialize_adam_state(parameters)

        self.assertEqual(optimizer_state["step"], 0)
        for moments in (
            optimizer_state["first_moment"],
            optimizer_state["second_moment"],
        ):
            self.assertTrue(all(np.all(value == 0) for value in moments.values()))

        adam_train_step(
            [0, 1, 2], parameters, positions, 0.001, optimizer_state=optimizer_state
        )
        self.assertEqual(optimizer_state["step"], 1)
        expected_w_out = original_w_out - (
            0.001 * gradients["w_out"]
            / (np.sqrt(gradients["w_out"] ** 2) + 1e-8)
        )
        np.testing.assert_allclose(parameters["w_out"], expected_w_out, rtol=1e-5, atol=1e-7)
        self.assertGreater(
            np.linalg.norm(optimizer_state["first_moment"]["w_out"]), 0
        )
        self.assertGreater(
            np.linalg.norm(optimizer_state["second_moment"]["w_out"]), 0
        )

        adam_train_step(
            [0, 1, 2], parameters, positions, 0.001, optimizer_state=optimizer_state
        )
        self.assertEqual(optimizer_state["step"], 2)

    def test_new_adam_state_starts_with_zero_moments(self):
        parameters = initialize_parameters(vocab_size=5, d_model=4, seed=3)
        first_state = initialize_adam_state(parameters)
        first_state["first_moment"]["w_out"].fill(1)
        first_state["step"] = 4

        new_run_state = initialize_adam_state(parameters)

        self.assertEqual(new_run_state["step"], 0)
        self.assertTrue(np.all(new_run_state["first_moment"]["w_out"] == 0))
        self.assertTrue(np.all(new_run_state["second_moment"]["w_out"] == 0))

    def test_evaluate_loss_matches_train_step_without_updating_parameters(self):
        parameters = initialize_parameters(vocab_size=5, d_model=4, seed=3)
        positions = build_sinusoidal_table(2, 4)
        token_ids = [0, 1, 2]

        evaluated_loss = evaluate_loss(token_ids, parameters, positions)
        parameters_after_evaluation = {
            key: value.copy() for key, value in parameters.items()
        }
        training_loss = train_step(token_ids, parameters, positions, learning_rate=0.0)

        self.assertAlmostEqual(evaluated_loss, training_loss)
        for key in parameters:
            np.testing.assert_array_equal(parameters[key], parameters_after_evaluation[key])

    def test_train_step_reduces_loss_on_same_tiny_batch(self):
        parameters = initialize_parameters(vocab_size=5, d_model=4, seed=3)
        positions = build_sinusoidal_table(2, 4)
        token_ids = [0, 1, 2]

        loss_before = evaluate_loss(token_ids, parameters, positions)
        train_step(token_ids, parameters, positions, 0.001)
        loss_after = evaluate_loss(token_ids, parameters, positions)

        self.assertLess(loss_after, loss_before)


if __name__ == "__main__":
    unittest.main()
