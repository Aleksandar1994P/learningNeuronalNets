import unittest
from unittest.mock import patch

import numpy as np
import cupy as cp

from src.transformer.model import (
    compute_gradients,
    forward_pass,
    predict_next_token_id,
    build_sinusoidal_table,
    evaluate_loss,
    initialize_parameters,
    generate_continuation,
    layer_norm,
    layer_norm_backward,
    relu,
    softmax,
)
from src.transformer.optimizer import train_step

class TestModel(unittest.TestCase):
    def test_default_parameters_use_128_dimensions_and_four_blocks(self):
        parameters = initialize_parameters(vocab_size=7, seed=3)

        self.assertEqual(parameters["embedding"].shape, (7, 128))
        for block_index in range(4):
            prefix = f"block_{block_index}_"
            self.assertEqual(parameters[f"{prefix}wQ"].shape, (128, 128))
            self.assertEqual(parameters[f"{prefix}wO"].shape, (128, 128))

    def test_model_forward_and_gradients_stay_float32(self):
        parameters = initialize_parameters(vocab_size=8, d_model=4, seed=3)
        positional_table = build_sinusoidal_table(3, 4)
        forward = forward_pass([1, 2, 3], parameters, positional_table)
        _, gradients = compute_gradients([1, 2, 3], parameters, positional_table)

        self.assertEqual(positional_table.dtype, np.float32)
        self.assertTrue(all(value.dtype == np.float32 for value in parameters.values()))
        self.assertEqual(forward["x"].dtype, np.float32)
        self.assertEqual(forward["probs"].dtype, np.float32)
        self.assertEqual(forward["error"].dtype, np.float32)
        self.assertTrue(all(value.dtype == np.float32 for value in gradients.values()))
        block_float_dtypes = {
            value.dtype
            for block in forward["block_caches"]
            for value in block.values()
            if hasattr(value, "dtype") and value.dtype.kind == "f"
        }
        self.assertEqual(block_float_dtypes, {np.dtype(np.float32)})

        train_step([1, 2, 3], parameters, positional_table, 0.001)
        self.assertTrue(all(value.dtype == np.float32 for value in parameters.values()))

    def test_layer_norm_backward_returns_finite_gradients(self):
        x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
        gamma = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        beta = np.zeros(3, dtype=np.float64)
        dout = np.ones_like(x)

        dx, dgamma, dbeta = layer_norm_backward(dout, x, gamma, beta)

        self.assertEqual(dx.shape, x.shape)
        self.assertEqual(dgamma.shape, gamma.shape)
        self.assertEqual(dbeta.shape, beta.shape)
        self.assertTrue(np.all(np.isfinite(dx)))
        self.assertTrue(np.all(np.isfinite(dgamma)))
        self.assertTrue(np.all(np.isfinite(dbeta)))

    def test_relu_keeps_positive_values_and_zeroes_negatives(self):
        x = np.array([-3.0, 0.0, 2.5, -1.0], dtype=np.float64)
        result = relu(x)
        expected = np.array([0.0, 0.0, 2.5, 0.0], dtype=np.float64)
        np.testing.assert_allclose(result, expected)

    def test_softmax_is_normalized_and_finite(self):
        x = np.array([[1000.0, 0.0, -1000.0], [1.0, 1.0, 1.0]], dtype=np.float64)
        result = softmax(x, axis=-1)

        self.assertEqual(result.shape, x.shape)
        np.testing.assert_allclose(result.sum(axis=-1), np.ones(2), atol=1e-8)
        self.assertTrue(np.all(np.isfinite(result)))

    def test_layer_norm_outputs_zero_mean_unit_variance(self):
        x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
        gamma = np.array([1.5, 0.8, 2.0], dtype=np.float64)
        beta = np.array([0.5, -0.3, 1.2], dtype=np.float64)

        y = layer_norm(x, gamma, beta)
        mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        expected = gamma * ((x - mu) / np.sqrt(var + 1e-5)) + beta

        np.testing.assert_allclose(y, expected, atol=1e-8)
        self.assertTrue(np.all(np.isfinite(y)))

    def test_build_sinusoidal_table_matches_expected_shape_and_values(self):
        table = build_sinusoidal_table(4, 4)

        self.assertEqual(table.shape, (4, 4))
        self.assertEqual(table.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(table)))
        np.testing.assert_allclose(table[0], np.array([0.0, 1.0, 0.0, 1.0]))

    def test_layer_norm_backward_matches_numeric_gradient(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(2, 3)).astype(np.float64)
        gamma = np.array([1.0, 0.5, 2.0], dtype=np.float64)
        beta = np.array([0.1, -0.2, 0.3], dtype=np.float64)
        dout = rng.normal(size=(2, 3)).astype(np.float64)

        dx, dgamma, dbeta = layer_norm_backward(dout, x, gamma, beta)

        eps = 1e-5
        numeric_dx = np.zeros_like(x)
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                x_plus = x.copy()
                x_minus = x.copy()
                x_plus[i, j] += eps
                x_minus[i, j] -= eps
                loss_plus = np.sum(dout * layer_norm(x_plus, gamma, beta))
                loss_minus = np.sum(dout * layer_norm(x_minus, gamma, beta))
                numeric_dx[i, j] = (loss_plus - loss_minus) / (2 * eps)

        self.assertEqual(dx.shape, x.shape)
        self.assertTrue(np.all(np.isfinite(dx)))
        self.assertTrue(np.all(np.isfinite(dgamma)))
        self.assertTrue(np.all(np.isfinite(dbeta)))
        self.assertLess(np.linalg.norm(dx - numeric_dx), 1e-3)

    def test_causal_attention_maks_future_positions_invisible(self):
        from src.transformer.model import softmax

        scores = np.array([
            [0.5, 0.2, 0.1],
            [0.7, 0.3, 0.4],
            [0.9, 0.8, 0.6],
        ], dtype=np.float64)
        mask = np.tril(np.ones_like(scores, dtype=bool))
        masked = np.where(mask, scores, -np.inf)
        weights = softmax(masked, axis=-1)

        self.assertTrue(np.allclose(weights[0, 1:], 0.0, atol=1e-8))
        self.assertTrue(np.allclose(weights.sum(axis=-1), 1.0, atol=1e-8))

    def test_training_step_smoke_test_has_finite_loss_and_gradients(self):
        rng = np.random.default_rng(7)
        d_model = 8
        vocab_size = 20
        seq_len = 4

        embedding = rng.normal(size=(vocab_size, d_model)).astype(np.float32)
        wQ = rng.normal(size=(d_model, d_model)).astype(np.float32)
        wK = rng.normal(size=(d_model, d_model)).astype(np.float32)
        wV = rng.normal(size=(d_model, d_model)).astype(np.float32)
        w1 = rng.normal(size=(d_model, 2 * d_model)).astype(np.float32)
        b1 = np.zeros(2 * d_model, dtype=np.float32)
        w2 = rng.normal(size=(2 * d_model, d_model)).astype(np.float32)
        b2 = np.zeros(d_model, dtype=np.float32)
        w_out = rng.normal(size=(d_model, vocab_size)).astype(np.float32)
        gamma1 = np.ones(d_model, dtype=np.float32)
        beta1 = np.zeros(d_model, dtype=np.float32)
        gamma2 = np.ones(d_model, dtype=np.float32)
        beta2 = np.zeros(d_model, dtype=np.float32)

        token_ids = np.array([1, 2, 3, 4], dtype=np.int64)
        effective_input = embedding[token_ids]

        Q = effective_input @ wQ
        K = effective_input @ wK
        V = effective_input @ wV
        scores = Q @ K.T / np.sqrt(d_model)
        mask = np.tril(np.ones_like(scores, dtype=bool))
        scores = np.where(mask, scores, -np.inf)
        weights = softmax(scores, axis=-1)
        attn_out = weights @ V

        x1 = layer_norm(effective_input + attn_out, gamma1, beta1)
        ff_hidden_pre = x1 @ w1 + b1
        ff_hidden = relu(ff_hidden_pre)
        ff_output = ff_hidden @ w2 + b2
        ff_input = x1 + ff_output
        x = layer_norm(ff_input, gamma2, beta2)
        logits = x @ w_out
        probs = softmax(logits, axis=-1)

        target_ids = token_ids[1:]
        target_probs = probs[:-1, target_ids]
        error = -np.mean(np.log(np.clip(target_probs, 1e-12, 1.0)))

        gradient_logits = probs[:-1].copy()
        gradient_logits[np.arange(len(target_ids)), target_ids] -= 1
        gradient_logits /= len(target_ids)

        d_x = gradient_logits @ w_out.T
        d_ff_input, _, _ = layer_norm_backward(d_x, ff_input[:-1], gamma2, beta2)
        gradient_w2 = ff_hidden[:-1].T @ d_ff_input
        gradient_w1 = x1[:-1].T @ (d_ff_input @ w2.T * (ff_hidden_pre[:-1] > 0))

        self.assertTrue(np.isfinite(error))
        self.assertTrue(np.all(np.isfinite(gradient_w2)))
        self.assertTrue(np.all(np.isfinite(gradient_w1)))

    def _assert_gradients_match_numerically(self, parameter_names):
        parameters = {
            name: value.astype(np.float64)
            for name, value in initialize_parameters(
                vocab_size=7, d_model=8, seed=7
            ).items()
        }
        token_ids = [0, 1, 2, 3]
        positions = build_sinusoidal_table(3, 8).astype(np.float64)
        epsilon = 1e-5
        _, gradients = compute_gradients(token_ids, parameters, positions)

        for parameter_index, name in enumerate(parameter_names):
            value = parameters[name]
            if value.ndim == 2:
                index = (
                    parameter_index % value.shape[0],
                    (parameter_index + 1) % value.shape[1],
                )
            else:
                index = (parameter_index % value.shape[0],)
            with self.subTest(parameter=name, index=index):
                plus_parameters = {
                    key: array.copy() for key, array in parameters.items()
                }
                minus_parameters = {
                    key: array.copy() for key, array in parameters.items()
                }
                plus_parameters[name][index] += epsilon
                minus_parameters[name][index] -= epsilon
                numerical_gradient = (
                    evaluate_loss(token_ids, plus_parameters, positions)
                    - evaluate_loss(token_ids, minus_parameters, positions)
                ) / (2 * epsilon)

                self.assertAlmostEqual(
                    gradients[name][index], numerical_gradient, delta=1e-7
                )

    def test_attention_gradients_match_numerical_gradients_in_every_block(self):
        names = [
            f"block_{block_index}_{suffix}"
            for block_index in range(4)
            for suffix in ("wQ", "wK", "wV", "wO")
        ]
        self._assert_gradients_match_numerically(names)

    def test_feed_forward_and_layer_norm_gradients_match_numerically_in_every_block(self):
        names = [
            f"block_{block_index}_{suffix}"
            for block_index in range(4)
            for suffix in (
                "w1", "b1", "w2", "b2",
                "gamma1", "beta1", "gamma2", "beta2",
            )
        ]
        self._assert_gradients_match_numerically(names)

    def test_embedding_and_output_gradients_match_numerically(self):
        self._assert_gradients_match_numerically(["embedding", "w_out"])

    def test_prediction_runs_through_all_transformer_blocks(self):
        parameters = initialize_parameters(vocab_size=7, d_model=8, seed=3)
        positions = build_sinusoidal_table(3, 8)

        predicted_token_id = predict_next_token_id([0, 1, 2], parameters, positions)

        self.assertGreaterEqual(predicted_token_id, 0)
        self.assertLess(predicted_token_id, 7)

    def test_generate_continuation_predicts_requested_number_of_tokens(self):
        vocabulary = {
            "tokens": {"a": 0, "b": 1, "</w>": 2, "a</w>": 3, "b</w>": 4},
            "merges": [["a", "</w>"], ["b", "</w>"]],
        }
        parameters = initialize_parameters(vocab_size=5, d_model=4, seed=3)

        with patch(
            "src.transformer.model.predict_next_token_id",
            side_effect=[3, 4, 3, 4, 3],
        ) as predict_next_token:
            continuation = generate_continuation(
                "a", vocabulary, parameters, sequence_length=2, max_new_tokens=5
            )

        self.assertEqual(predict_next_token.call_count, 5)
        self.assertEqual(continuation, "a b a b a")


if __name__ == "__main__":
    unittest.main()
