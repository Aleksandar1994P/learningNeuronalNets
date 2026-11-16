import unittest

import numpy as np

from trainSchoolTransformer import (
    build_sinusoidal_table,
    layer_norm,
    layer_norm_backward,
    merge_pair_tokens,
    relu,
    softmax,
    text_to_token_sequence,
)


class TestBPEHelpers(unittest.TestCase):
    def test_merge_pair_tokens_merges_exact_adjacent_pair(self):
        tokens = ["a", "b", "c", "b"]
        result = merge_pair_tokens(tokens, ("a", "b"))
        self.assertEqual(result, ["ab", "c", "b"])

    def test_merge_pair_tokens_leaves_non_matching_pairs_unchanged(self):
        tokens = ["x", "y", "z"]
        result = merge_pair_tokens(tokens, ("a", "b"))
        self.assertEqual(result, ["x", "y", "z"])

    def test_merge_pair_tokens_handles_multiple_matches(self):
        tokens = ["a", "b", "a", "b"]
        result = merge_pair_tokens(tokens, ("a", "b"))
        self.assertEqual(result, ["ab", "ab"])

    def test_text_to_token_sequence_uses_merge_rules(self):
        vocab = {
            "h": 0,
            "e": 1,
            "l": 2,
            "o": 3,
            "w": 4,
            "r": 5,
            "d": 6,
            "</w>": 7,
            "he": 8,
            "hel": 9,
            "hell": 10,
            "hello": 11,
            "hello</w>": 12,
            "wo": 13,
            "wor": 14,
            "worl": 15,
            "world": 16,
            "world</w>": 17,
        }
        merges = [
            ("h", "e"),
            ("he", "l"),
            ("hel", "l"),
            ("hell", "o"),
            ("hello", "</w>"),
            ("w", "o"),
            ("wo", "r"),
            ("wor", "l"),
            ("worl", "d"),
            ("world", "</w>"),
        ]

        payload = {"tokens": vocab, "merges": merges}
        self.assertEqual(text_to_token_sequence("hello world", payload), [12, 17])

    def test_text_to_token_sequence_raises_when_symbols_are_missing(self):
        vocab = {"h": 0, "e": 1, "l": 2, "o": 3, "</w>": 7}
        merges = [("h", "e"), ("e", "l"), ("l", "l"), ("l", "o"), ("o", "</w>")]

        with self.assertRaises(KeyError):
            text_to_token_sequence("hello", {"tokens": vocab, "merges": merges})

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
        from trainSchoolTransformer import softmax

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


if __name__ == "__main__":
    unittest.main()
