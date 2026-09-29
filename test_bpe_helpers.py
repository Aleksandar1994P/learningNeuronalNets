import unittest

from trainSchoolTransformer import merge_pair_tokens, text_to_token_sequence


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
        from trainSchoolTransformer import layer_norm_backward
        import numpy as np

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


if __name__ == "__main__":
    unittest.main()
