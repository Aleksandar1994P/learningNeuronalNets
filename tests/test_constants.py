import unittest

from src.transformer import constants


class TestConstants(unittest.TestCase):
    def test_transformer_defaults_are_consistent(self):
        self.assertEqual(constants.NUM_ATTENTION_HEADS, 4)
        self.assertEqual(constants.NUM_TRANSFORMER_BLOCKS, 4)
        self.assertEqual(constants.ADAM_BETA1, 0.9)
        self.assertEqual(constants.ADAM_BETA2, 0.999)
        self.assertEqual(constants.ADAM_EPSILON, 1e-8)

    def test_cache_versions_are_positive_integers(self):
        self.assertGreater(constants.TOKENIZATION_CACHE_VERSION, 0)
        self.assertGreater(constants.WORD_TOKEN_CACHE_VERSION, 0)
        self.assertGreater(constants.TOKENIZATION_CHECKPOINT_INTERVAL, 0)


if __name__ == "__main__":
    unittest.main()
