import unittest

from trainSchoolTransformer import merge_pair_tokens, pair_delta_after_merge


class TestBPEHelpers(unittest.TestCase):
    def test_merge_pair_tokens_merges_exact_adjacent_pair(self):
        tokens = ["a", "b", "c", "b"]
        result = merge_pair_tokens(tokens, ("a", "b"))
        self.assertEqual(result, ["ab", "c", "b"])

    def test_merge_pair_tokens_leaves_non_matching_pairs_unchanged(self):
        tokens = ["x", "y", "z"]
        result = merge_pair_tokens(tokens, ("a", "b"))
        self.assertEqual(result, ["x", "y", "z"])

    def test_pair_delta_after_merge_reports_removed_and_new_pairs(self):
        before = ["a", "b", "c", "b"]
        after = ["ab", "c", "b"]

        decrements, increments = pair_delta_after_merge(before, after)

        self.assertIn(("a", "b"), decrements)
        self.assertIn(("b", "c"), decrements)
        self.assertIn(("c", "b"), decrements)

        self.assertIn(("ab", "c"), increments)
        self.assertIn(("c", "b"), increments)

    def test_pair_delta_after_merge_no_change(self):
        before = ["a", "b", "c"]
        after = ["a", "b", "c"]

        decrements, increments = pair_delta_after_merge(before, after)

        self.assertEqual(decrements, [])
        self.assertEqual(increments, [])

    def test_merge_pair_tokens_handles_multiple_matches(self):
        tokens = ["a", "b", "a", "b"]
        result = merge_pair_tokens(tokens, ("a", "b"))
        self.assertEqual(result, ["ab", "ab"])

    def test_pair_delta_after_merge_detects_new_pair_creation(self):
        before = ["a", "b", "x"]
        after = ["ab", "x"]

        decrements, increments = pair_delta_after_merge(before, after)

        self.assertEqual(decrements, [("a", "b")])
        self.assertEqual(increments, [("ab", "x")])


if __name__ == "__main__":
    unittest.main()
