import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

from src.transformer.cache import get_git_metadata, iter_training_text, load_or_create_token_cache
from src.transformer.constants import TOKENIZATION_CACHE_VERSION

class TestCache(unittest.TestCase):
    def test_git_metadata_reports_revision_and_worktree_dirty_state(self):
        for status_output, expected_dirty in (("", False), (" M model.py\n", True)):
            with self.subTest(expected_dirty=expected_dirty), patch(
                "src.transformer.cache.subprocess.run",
                side_effect=[
                    Mock(stdout="abc123\n"),
                    Mock(stdout=status_output),
                ],
            ) as run_git:
                self.assertEqual(get_git_metadata(), ("abc123", expected_dirty))
                self.assertEqual(run_git.call_count, 2)

    def test_tokenization_cache_reuses_tokens_and_word_cache(self):
        vocabulary = {
            "tokens": {"a": 0, "b": 1, "</w>": 2, "a</w>": 3, "b</w>": 4},
            "merges": [["a", "</w>"], ["b", "</w>"]],
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            vocabulary_path = temp_path / "vocabulary.json"
            cache_dir = temp_path / "tokenization_cache"
            vocabulary_path.write_text(json.dumps(vocabulary), encoding="utf-8")

            first_output = io.StringIO()
            with patch(
                "src.transformer.cache.iter_training_text",
                return_value=iter(["A B"]),
            ), redirect_stdout(first_output):
                first_tokens, first_cache_path, first_word_cache_path = (
                    load_or_create_token_cache(
                        vocabulary_path, vocabulary, 8, cache_dir
                    )
                )
            self.assertIn("Token cache not found", first_output.getvalue())
            self.assertIn("Word cache not found", first_output.getvalue())
            expected_metadata = {
                "version": TOKENIZATION_CACHE_VERSION,
                "source": {
                    "type": "wikimedia",
                    "dataset": "wikimedia/wikipedia:20231101.en:train",
                },
                "vocabulary_sha256": hashlib.sha256(
                    vocabulary_path.read_bytes()
                ).hexdigest(),
                "max_tokens": 8,
                "max_articles": 100_000,
            }
            expected_cache_key = hashlib.sha256(
                json.dumps(expected_metadata, sort_keys=True).encode("utf-8")
            ).hexdigest()
            self.assertEqual(
                first_cache_path.name, f"token_ids_{expected_cache_key}.npz"
            )
            self.assertTrue(first_word_cache_path.is_file())
            cache_hit_output = io.StringIO()
            with patch(
                "src.transformer.cache.iter_training_text",
                side_effect=AssertionError("cache should avoid tokenizing again"),
            ), redirect_stdout(cache_hit_output):
                cached_tokens, cached_path, cached_word_cache_path = load_or_create_token_cache(
                    vocabulary_path, vocabulary, 8, cache_dir
                )
            self.assertIn("Token cache found", cache_hit_output.getvalue())

            self.assertEqual(first_tokens, cached_tokens)
            self.assertEqual(first_cache_path, cached_path)
            self.assertEqual(first_word_cache_path, cached_word_cache_path)

            with patch(
                "src.transformer.cache.iter_training_text",
                return_value=iter(["B A"]),
            ), patch(
                "src.transformer.tokenizer.merge_pair_tokens",
                side_effect=AssertionError("word cache should avoid BPE merges"),
            ):
                changed_tokens, changed_cache_path, changed_word_cache_path = (
                    load_or_create_token_cache(
                        vocabulary_path, vocabulary, 1, cache_dir
                    )
                )
            self.assertNotEqual(first_cache_path, changed_cache_path)
            self.assertEqual(changed_tokens, [first_tokens[1]])
            self.assertEqual(first_word_cache_path, changed_word_cache_path)

    def test_word_cache_is_saved_by_token_count_during_tokenization(self):
        vocabulary = {
            "tokens": {"a": 0, "</w>": 1, "a</w>": 2},
            "merges": [["a", "</w>"]],
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            vocabulary_path = temp_path / "vocabulary.json"
            cache_dir = temp_path / "tokenization_cache"
            vocabulary_path.write_text(json.dumps(vocabulary), encoding="utf-8")

            def text_then_fail():
                for _ in range(2):
                    yield "A"
                raise RuntimeError("simulated tokenization interruption")

            output = io.StringIO()
            with patch(
                "src.transformer.cache.iter_training_text",
                return_value=text_then_fail(),
            ), patch(
                "src.transformer.cache.TOKENIZATION_CHECKPOINT_INTERVAL", 2
            ), redirect_stdout(output), self.assertRaisesRegex(
                RuntimeError, "simulated tokenization interruption"
            ):
                load_or_create_token_cache(
                    vocabulary_path, vocabulary, 10000, cache_dir
                )

            self.assertIn("Token cache not found", output.getvalue())
            self.assertIn("Word cache not found", output.getvalue())
            self.assertIn("2 tokens | 1 unique words", output.getvalue())
            word_cache_paths = list(cache_dir.glob("word_ids_*.json"))
            self.assertEqual(len(word_cache_paths), 1)
            with word_cache_paths[0].open("r", encoding="utf-8") as cache_file:
                word_cache = json.load(cache_file)
            self.assertEqual(word_cache["words"], {"a": [2]})
            self.assertEqual(list(cache_dir.glob("token_ids_*.npz")), [])

    def test_training_text_iterator_has_no_article_limit(self):
        import sys
        from types import ModuleType

        dataset_module = ModuleType("datasets")
        dataset_module.load_dataset = Mock(
            return_value=({"text": "article"} for _ in range(101))
        )
        with patch.dict(sys.modules, {"datasets": dataset_module}), patch(
            "src.transformer.cache.Path.mkdir"
        ):
            articles = list(iter_training_text())

        self.assertEqual(len(articles), 101)

    def test_tokenization_cache_invalidates_for_vocabulary_and_token_limit(self):
        vocabulary = {
            "tokens": {"a": 0, "b": 1, "</w>": 2, "a</w>": 3, "b</w>": 4},
            "merges": [["a", "</w>"], ["b", "</w>"]],
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            vocabulary_path = temp_path / "vocabulary.json"
            cache_dir = temp_path / "tokenization_cache"
            vocabulary_path.write_text(json.dumps(vocabulary), encoding="utf-8")

            with patch(
                "src.transformer.cache.iter_training_text",
                side_effect=lambda: iter(["A B"]),
            ):
                full_tokens, full_cache_path, full_word_cache_path = (
                    load_or_create_token_cache(
                        vocabulary_path, vocabulary, 8, cache_dir
                    )
                )
                limited_tokens, limited_cache_path, limited_word_cache_path = (
                    load_or_create_token_cache(
                        vocabulary_path, vocabulary, 1, cache_dir
                    )
                )
                self.assertNotEqual(full_cache_path, limited_cache_path)
                self.assertEqual(len(limited_tokens), 1)
                self.assertEqual(full_word_cache_path, limited_word_cache_path)

                changed_vocabulary = {**vocabulary, "merges": []}
                vocabulary_path.write_text(
                    json.dumps(changed_vocabulary), encoding="utf-8"
                )
                changed_tokens, changed_cache_path, changed_word_cache_path = (
                    load_or_create_token_cache(
                        vocabulary_path,
                        changed_vocabulary,
                        8,
                        cache_dir,
                    )
                )
            self.assertNotEqual(full_cache_path, changed_cache_path)
            self.assertNotEqual(full_word_cache_path, changed_word_cache_path)
            self.assertNotEqual(full_tokens, changed_tokens)


if __name__ == "__main__":
    unittest.main()
