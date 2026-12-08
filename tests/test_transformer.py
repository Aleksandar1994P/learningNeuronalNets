import csv
import hashlib
import json
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import cupy as cp

from main import train_model
from src.transformer.cache import (
    _get_git_metadata,
    _iter_training_text,
    _load_or_create_token_cache,
)
from src.transformer.checkpoint import load_checkpoint, save_checkpoint
from src.transformer.constants import TOKENIZATION_CACHE_VERSION
from src.transformer.tokenizer import BPETokenizer
from src.transformer.model import (
    _compute_gradients,
    _predict_next_token_id,
    build_sinusoidal_table,
    evaluate_loss,
    initialize_parameters,
    generate_continuation,
    layer_norm,
    layer_norm_backward,
    relu,
    softmax,
)
from src.transformer.optimizer import initialize_adam_state, train_step
from src.transformer.tokenizer import (
    merge_pair_tokens,
    text_to_token_sequence,
)


class TestBPEHelpers(unittest.TestCase):
    def test_default_parameters_use_128_dimensions_and_four_blocks(self):
        parameters = initialize_parameters(vocab_size=7, seed=3)

        self.assertEqual(parameters["embedding"].shape, (7, 128))
        for block_index in range(4):
            prefix = f"block_{block_index}_"
            self.assertEqual(parameters[f"{prefix}wQ"].shape, (128, 128))
            self.assertEqual(parameters[f"{prefix}wO"].shape, (128, 128))

    def test_git_metadata_reports_revision_and_worktree_dirty_state(self):
        for status_output, expected_dirty in (("", False), (" M model.py\n", True)):
            with self.subTest(expected_dirty=expected_dirty), patch(
                "src.transformer.cache.subprocess.run",
                side_effect=[
                    Mock(stdout="abc123\n"),
                    Mock(stdout=status_output),
                ],
            ) as run_git:
                self.assertEqual(_get_git_metadata(), ("abc123", expected_dirty))
                self.assertEqual(run_git.call_count, 2)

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

    def test_bpe_tokenizer_encodes_and_reuses_word_cache(self):
        vocabulary = {
            "tokens": {"a": 0, "b": 1, "</w>": 2, "ab": 3, "ab</w>": 4},
            "merges": [("a", "b"), ("ab", "</w>")],
        }
        tokenizer = BPETokenizer(vocabulary)
        word_cache = {}

        self.assertEqual(tokenizer.encode("AB", word_cache=word_cache), [4])
        self.assertEqual(tokenizer.encode("ab", word_cache=word_cache), [4])
        self.assertEqual(word_cache, {"ab": [4]})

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

    def test_train_model_tokenizes_wikipedia_stream_and_saves_checkpoint(self):
        vocabulary = {
            "tokens": {"a": 0, "b": 1, "</w>": 2, "a</w>": 3, "b</w>": 4},
            "merges": [["a", "</w>"], ["b", "</w>"]],
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            vocabulary_path = temp_path / "vocabulary.json"
            checkpoint_dir = temp_path / "output"
            vocabulary_path.write_text(json.dumps(vocabulary), encoding="utf-8")

            output = io.StringIO()
            with patch(
                "src.transformer.cache._iter_training_text",
                return_value=iter(["A! B 123 A\nB"]),
            ), redirect_stdout(output):
                training = train_model(
                    vocabulary_file=vocabulary_path,
                    max_tokens=8,
                    sequence_length=2,
                    d_model=4,
                    seed=1,
                    checkpoint_dir=checkpoint_dir,
                    inference_phrases=("a", "b"),
                )

            self.assertEqual(training["tokens_seen"], 4)
            self.assertEqual(training["training_tokens_seen"], 2)
            self.assertEqual(training["validation_tokens_seen"], 2)
            self.assertEqual(training["steps"], 1)
            self.assertEqual(len(training["losses"]), 1)
            self.assertEqual(len(training["validation_losses"]), 1)
            self.assertEqual(training["best_validation_loss"], training["validation_losses"][0])
            self.assertTrue(np.all(np.isfinite(training["losses"])))
            self.assertTrue(np.all(np.isfinite(training["validation_losses"])))
            self.assertIsInstance(training["parameters"]["embedding"], cp.ndarray)
            run_dir = Path(training["run_dir"])
            latest_checkpoint_path = run_dir / "latest_checkpoint.npz"
            self.assertEqual(run_dir.parent, checkpoint_dir)
            self.assertRegex(run_dir.name, r"^\d{8}_\d{6}_\d{6}$")
            output_lines = output.getvalue().splitlines()
            self.assertTrue(any("Token cache not found" in line for line in output_lines))
            self.assertTrue(any("Word cache not found" in line for line in output_lines))
            self.assertIn(
                "Training [====================] 100.0% | Epoch 1/1 | Batch 1/1",
                output.getvalue(),
            )
            log_lines = [
                line for line in output_lines
                if line.startswith("Starting epoch ")
                or line.startswith("Epoch ")
                or line.startswith("Inference: ")
            ]
            self.assertEqual(len(log_lines), 4)
            self.assertEqual(log_lines[0], "Starting epoch 1/1")
            self.assertIn("Epoch 1/1", log_lines[1])
            self.assertIn("steps=1", log_lines[1])
            self.assertIn("train_loss=", log_lines[1])
            self.assertIn("validation_loss=", log_lines[1])
            self.assertIn("learning_rate=", log_lines[1])
            self.assertIn("Inference: 'a' ->", log_lines[2])
            self.assertIn("Inference: 'b' ->", log_lines[3])
            epoch_best_checkpoint_paths = list(run_dir.glob("best_checkpoint_epoch_*.npz"))
            self.assertEqual(len(epoch_best_checkpoint_paths), 1)
            self.assertIn("epoch_1", epoch_best_checkpoint_paths[0].name)
            for checkpoint_path in (latest_checkpoint_path, epoch_best_checkpoint_paths[0]):
                self.assertTrue(checkpoint_path.is_file())
                with np.load(checkpoint_path) as saved_parameters:
                    self.assertIn("embedding", saved_parameters.files)
            self.assertFalse(run_dir.joinpath("best_checkpoint.npz").exists())

            log_paths = list(run_dir.glob("training_log_*.csv"))
            self.assertEqual(len(log_paths), 1)
            with log_paths[0].open("r", newline="", encoding="utf-8") as log_file:
                metadata_line = log_file.readline()
                self.assertTrue(metadata_line.startswith("# "))
                metadata = json.loads(metadata_line[2:])
                rows = list(csv.DictReader(log_file))
            self.assertTrue(metadata["git_hash"])
            self.assertTrue(metadata["timestamp"])
            self.assertEqual(metadata["configuration"]["d_model"], 4)
            self.assertEqual(metadata["configuration"]["max_tokens"], 8)
            self.assertEqual(metadata["configuration"]["num_transformer_blocks"], 4)
            self.assertEqual(metadata["configuration"]["num_attention_heads"], 4)
            self.assertEqual(
                metadata["configuration"]["tokenization_checkpoint_interval"],
                10_000_000,
            )
            self.assertEqual(metadata["configuration"]["optimizer"], "Adam")
            self.assertEqual(metadata["configuration"]["adam_beta1"], 0.9)
            self.assertEqual(metadata["configuration"]["adam_beta2"], 0.999)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["epoch"], "1")
            self.assertIn("train_loss", rows[0])
            self.assertIn("validation_loss", rows[0])
            self.assertIn("prediction_a", rows[0])
            self.assertIn("prediction_b", rows[0])
            self.assertEqual(training["training_log_path"], str(log_paths[0]))
            self.assertTrue(Path(training["token_cache_path"]).is_file())
            self.assertTrue(Path(training["word_cache_path"]).is_file())

            with redirect_stdout(io.StringIO()):
                second_training = train_model(
                    vocabulary_file=vocabulary_path,
                    max_tokens=8,
                    sequence_length=2,
                    d_model=4,
                    seed=1,
                    checkpoint_dir=checkpoint_dir,
                    inference_phrases=(),
                )
            self.assertNotEqual(training["run_dir"], second_training["run_dir"])
            self.assertEqual(training["token_cache_path"], second_training["token_cache_path"])
            self.assertEqual(training["word_cache_path"], second_training["word_cache_path"])
            run_paths = [
                path for path in checkpoint_dir.iterdir()
                if path.is_dir() and path.name != "tokenization_cache"
            ]
            self.assertEqual(len(run_paths), 2)
            for run_path in run_paths:
                self.assertEqual(len(list(run_path.glob("training_log_*.csv"))), 1)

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
                "src.transformer.cache._iter_training_text",
                return_value=iter(["A B"]),
            ), redirect_stdout(first_output):
                first_tokens, first_cache_path, first_word_cache_path = (
                    _load_or_create_token_cache(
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
                "src.transformer.cache._iter_training_text",
                side_effect=AssertionError("cache should avoid tokenizing again"),
            ), redirect_stdout(cache_hit_output):
                cached_tokens, cached_path, cached_word_cache_path = _load_or_create_token_cache(
                    vocabulary_path, vocabulary, 8, cache_dir
                )
            self.assertIn("Token cache found", cache_hit_output.getvalue())

            self.assertEqual(first_tokens, cached_tokens)
            self.assertEqual(first_cache_path, cached_path)
            self.assertEqual(first_word_cache_path, cached_word_cache_path)

            with patch(
                "src.transformer.cache._iter_training_text",
                return_value=iter(["B A"]),
            ), patch(
                "src.transformer.tokenizer.merge_pair_tokens",
                side_effect=AssertionError("word cache should avoid BPE merges"),
            ):
                changed_tokens, changed_cache_path, changed_word_cache_path = (
                    _load_or_create_token_cache(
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
                "src.transformer.cache._iter_training_text",
                return_value=text_then_fail(),
            ), patch(
                "src.transformer.cache.TOKENIZATION_CHECKPOINT_INTERVAL", 2
            ), redirect_stdout(output), self.assertRaisesRegex(
                RuntimeError, "simulated tokenization interruption"
            ):
                _load_or_create_token_cache(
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
            articles = list(_iter_training_text())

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
                "src.transformer.cache._iter_training_text",
                side_effect=lambda: iter(["A B"]),
            ):
                full_tokens, full_cache_path, full_word_cache_path = (
                    _load_or_create_token_cache(
                        vocabulary_path, vocabulary, 8, cache_dir
                    )
                )
                limited_tokens, limited_cache_path, limited_word_cache_path = (
                    _load_or_create_token_cache(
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
                    _load_or_create_token_cache(
                        vocabulary_path,
                        changed_vocabulary,
                        8,
                        cache_dir,
                    )
                )
            self.assertNotEqual(full_cache_path, changed_cache_path)
            self.assertNotEqual(full_word_cache_path, changed_word_cache_path)
            self.assertNotEqual(full_tokens, changed_tokens)

    def test_save_and_load_checkpoint_round_trip(self):
        parameters = initialize_parameters(vocab_size=5, d_model=4, seed=3)

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "nested" / "model.npz"
            save_checkpoint(checkpoint_path, parameters)

            loaded_parameters = load_checkpoint(checkpoint_path, parameters)

            self.assertEqual(set(loaded_parameters), set(parameters))
            for key in parameters:
                np.testing.assert_array_equal(loaded_parameters[key], parameters[key])

    def test_train_model_saves_checkpoint_from_lowest_validation_loss(self):
        vocabulary = {
            "tokens": {"a": 0, "b": 1, "</w>": 2, "a</w>": 3, "b</w>": 4},
            "merges": [["a", "</w>"], ["b", "</w>"]],
        }
        validation_losses = iter([0.9, 0.5, 0.7])
        validation_call_count = [0]
        optimizer_states = []

        def fake_train_step(
            token_ids, parameters, positions, learning_rate, optimizer_state=None
        ):
            optimizer_states.append(optimizer_state)
            parameters["block_0_b2"][0] += 1
            return 5.0

        def fake_evaluate_loss(token_ids, parameters, positions):
            validation_call_count[0] += 1
            if validation_call_count[0] == 2:
                log_paths = list(checkpoint_dir.glob("*/training_log_*.csv"))
                self.assertEqual(len(log_paths), 1)
                with log_paths[0].open("r", newline="", encoding="utf-8") as log_file:
                    self.assertTrue(log_file.readline().startswith("# "))
                    rows = list(csv.DictReader(log_file))
                self.assertEqual([row["epoch"] for row in rows], ["1"])
                latest_checkpoint_paths = list(
                    checkpoint_dir.glob("*/latest_checkpoint.npz")
                )
                self.assertEqual(len(latest_checkpoint_paths), 1)
                with np.load(latest_checkpoint_paths[0]) as latest_checkpoint:
                    self.assertEqual(
                        float(latest_checkpoint["block_0_b2"][0]), 11.0
                    )
            return next(validation_losses)

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            vocabulary_path = temp_path / "vocabulary.json"
            checkpoint_dir = temp_path / "checkpoints"
            input_checkpoint_path = temp_path / "starting_weights.npz"
            vocabulary_path.write_text(json.dumps(vocabulary), encoding="utf-8")
            starting_parameters = initialize_parameters(vocab_size=5, d_model=4, seed=1)
            starting_parameters["block_0_b2"][0] = 10.0
            save_checkpoint(input_checkpoint_path, starting_parameters)

            with patch(
                "main.train_step", side_effect=fake_train_step
            ), patch(
                "main.evaluate_loss", side_effect=fake_evaluate_loss
            ), patch(
                "src.transformer.cache._iter_training_text",
                return_value=iter(["A B A B"]),
            ):
                training = train_model(
                    vocabulary_file=vocabulary_path,
                    max_tokens=8,
                    sequence_length=2,
                    epochs=3,
                    d_model=4,
                    seed=1,
                    checkpoint_dir=checkpoint_dir,
                    input_checkpoint_file=input_checkpoint_path,
                    inference_phrases=(),
                )

            initial_parameters = initialize_parameters(vocab_size=5, d_model=4, seed=1)
            best_parameters = load_checkpoint(
                training["best_checkpoint_path"], initial_parameters
            )
            latest_parameters = load_checkpoint(
                Path(training["run_dir"]) / "latest_checkpoint.npz", initial_parameters
            )

            self.assertEqual(training["best_validation_loss"], 0.5)
            self.assertEqual(Path(training["best_checkpoint_path"]).name, "best_checkpoint_epoch_2.npz")
            self.assertEqual(float(best_parameters["block_0_b2"][0]), 12.0)
            self.assertEqual(float(latest_parameters["block_0_b2"][0]), 13.0)
            self.assertEqual(len(optimizer_states), 3)
            self.assertTrue(all(state is optimizer_states[0] for state in optimizer_states))
            with Path(training["training_log_path"]).open(
                "r", newline="", encoding="utf-8"
            ) as log_file:
                self.assertTrue(log_file.readline().startswith("# "))
                epoch_rows = list(csv.DictReader(log_file))
            self.assertEqual([row["epoch"] for row in epoch_rows], ["1", "2", "3"])

    def test_load_checkpoint_rejects_missing_parameter_keys(self):
        parameters = initialize_parameters(vocab_size=5, d_model=4, seed=3)

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "model.npz"
            np.savez_compressed(checkpoint_path, embedding=parameters["embedding"])

            with self.assertRaisesRegex(ValueError, "Missing keys"):
                load_checkpoint(checkpoint_path, parameters)

    def test_load_checkpoint_rejects_wrong_parameter_shape(self):
        parameters = initialize_parameters(vocab_size=5, d_model=4, seed=3)

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "model.npz"
            wrong_parameters = {
                key: np.zeros((1,), dtype=np.float32) if key == "embedding"
                else value
                for key, value in parameters.items()
            }
            np.savez_compressed(checkpoint_path, **wrong_parameters)

            with self.assertRaisesRegex(ValueError, "Invalid checkpoint shape"):
                load_checkpoint(checkpoint_path, parameters)

    def test_train_step_updates_parameters_and_returns_finite_loss(self):
        parameters = initialize_parameters(vocab_size=5, d_model=4, seed=3)
        original_w_out = parameters["w_out"].copy()
        positions = build_sinusoidal_table(2, 4)

        loss = train_step([0, 1, 2], parameters, positions, learning_rate=0.001)

        self.assertTrue(np.isfinite(loss))
        self.assertFalse(np.array_equal(parameters["w_out"], original_w_out))

    def test_adam_state_tracks_steps_and_updates_moments(self):
        parameters = initialize_parameters(vocab_size=5, d_model=4, seed=3)
        positions = build_sinusoidal_table(2, 4)
        original_w_out = parameters["w_out"].copy()
        _, gradients = _compute_gradients([0, 1, 2], parameters, positions)
        optimizer_state = initialize_adam_state(parameters)

        self.assertEqual(optimizer_state["step"], 0)
        for moments in (
            optimizer_state["first_moment"],
            optimizer_state["second_moment"],
        ):
            self.assertTrue(all(np.all(value == 0) for value in moments.values()))

        train_step(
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

        train_step(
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

    def test_multihead_attention_gradients_match_numerical_gradients(self):
        parameters = initialize_parameters(vocab_size=7, d_model=8, seed=7)
        token_ids = [0, 1, 2, 3]
        positions = build_sinusoidal_table(3, 8)
        epsilon = 1e-3
        _, gradients = _compute_gradients(token_ids, parameters, positions)
        for name in (
            "block_0_wQ",
            "block_0_wK",
            "block_0_wV",
            "block_3_wO",
        ):
            index = (0, 0)
            plus_parameters = {
                key: value.copy() for key, value in parameters.items()
            }
            minus_parameters = {
                key: value.copy() for key, value in parameters.items()
            }
            plus_parameters[name][index] += epsilon
            minus_parameters[name][index] -= epsilon
            numerical_gradient = (
                evaluate_loss(token_ids, plus_parameters, positions)
                - evaluate_loss(token_ids, minus_parameters, positions)
            ) / (2 * epsilon)

            self.assertAlmostEqual(
                gradients[name][index], numerical_gradient, delta=5e-5
            )

    def test_prediction_runs_through_all_transformer_blocks(self):
        parameters = initialize_parameters(vocab_size=7, d_model=8, seed=3)
        positions = build_sinusoidal_table(3, 8)

        predicted_token_id = _predict_next_token_id([0, 1, 2], parameters, positions)

        self.assertGreaterEqual(predicted_token_id, 0)
        self.assertLess(predicted_token_id, 7)

    def test_train_step_reduces_loss_on_same_tiny_batch(self):
        parameters = initialize_parameters(vocab_size=5, d_model=4, seed=3)
        positions = build_sinusoidal_table(2, 4)
        token_ids = [0, 1, 2]
        optimizer_state = initialize_adam_state(parameters)

        loss_before = train_step(
            token_ids, parameters, positions, 0.0, optimizer_state=optimizer_state
        )
        train_step(token_ids, parameters, positions, 0.001, optimizer_state=optimizer_state)
        loss_after = train_step(
            token_ids, parameters, positions, 0.0, optimizer_state=optimizer_state
        )

        self.assertLess(loss_after, loss_before)

    def test_generate_continuation_predicts_requested_number_of_tokens(self):
        vocabulary = {
            "tokens": {"a": 0, "b": 1, "</w>": 2, "a</w>": 3, "b</w>": 4},
            "merges": [["a", "</w>"], ["b", "</w>"]],
        }
        parameters = initialize_parameters(vocab_size=5, d_model=4, seed=3)

        with patch(
            "src.transformer.model._predict_next_token_id",
            side_effect=[3, 4, 3, 4, 3],
        ) as predict_next_token:
            continuation = generate_continuation(
                "a", vocabulary, parameters, sequence_length=2, max_new_tokens=5
            )

        self.assertEqual(predict_next_token.call_count, 5)
        self.assertEqual(continuation, "a b a b a")


if __name__ == "__main__":
    unittest.main()
