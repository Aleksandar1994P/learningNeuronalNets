import csv
import json
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import cupy as cp

from trainSchoolTransformer import (
    build_sinusoidal_table,
    evaluate_loss,
    initialize_parameters,
    generate_continuation,
    layer_norm,
    layer_norm_backward,
    load_checkpoint,
    merge_pair_tokens,
    relu,
    save_checkpoint,
    softmax,
    text_to_token_sequence,
    train_model,
    train_step,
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

    def test_train_model_filters_txt_with_bpe_and_saves_checkpoint(self):
        vocabulary = {
            "tokens": {"a": 0, "b": 1, "</w>": 2, "a</w>": 3, "b</w>": 4},
            "merges": [["a", "</w>"], ["b", "</w>"]],
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            vocabulary_path = temp_path / "vocabulary.json"
            text_path = temp_path / "wikipedia.txt"
            checkpoint_dir = temp_path / "output"
            vocabulary_path.write_text(json.dumps(vocabulary), encoding="utf-8")
            text_path.write_text("A! B 123 A\nB", encoding="utf-8")

            output = io.StringIO()
            with redirect_stdout(output):
                training = train_model(
                    text_file=text_path,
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
            log_lines = output.getvalue().splitlines()
            self.assertEqual(len(log_lines), 3)
            self.assertIn("Epoch 1/1", log_lines[0])
            self.assertIn("steps=1", log_lines[0])
            self.assertIn("train_loss=", log_lines[0])
            self.assertIn("validation_loss=", log_lines[0])
            self.assertIn("learning_rate=", log_lines[0])
            self.assertIn("Inference: 'a' ->", log_lines[1])
            self.assertIn("Inference: 'b' ->", log_lines[2])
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
                rows = list(csv.DictReader(log_file))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["epoch"], "1")
            self.assertIn("train_loss", rows[0])
            self.assertIn("validation_loss", rows[0])
            self.assertIn("prediction_a", rows[0])
            self.assertIn("prediction_b", rows[0])

            with redirect_stdout(io.StringIO()):
                second_training = train_model(
                    text_file=text_path,
                    vocabulary_file=vocabulary_path,
                    max_tokens=8,
                    sequence_length=2,
                    d_model=4,
                    seed=1,
                    checkpoint_dir=checkpoint_dir,
                    inference_phrases=(),
                )
            self.assertNotEqual(training["run_dir"], second_training["run_dir"])
            self.assertEqual(len(list(checkpoint_dir.iterdir())), 2)
            for run_path in checkpoint_dir.iterdir():
                self.assertEqual(len(list(run_path.glob("training_log_*.csv"))), 1)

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

        def fake_train_step(token_ids, parameters, positions, learning_rate):
            parameters["b2"][0] += 1
            return 5.0

        def fake_evaluate_loss(token_ids, parameters, positions):
            return next(validation_losses)

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            vocabulary_path = temp_path / "vocabulary.json"
            text_path = temp_path / "training.txt"
            checkpoint_dir = temp_path / "checkpoints"
            input_checkpoint_path = temp_path / "starting_weights.npz"
            vocabulary_path.write_text(json.dumps(vocabulary), encoding="utf-8")
            text_path.write_text("A B A B", encoding="utf-8")
            starting_parameters = initialize_parameters(vocab_size=5, d_model=4, seed=1)
            starting_parameters["b2"][0] = 10.0
            save_checkpoint(input_checkpoint_path, starting_parameters)

            with patch(
                "trainSchoolTransformer.train_step", side_effect=fake_train_step
            ), patch(
                "trainSchoolTransformer.evaluate_loss", side_effect=fake_evaluate_loss
            ):
                training = train_model(
                    text_file=text_path,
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
            self.assertEqual(float(best_parameters["b2"][0]), 12.0)
            self.assertEqual(float(latest_parameters["b2"][0]), 13.0)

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

        loss_before = train_step(token_ids, parameters, positions, learning_rate=0.0)
        train_step(token_ids, parameters, positions, learning_rate=0.001)
        loss_after = train_step(token_ids, parameters, positions, learning_rate=0.0)

        self.assertLess(loss_after, loss_before)

    def test_generate_continuation_predicts_requested_number_of_tokens(self):
        vocabulary = {
            "tokens": {"a": 0, "b": 1, "</w>": 2, "a</w>": 3, "b</w>": 4},
            "merges": [["a", "</w>"], ["b", "</w>"]],
        }
        parameters = initialize_parameters(vocab_size=5, d_model=4, seed=3)

        with patch(
            "trainSchoolTransformer._predict_next_token_id",
            side_effect=[3, 4, 3, 4, 3],
        ) as predict_next_token:
            continuation = generate_continuation(
                "a", vocabulary, parameters, sequence_length=2, max_new_tokens=5
            )

        self.assertEqual(predict_next_token.call_count, 5)
        self.assertEqual(continuation, "a b a b a")


if __name__ == "__main__":
    unittest.main()
