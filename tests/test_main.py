import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import cupy as cp

from main import train_model
from src.transformer.checkpoint import load_checkpoint, save_checkpoint
from src.transformer.model import build_sinusoidal_table, evaluate_loss, initialize_parameters

class TestMain(unittest.TestCase):
    def test_checkpoint_dir_is_required(self):
        with self.assertRaises(TypeError):
            train_model()
        with self.assertRaisesRegex(ValueError, "checkpoint_dir is required"):
            train_model(checkpoint_dir=None)

    def test_validation_fraction_must_be_positive(self):
        with self.assertRaisesRegex(
            ValueError, "validation_fraction must be greater than 0 and less than 1"
        ):
            train_model(checkpoint_dir="unused", validation_fraction=0)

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
                "src.transformer.cache.iter_training_text",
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
            metadata = json.loads(
                (run_dir / "training_metadata.json").read_text(encoding="utf-8")
            )
            with log_paths[0].open("r", newline="", encoding="utf-8") as log_file:
                reader = csv.DictReader(log_file)
                self.assertEqual(reader.fieldnames[0], "epoch")
                rows = list(reader)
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

    def test_progress_updates_are_throttled_for_long_epochs(self):
        vocabulary = {
            "tokens": {"a": 0, "b": 1, "</w>": 2, "a</w>": 3, "b</w>": 4},
            "merges": [["a", "</w>"], ["b", "</w>"]],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            vocabulary_path = Path(temp_dir) / "vocabulary.json"
            vocabulary_path.write_text(json.dumps(vocabulary), encoding="utf-8")
            output = io.StringIO()
            cached_tokens = [0, 1] * 101

            with patch(
                "main.load_or_create_token_cache",
                return_value=(cached_tokens, Path(temp_dir) / "token_ids.npz", None),
            ), patch("main.adam_train_step", return_value=0.1), redirect_stdout(output):
                training = train_model(
                    vocabulary_file=vocabulary_path,
                    max_tokens=len(cached_tokens),
                    sequence_length=1,
                    d_model=4,
                    checkpoint_dir=Path(temp_dir) / "checkpoints",
                    validation_fraction=0.02,
                    inference_phrases=(),
                )

        progress_updates = output.getvalue().count("\rTraining [")
        self.assertEqual(training["steps"], 197)
        self.assertGreater(progress_updates, 1)
        self.assertLessEqual(progress_updates, 100)
        self.assertIn("Batch 197/197", output.getvalue())

    def test_full_size_training_loop_overfits_one_token_window(self):
        vocabulary = {
            "tokens": {f"token_{token_id}": token_id for token_id in range(8192)},
            "merges": [],
        }
        token_window = [0] + [1] * 63
        cached_tokens = token_window + [1, 1]

        with tempfile.TemporaryDirectory() as temp_dir:
            vocabulary_path = Path(temp_dir) / "vocabulary.json"
            vocabulary_path.write_text(json.dumps(vocabulary), encoding="utf-8")
            output = io.StringIO()
            with patch(
                "main.load_or_create_token_cache",
                return_value=(cached_tokens, Path(temp_dir) / "token_ids.npz", None),
            ), patch("main.save_checkpoint"), redirect_stdout(output):
                training = train_model(
                    vocabulary_file=vocabulary_path,
                    max_tokens=len(cached_tokens),
                    sequence_length=len(token_window) - 1,
                    epochs=200,
                    learning_rate=0.03,
                    d_model=128,
                    seed=7,
                    checkpoint_dir=Path(temp_dir) / "checkpoints",
                    validation_fraction=0.03,
                    inference_phrases=(),
                )

        positional_table = cp.asarray(
            build_sinusoidal_table(len(token_window) - 1, 128)
        )
        final_loss = evaluate_loss(
            token_window, training["parameters"], positional_table
        )
        self.assertEqual(training["steps"], 200)
        self.assertEqual(training["training_tokens_seen"], 64)
        self.assertEqual(training["validation_tokens_seen"], 2)
        self.assertLess(training["losses"][-1], 0.01)
        self.assertLess(final_loss, 0.01)

    def test_train_model_saves_checkpoint_from_lowest_validation_loss(self):
        vocabulary = {
            "tokens": {"a": 0, "b": 1, "</w>": 2, "a</w>": 3, "b</w>": 4},
            "merges": [["a", "</w>"], ["b", "</w>"]],
        }
        validation_losses = iter([0.9, 0.5, 0.7])
        validation_call_count = [0]
        training_batches = []

        def fake_adam_train_step(
            token_ids, parameters, positions, learning_rate, optimizer_state
        ):
            training_batches.append(token_ids)
            parameters["block_0_b2"][0] += 1
            return 5.0

        def fake_evaluate_loss(token_ids, parameters, positions):
            validation_call_count[0] += 1
            if validation_call_count[0] == 2:
                log_paths = list(checkpoint_dir.glob("*/training_log_*.csv"))
                self.assertEqual(len(log_paths), 1)
                with log_paths[0].open("r", newline="", encoding="utf-8") as log_file:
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

            with patch("main.adam_train_step", side_effect=fake_adam_train_step), patch(
                "main.evaluate_loss", side_effect=fake_evaluate_loss
            ), patch(
                "src.transformer.cache.iter_training_text",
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
            self.assertEqual(len(training_batches), 3)
            with Path(training["training_log_path"]).open(
                "r", newline="", encoding="utf-8"
            ) as log_file:
                epoch_rows = list(csv.DictReader(log_file))
            self.assertEqual([row["epoch"] for row in epoch_rows], ["1", "2", "3"])


if __name__ == "__main__":
    unittest.main()
