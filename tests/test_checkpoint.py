import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.transformer.checkpoint import (
    get_best_checkpoint_path,
    get_latest_checkpoint_path,
    load_checkpoint,
    save_checkpoint,
)
from src.transformer.model import initialize_parameters

class TestCheckpoint(unittest.TestCase):
    def test_checkpoint_path_helpers_reject_missing_run_dir(self):
        with self.assertRaisesRegex(ValueError, "run_dir must not be None"):
            get_latest_checkpoint_path(None)
        with self.assertRaisesRegex(ValueError, "run_dir must not be None"):
            get_best_checkpoint_path(None, 1)

    def test_save_and_load_checkpoint_round_trip(self):
        parameters = initialize_parameters(vocab_size=5, d_model=4, seed=3)

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "nested" / "model.npz"
            save_checkpoint(checkpoint_path, parameters)

            loaded_parameters = load_checkpoint(checkpoint_path, parameters)

            self.assertEqual(set(loaded_parameters), set(parameters))
            for key in parameters:
                np.testing.assert_array_equal(loaded_parameters[key], parameters[key])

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


if __name__ == "__main__":
    unittest.main()
