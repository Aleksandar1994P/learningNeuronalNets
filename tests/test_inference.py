import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from inference import run_inference
from src.transformer.checkpoint import save_checkpoint
from src.transformer.model import initialize_parameters


class TestInference(unittest.TestCase):
    def test_run_inference_loads_checkpoint_and_generates_continuation(self):
        vocabulary = {
            "tokens": {"a": 0, "b": 1, "</w>": 2, "a</w>": 3, "b</w>": 4},
            "merges": [["a", "</w>"], ["b", "</w>"]],
        }
        parameters = initialize_parameters(vocab_size=5, d_model=4, seed=3)

        with tempfile.TemporaryDirectory() as temp_dir:
            vocabulary_path = Path(temp_dir) / "vocabulary.json"
            checkpoint_path = Path(temp_dir) / "checkpoint.npz"
            vocabulary_path.write_text(json.dumps(vocabulary), encoding="utf-8")
            save_checkpoint(checkpoint_path, parameters)

            with patch(
                "inference.generate_continuation", return_value="b a"
            ) as generate:
                continuation = run_inference(
                    "a",
                    vocabulary_path,
                    checkpoint_path,
                    d_model=4,
                    sequence_length=8,
                    max_new_tokens=2,
                )

        self.assertEqual(continuation, "b a")
        generate.assert_called_once()
        self.assertEqual(generate.call_args.args[:2], ("a", vocabulary))
        self.assertEqual(generate.call_args.kwargs["sequence_length"], 8)
        self.assertEqual(generate.call_args.kwargs["max_new_tokens"], 2)


if __name__ == "__main__":
    unittest.main()
