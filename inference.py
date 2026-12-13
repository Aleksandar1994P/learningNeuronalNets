"""Inference-only CLI for the Wikipedia Transformer."""

import argparse

from src.transformer.checkpoint import load_checkpoint
from src.transformer.model import generate_continuation, initialize_parameters
from src.transformer.tokenizer import load_vocabulary


def run_inference(
    prompt,
    vocabulary_file,
    checkpoint_file,
    *,
    d_model=128,
    sequence_length=512,
    max_new_tokens=50,
):
    """Load a trained checkpoint and generate a continuation for the prompt."""
    vocabulary = load_vocabulary(vocabulary_file, return_payload=True)
    token_map = vocabulary.get("tokens", {})
    if not token_map or not all(
        isinstance(token_id, int) for token_id in token_map.values()
    ):
        raise ValueError("Vocabulary must contain a non-empty tokens map with integer IDs.")

    parameters = initialize_parameters(
        vocab_size=max(token_map.values()) + 1,
        d_model=d_model,
    )
    parameters = load_checkpoint(checkpoint_file, parameters)
    return generate_continuation(
        prompt,
        vocabulary,
        parameters,
        sequence_length=sequence_length,
        max_new_tokens=max_new_tokens,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate text from a trained Wikipedia Transformer checkpoint."
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        default="The quick brown fox jumps over the lazy dog",
        help="Text prompt to continue.",
    )
    parser.add_argument(
        "--vocabulary-file",
        default=r"E:\huggingface\wikipedia\vocabulary.json",
    )
    parser.add_argument(
        "--checkpoint-file",
        default=(
            r"E:\huggingface\wikipedia\school_transformer_128k_adam"
            r"\20261213_082442_838604\best_checkpoint_epoch_10.npz"
        ),
    )
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    args = parser.parse_args(argv)

    continuation = run_inference(
        args.prompt,
        args.vocabulary_file,
        args.checkpoint_file,
        d_model=args.d_model,
        sequence_length=args.sequence_length,
        max_new_tokens=args.max_new_tokens,
    )
    print(f"Inference: {args.prompt!r} -> {continuation!r}")


if __name__ == "__main__":
    main()
