"""CLI entry point and training orchestration for the Wikipedia Transformer."""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from src.transformer.backend import cp
from src.transformer.cache import _get_git_metadata, _load_or_create_token_cache
from src.transformer.checkpoint import load_checkpoint, save_checkpoint
from src.transformer.constants import (
    ADAM_BETA1,
    ADAM_BETA2,
    ADAM_EPSILON,
    DEFAULT_INFERENCE_PHRASES,
    NUM_ATTENTION_HEADS,
    NUM_TRANSFORMER_BLOCKS,
    TOKENIZATION_CHECKPOINT_INTERVAL,
)
from src.transformer.model import (
    build_sinusoidal_table,
    evaluate_loss,
    generate_continuation,
    initialize_parameters,
)
from src.transformer.optimizer import initialize_adam_state, train_step
from src.transformer.tokenizer import load_vocabulary
from learning.training_logger import TrainingLogger


def train_model(
    vocabulary_file=r"E:\huggingface\wikipedia\vocabulary.json",
    max_tokens=50_000_000,
    sequence_length=32,
    epochs=1,
    learning_rate=0.001,
    d_model=128,
    seed=42,
    checkpoint_dir=None,
    input_checkpoint_file=None,
    validation_fraction=0.1,
    inference_phrases=DEFAULT_INFERENCE_PHRASES,
):
    """Train with cached BPE tokens and per-epoch logs in timestamped run folders."""
    if max_tokens < 2:
        raise ValueError("max_tokens must be at least 2.")
    if sequence_length < 1:
        raise ValueError("sequence_length must be at least 1.")
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be at least 0 and less than 1.")

    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("CuPy training requires an available CUDA GPU.")
    except cp.cuda.runtime.CUDARuntimeError as exc:
        raise RuntimeError("CuPy could not access a CUDA GPU for training.") from exc

    output_root = Path(checkpoint_dir) if checkpoint_dir is not None else None
    token_cache_dir = (
        output_root / "tokenization_cache"
        if output_root is not None
        else Path(vocabulary_file).resolve().parent / "tokenization_cache"
    )
    output_dir = None
    latest_checkpoint_path = None
    best_checkpoint_path = None
    training_log_path = None
    training_logger = None
    token_cache_path = None
    word_cache_path = None
    training_log_fieldnames = [
        "epoch",
        "steps",
        "train_loss",
        "validation_loss",
        "learning_rate",
        *[f"prediction_{phrase}" for phrase in inference_phrases],
    ]
    if output_root is not None:
        output_root.mkdir(parents=True, exist_ok=True)
        started_at = datetime.now().astimezone()
        timestamp = started_at.strftime("%Y%m%d_%H%M%S_%f")
        output_dir = output_root / timestamp
        output_dir.mkdir()
        latest_checkpoint_path = output_dir / "latest_checkpoint.npz"
        training_log_path = output_dir / f"training_log_{timestamp}.csv"
        configuration = {
            "vocabulary_file": str(Path(vocabulary_file).resolve()),
            "max_tokens": max_tokens,
            "sequence_length": sequence_length,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "d_model": d_model,
            "num_transformer_blocks": NUM_TRANSFORMER_BLOCKS,
            "num_attention_heads": NUM_ATTENTION_HEADS,
            "tokenization_checkpoint_interval": TOKENIZATION_CHECKPOINT_INTERVAL,
            "optimizer": "Adam",
            "adam_beta1": ADAM_BETA1,
            "adam_beta2": ADAM_BETA2,
            "adam_epsilon": ADAM_EPSILON,
            "seed": seed,
            "validation_fraction": validation_fraction,
            "input_checkpoint_file": (
                str(Path(input_checkpoint_file).resolve())
                if input_checkpoint_file is not None
                else None
            ),
            "checkpoint_dir": str(output_root.resolve()),
            "inference_phrases": list(inference_phrases),
            "token_cache_dir": str(token_cache_dir.resolve()),
            "word_cache_dir": str(token_cache_dir.resolve()),
        }
        git_hash, git_dirty = _get_git_metadata()
        metadata = {
            "git_hash": git_hash,
            "git_dirty": git_dirty,
            "timestamp": started_at.isoformat(),
            "configuration": configuration,
        }
        training_logger = TrainingLogger(
            training_log_path, metadata, training_log_fieldnames
        )

    vocabulary = load_vocabulary(vocabulary_file, return_payload=True)
    token_map = vocabulary.get("tokens", {})
    if not token_map or not all(isinstance(token_id, int) for token_id in token_map.values()):
        raise ValueError("Vocabulary must contain a non-empty tokens map with integer IDs.")
    vocab_size = max(token_map.values()) + 1
    parameters = initialize_parameters(vocab_size, d_model=d_model, seed=seed)

    if input_checkpoint_file is not None:
        parameters = load_checkpoint(input_checkpoint_file, parameters)
    parameters = {name: cp.asarray(value) for name, value in parameters.items()}
    optimizer_state = initialize_adam_state(parameters)

    token_ids, token_cache_path, word_cache_path = _load_or_create_token_cache(
        vocabulary_file=vocabulary_file,
        vocabulary=vocabulary,
        max_tokens=max_tokens,
        cache_dir=token_cache_dir,
    )
    if len(token_ids) < 2:
        raise ValueError("Training data produced fewer than two BPE tokens.")

    validation_token_count = 0
    if validation_fraction > 0:
        if len(token_ids) < 4:
            raise ValueError("At least four tokens are required for a training/validation split.")
        validation_token_count = max(2, int(len(token_ids) * validation_fraction))
        if validation_token_count > len(token_ids) - 2:
            raise ValueError("The validation split must leave at least two training tokens.")

    training_token_ids = token_ids[:-validation_token_count] if validation_token_count else token_ids
    validation_token_ids = token_ids[-validation_token_count:] if validation_token_count else []

    sequence_length = min(sequence_length, len(training_token_ids) - 1)
    pos_embedding_table = cp.asarray(build_sinusoidal_table(sequence_length, d_model))
    losses = []
    validation_losses = []
    best_validation_loss = None
    batch_starts = range(0, len(training_token_ids) - 1, sequence_length)
    steps_per_epoch = len(batch_starts)
    total_steps = steps_per_epoch * epochs
    progress_width = 20
    for epoch in range(epochs):
        print(f"Starting epoch {epoch + 1}/{epochs}")
        epoch_losses = []
        for step_index, start in enumerate(batch_starts, start=1):
            batch_token_ids = training_token_ids[start:start + sequence_length + 1]
            if len(batch_token_ids) >= 2:
                loss = train_step(
                    batch_token_ids,
                    parameters,
                    pos_embedding_table,
                    learning_rate,
                    optimizer_state=optimizer_state,
                )
                losses.append(loss)
                epoch_losses.append(loss)
            global_step = epoch * steps_per_epoch + step_index
            progress = global_step / total_steps
            completed_width = int(progress_width * progress)
            if completed_width == progress_width:
                progress_bar = "=" * progress_width
            else:
                progress_bar = (
                    "=" * completed_width
                    + ">"
                    + "." * (progress_width - completed_width - 1)
                )
            print(
                f"\rTraining [{progress_bar}] {progress:6.1%} | "
                f"Epoch {epoch + 1}/{epochs} | Batch {step_index}/{steps_per_epoch}",
                end="",
                flush=True,
            )
        print()

        log_line = (
            f"Epoch {epoch + 1}/{epochs} | steps={len(epoch_losses)} | "
            f"train_loss={np.mean(epoch_losses):.6f}"
        )
        validation_loss = None
        if validation_token_ids:
            epoch_validation_losses = []
            for start in range(0, len(validation_token_ids) - 1, sequence_length):
                batch_token_ids = validation_token_ids[start:start + sequence_length + 1]
                if len(batch_token_ids) >= 2:
                    epoch_validation_losses.append(
                        evaluate_loss(batch_token_ids, parameters, pos_embedding_table)
                    )
            validation_loss = float(np.mean(epoch_validation_losses))
            validation_losses.append(validation_loss)
            log_line += f" | validation_loss={validation_loss:.6f}"
            if best_validation_loss is None or validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                if output_dir is not None:
                    for old_best_checkpoint in output_dir.glob("best_checkpoint*.npz"):
                        old_best_checkpoint.unlink()
                    best_checkpoint_path = output_dir / f"best_checkpoint_epoch_{epoch + 1}.npz"
                    save_checkpoint(best_checkpoint_path, parameters)
        print(f"{log_line} | learning_rate={learning_rate:g}")
        epoch_record = {
            "epoch": epoch + 1,
            "steps": len(epoch_losses),
            "train_loss": float(np.mean(epoch_losses)),
            "validation_loss": validation_loss,
            "learning_rate": learning_rate,
        }
        for phrase in inference_phrases:
            continuation = generate_continuation(
                phrase,
                vocabulary,
                parameters,
                sequence_length=sequence_length,
                max_new_tokens=5,
            )
            print(f"Inference: {phrase!r} -> {continuation!r}")
            epoch_record[f"prediction_{phrase}"] = continuation
        if training_logger is not None:
            training_logger.write_epoch(epoch_record)
        if latest_checkpoint_path is not None:
            save_checkpoint(latest_checkpoint_path, parameters)

    return {
        "parameters": parameters,
        "losses": losses,
        "tokens_seen": len(token_ids),
        "training_tokens_seen": len(training_token_ids),
        "validation_tokens_seen": len(validation_token_ids),
        "validation_losses": validation_losses,
        "best_validation_loss": best_validation_loss,
        "best_checkpoint_path": str(best_checkpoint_path) if best_checkpoint_path is not None else None,
        "latest_checkpoint_path": str(latest_checkpoint_path) if latest_checkpoint_path is not None else None,
        "training_log_path": str(training_log_path) if training_log_path is not None else None,
        "token_cache_path": str(token_cache_path),
        "word_cache_path": str(word_cache_path) if word_cache_path is not None else None,
        "run_dir": str(output_dir) if output_dir is not None else None,
        "steps": len(losses),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the small Wikipedia Transformer.")
    parser.add_argument("--vocabulary-file", default=r"E:\huggingface\wikipedia\vocabulary.json")
    parser.add_argument("--max-tokens", type=int, default=50_000_000)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument(
        "--checkpoint-dir",
        default=r"E:\huggingface\wikipedia\school_transformer_128k_adam",
        help="Parent folder for timestamped training runs.",
    )
    parser.add_argument(
        "--input-checkpoint-file",
        help="Optional checkpoint file to load as the starting model weights.",
    )
    args = parser.parse_args(argv)

    training = train_model(
        vocabulary_file=args.vocabulary_file,
        max_tokens=args.max_tokens,
        sequence_length=args.sequence_length,
        d_model=args.d_model,
        epochs=args.epochs,
        checkpoint_dir=args.checkpoint_dir,
        input_checkpoint_file=args.input_checkpoint_file,
    )
    print(
        f"Training complete: {training['steps']} steps, "
        f"{training['tokens_seen']} tokens, final loss {training['losses'][-1]:.4f}"
    )


if __name__ == "__main__":
    main()
