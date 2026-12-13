"""CLI entry point and training orchestration for the Wikipedia Transformer."""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from src.transformer.backend import cp
from src.transformer.cache import get_git_metadata, load_or_create_token_cache
from src.transformer.checkpoint import (
    get_best_checkpoint_path,
    get_latest_checkpoint_path,
    load_checkpoint,
    save_checkpoint,
)
from src.transformer.constants import (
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
from src.transformer.optimizer import adam_train_step, initialize_adam_state
from src.transformer.tokenizer import load_vocabulary
from src.transformer.training_logger import TrainingLogger


def _print_epoch_start(epoch, epochs):
    print(f"Starting epoch {epoch + 1}/{epochs}")


def _print_training_progress(epoch, epochs, step_index, steps_per_epoch, total_steps):
    progress_interval = max(1, (steps_per_epoch + 99) // 100)
    if (
        step_index != 1
        and step_index % progress_interval != 0
        and step_index != steps_per_epoch
    ):
        return

    global_step = epoch * steps_per_epoch + step_index
    progress = global_step / total_steps
    progress_width = 20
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
        end="\n" if step_index == steps_per_epoch else "",
        flush=True,
    )


def _print_epoch_summary(
    epoch,
    epochs,
    step_count,
    train_loss,
    validation_loss,
    learning_rate,
):
    log_line = (
        f"Epoch {epoch + 1}/{epochs} | steps={step_count} | "
        f"train_loss={train_loss:.6f} | validation_loss={validation_loss:.6f}"
    )
    print(f"{log_line} | learning_rate={learning_rate:g}")


def _print_inference_result(phrase, continuation):
    print(f"Inference: {phrase!r} -> {continuation!r}")


def _evaluate_validation_loss(
    validation_token_ids,
    parameters,
    pos_embedding_table,
    sequence_length,
):
    batch_losses = []
    for start in range(0, len(validation_token_ids) - 1, sequence_length):
        batch_token_ids = validation_token_ids[start:start + sequence_length + 1]
        if len(batch_token_ids) >= 2:
            batch_losses.append(
                evaluate_loss(batch_token_ids, parameters, pos_embedding_table)
            )
    return float(np.mean(batch_losses))


def _get_token_cache_dir(checkpoint_dir):
    return Path(checkpoint_dir) / "tokenization_cache"


def _setup_training_run(
    checkpoint_dir,
    token_cache_dir,
    vocabulary_file,
    max_tokens,
    sequence_length,
    epochs,
    learning_rate,
    d_model,
    seed,
    validation_fraction,
    input_checkpoint_file,
    inference_phrases,
):
    output_root = Path(checkpoint_dir)
    started_at = datetime.now().astimezone()
    timestamp = started_at.strftime("%Y%m%d_%H%M%S_%f")
    output_root.mkdir(parents=True, exist_ok=True)
    output_dir = output_root / timestamp
    output_dir.mkdir()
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
    git_hash, git_dirty = get_git_metadata()
    metadata = {
        "git_hash": git_hash,
        "git_dirty": git_dirty,
        "timestamp": started_at.isoformat(),
        "configuration": configuration,
    }
    training_log_fieldnames = [
        "epoch",
        "steps",
        "train_loss",
        "validation_loss",
        "learning_rate",
        *[f"prediction_{phrase}" for phrase in inference_phrases],
    ]
    logger = TrainingLogger(
        output_dir,
        timestamp=timestamp,
        metadata=metadata,
        fieldnames=training_log_fieldnames,
    )
    return output_dir, logger


def train_model(
    vocabulary_file=r"E:\huggingface\wikipedia\vocabulary.json",
    max_tokens=50_000_000,
    sequence_length=32,
    epochs=1,
    learning_rate=0.001,
    d_model=128,
    seed=42,
    *,
    checkpoint_dir,
    input_checkpoint_file=None,
    validation_fraction=0.1,
    inference_phrases=DEFAULT_INFERENCE_PHRASES,
):
    """Train with cached BPE tokens and per-epoch logs in timestamped run folders."""
    if checkpoint_dir is None:
        raise ValueError("checkpoint_dir is required.")
    if max_tokens < 2:
        raise ValueError("max_tokens must be at least 2.")
    if sequence_length < 1:
        raise ValueError("sequence_length must be at least 1.")
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be greater than 0 and less than 1.")

    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("CuPy training requires an available CUDA GPU.")
    except cp.cuda.runtime.CUDARuntimeError as exc:
        raise RuntimeError("CuPy could not access a CUDA GPU for training.") from exc

    token_cache_dir = _get_token_cache_dir(checkpoint_dir)
    output_dir, training_logger = _setup_training_run(
        checkpoint_dir=checkpoint_dir,
        token_cache_dir=token_cache_dir,
        vocabulary_file=vocabulary_file,
        max_tokens=max_tokens,
        sequence_length=sequence_length,
        epochs=epochs,
        learning_rate=learning_rate,
        d_model=d_model,
        seed=seed,
        validation_fraction=validation_fraction,
        input_checkpoint_file=input_checkpoint_file,
        inference_phrases=inference_phrases,
    )
    latest_checkpoint_path = get_latest_checkpoint_path(output_dir)
    best_checkpoint_path = None
    token_cache_path = None
    word_cache_path = None

    vocabulary = load_vocabulary(vocabulary_file, return_payload=True)
    token_map = vocabulary.get("tokens", {})
    if not token_map or not all(isinstance(token_id, int) for token_id in token_map.values()):
        raise ValueError("Vocabulary must contain a non-empty tokens map with integer IDs.")
    vocab_size = max(token_map.values()) + 1
    parameters = initialize_parameters(vocab_size, d_model=d_model, seed=seed)

    if input_checkpoint_file is not None:
        parameters = load_checkpoint(input_checkpoint_file, parameters)
    parameters = {name: cp.asarray(value) for name, value in parameters.items()}
    token_ids, token_cache_path, word_cache_path = load_or_create_token_cache(
        vocabulary_file=vocabulary_file,
        vocabulary=vocabulary,
        max_tokens=max_tokens,
        cache_dir=token_cache_dir,
    )
    
    if len(token_ids) < 4:
        raise ValueError("At least four tokens are required for a training/validation split.")
    validation_token_count = max(2, int(len(token_ids) * validation_fraction))
    if validation_token_count > len(token_ids) - 2:
        raise ValueError("The validation split must leave at least two training tokens.")

    training_token_ids = token_ids[:-validation_token_count]
    validation_token_ids = token_ids[-validation_token_count:]

    sequence_length = min(sequence_length, len(training_token_ids) - 1)
    pos_embedding_table = cp.asarray(build_sinusoidal_table(sequence_length, d_model))
    losses = []
    validation_losses = []
    best_validation_loss = None
    batch_starts = range(0, len(training_token_ids) - 1, sequence_length)
    steps_per_epoch = len(batch_starts)
    total_steps = steps_per_epoch * epochs
    optimizer_state = initialize_adam_state(parameters)
    for epoch in range(epochs):
        _print_epoch_start(epoch, epochs)
        epoch_losses = []
        for step_index, start in enumerate(batch_starts, start=1):
            batch_token_ids = training_token_ids[start:start + sequence_length + 1]
            if len(batch_token_ids) >= 2:
                loss = adam_train_step(
                    batch_token_ids,
                    parameters,
                    pos_embedding_table,
                    learning_rate,
                    optimizer_state=optimizer_state,
                )
                losses.append(loss)
                epoch_losses.append(loss)
            _print_training_progress(
                epoch,
                epochs,
                step_index,
                steps_per_epoch,
                total_steps,
            )

        validation_loss = _evaluate_validation_loss(
            validation_token_ids,
            parameters,
            pos_embedding_table,
            sequence_length,
        )
        validation_losses.append(validation_loss)
        if best_validation_loss is None or validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            for old_best_checkpoint in output_dir.glob("best_checkpoint*.npz"):
                old_best_checkpoint.unlink()
            best_checkpoint_path = get_best_checkpoint_path(
                output_dir, epoch + 1
            )
            save_checkpoint(best_checkpoint_path, parameters)
        _print_epoch_summary(
            epoch,
            epochs,
            len(epoch_losses),
            float(np.mean(epoch_losses)),
            validation_loss,
            learning_rate,
        )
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
            _print_inference_result(phrase, continuation)
            epoch_record[f"prediction_{phrase}"] = continuation
        training_logger.write_epoch(epoch_record)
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
        "latest_checkpoint_path": str(latest_checkpoint_path),
        "training_log_path": str(training_logger.path),
        "token_cache_path": str(token_cache_path),
        "word_cache_path": str(word_cache_path) if word_cache_path is not None else None,
        "run_dir": str(output_dir),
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
        default=r"E:\huggingface\wikipedia\school_transformer_128k_adam\20261212_131912_494893\latest_checkpoint.npz",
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
