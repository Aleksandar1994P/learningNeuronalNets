import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .constants import TOKENIZATION_CACHE_VERSION, TOKENIZATION_CHECKPOINT_INTERVAL, WORD_TOKEN_CACHE_VERSION
from .tokenizer import BPETokenizer, _ascii_only


def _iter_training_text():
    """Yield streamed Wikipedia articles for BPE tokenization."""
    from datasets import load_dataset

    output_path = Path(r"E:\huggingface\wikipedia")
    output_path.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(
        "wikimedia/wikipedia",
        "20231101.en",
        split="train",
        streaming=True,
        cache_dir=str(output_path),
    )
    for article in dataset:
        text = _ascii_only(article.get("text", "") or "")
        if text:
            yield text

def _sha256_file(file_path):
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as file_stream:
        for chunk in iter(lambda: file_stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _get_git_metadata():
    repository_dir = Path(__file__).resolve().parents[2]
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository_dir,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not revision:
        raise RuntimeError("Git returned an empty commit hash for the training run.")
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repository_dir,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return revision, bool(status.strip())

def _load_word_cache(cache_path, vocabulary_sha256, vocabulary_tokens):
    if not cache_path.is_file():
        return {}
    with cache_path.open("r", encoding="utf-8") as cache_file:
        cache = json.load(cache_file)
    if not isinstance(cache, dict):
        raise ValueError(f"Invalid word cache contents: {cache_path}")
    if (
        cache.get("version") != WORD_TOKEN_CACHE_VERSION
        or cache.get("vocabulary_sha256") != vocabulary_sha256
    ):
        raise ValueError(f"Word cache metadata does not match: {cache_path}")

    words = cache.get("words")
    if not isinstance(words, dict):
        raise ValueError(f"Invalid word cache contents: {cache_path}")
    valid_token_ids = set(vocabulary_tokens.values())
    for word, token_ids in words.items():
        if (
            not isinstance(word, str)
            or not isinstance(token_ids, list)
            or any(type(token_id) is not int or token_id not in valid_token_ids for token_id in token_ids)
        ):
            raise ValueError(f"Invalid word entry in cache: {cache_path}")
    return words

def _save_word_cache(cache_path, vocabulary_sha256, words):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache_path.parent,
            suffix=".json",
            delete=False,
        ) as temp_file:
            temporary_path = Path(temp_file.name)
            json.dump(
                {
                    "version": WORD_TOKEN_CACHE_VERSION,
                    "vocabulary_sha256": vocabulary_sha256,
                    "words": words,
                },
                temp_file,
                separators=(",", ":"),
            )
        os.replace(temporary_path, cache_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

def _load_or_create_token_cache(
    vocabulary_file,
    vocabulary,
    max_tokens,
    cache_dir,
):
    vocabulary_sha256 = _sha256_file(vocabulary_file)
    cache_metadata = {
        "version": TOKENIZATION_CACHE_VERSION,
        "source": {"type": "wikimedia", "dataset": "wikimedia/wikipedia:20231101.en:train"},
        "vocabulary_sha256": vocabulary_sha256,
        "max_tokens": max_tokens,
        "max_articles": 100_000,  # Preserve the previous token-cache key; no article limit is applied.
    }
    cache_key = hashlib.sha256(
        json.dumps(cache_metadata, sort_keys=True).encode("utf-8")
    ).hexdigest()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"token_ids_{cache_key}.npz"
    word_cache_path = (
        cache_dir
        / f"word_ids_{vocabulary_sha256}_v{WORD_TOKEN_CACHE_VERSION}.json"
    )

    if cache_path.is_file():
        print(f"Token cache found: {cache_path}")
        with np.load(cache_path, allow_pickle=False) as cache:
            if cache["cache_key"].item() != cache_key:
                raise ValueError(f"Token cache key mismatch: {cache_path}")
            token_ids = cache["token_ids"]
            if token_ids.ndim != 1 or token_ids.dtype.kind not in "iu":
                raise ValueError(f"Invalid token IDs in cache: {cache_path}")
        return (
            token_ids.tolist(),
            cache_path,
            word_cache_path if word_cache_path.is_file() else None,
        )

    print(f"Token cache not found: {cache_path}; tokenizing Wikipedia.")
    word_cache_exists = word_cache_path.is_file()
    word_cache = _load_word_cache(
        word_cache_path, vocabulary_sha256, vocabulary.get("tokens", {})
    )
    tokenizer = BPETokenizer(vocabulary)
    if word_cache_exists:
        print(f"Word cache found: {len(word_cache):,} unique words")
    else:
        print(f"Word cache not found: {word_cache_path}; starting empty.")
    token_ids = []
    next_cache_checkpoint = TOKENIZATION_CHECKPOINT_INTERVAL
    for text in _iter_training_text():
        token_ids.extend(tokenizer.encode(text, word_cache=word_cache))
        if len(token_ids) >= max_tokens:
            token_ids = token_ids[:max_tokens]
            break
        if len(token_ids) >= next_cache_checkpoint:
            _save_word_cache(word_cache_path, vocabulary_sha256, word_cache)
            print(f"{len(token_ids):,} tokens | {len(word_cache):,} unique words")
            next_cache_checkpoint = (
                len(token_ids) // TOKENIZATION_CHECKPOINT_INTERVAL + 1
            ) * TOKENIZATION_CHECKPOINT_INTERVAL
    _save_word_cache(word_cache_path, vocabulary_sha256, word_cache)

    with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".npz", delete=False) as temp_file:
        temporary_path = Path(temp_file.name)
    try:
        with temporary_path.open("wb") as cache_file:
            np.savez_compressed(
                cache_file,
                cache_key=np.asarray(cache_key),
                token_ids=np.asarray(token_ids, dtype=np.int64),
            )
        os.replace(temporary_path, cache_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return token_ids, cache_path, word_cache_path
