import csv
from datetime import datetime
from email.mime import text
from pathlib import Path
from collections import Counter
import heapq
import json
import re

import numpy as np
from numpy import inf

DEFAULT_INFERENCE_PHRASES = (
    "I went to",
    "The weather was",
    "People in the",
    "One of the",
    "At the end of",
)

'''
                         DECODER-ONLY TRANSFORMER
                      (what you need for next-char prediction)

Input: character ids, e.g. [ 'h','e','l','l' ]  (seq_len = 4)
     │
     ▼
┌───────────────────────────────────┐
│  Token Embedding                  │   lookup table
│  shape: (vocab_size, d_model)     │   id -> vector of length d_model
└───────────────┬────────────────────┘
                ▼
        (seq_len × d_model) matrix
                │
                ▼
        +  Positional Encoding        (same shape, added elementwise)
                │
                ▼
┌────────────────────────────────────────────┐
│           Decoder Block   (×N)              │
│                                              │
│   ┌──────────────────────────────────┐      │
│   │  Masked Multi-Head                │      │
│   │  Self-Attention                   │      │
│   │  (each position sees only         │      │
│   │   itself + earlier positions)     │      │
│   └────────────┬───────────────────────┘     │
│                ▼                              │
│         Add (residual) & LayerNorm            │
│                │                              │
│                ▼                              │
│   ┌──────────────────────────────────┐       │
│   │  Feed-Forward                     │       │
│   │  Linear -> ReLU -> Linear         │       │
│   └────────────┬───────────────────────┘      │
│                ▼                              │
│         Add (residual) & LayerNorm            │
└────────────────┬─────────────────────────────┘
                  │  (stack N of these blocks)
                  ▼
        (seq_len × d_model) matrix
                  │
                  ▼
        Linear projection  → (seq_len × vocab_size)
                  │
                  ▼
               Softmax
                  │
                  ▼
     Probability distribution over next character,
        taken from the LAST position's output
'''
def relu(x):
	return np.maximum(0, x)

def softmax(x, axis=-1):
	"""Compute the softmax of each element along an axis of X."""
	x_max = np.max(x, axis=axis, keepdims=True)
	e_x = np.exp(x - x_max)
	return e_x / np.sum(e_x, axis=axis, keepdims=True)

def _ascii_only(text):
	"""Keep only extended ASCII characters (0-255) and remove everything else."""
	if not isinstance(text, str):
		text = str(text)
	return "".join(char for char in text if ord(char) < 256)


def download_wikipedia(
	output_dir=r"E:\huggingface\wikipedia",
	config="20231101.en",
	split="train",
	max_articles=inf,
):
	"""Download a manageable article-count slice of Wikipedia for a lightweight BPE run."""
	from datasets import load_dataset

	output_path = Path(output_dir)
	output_path.mkdir(parents=True, exist_ok=True)

	dataset = load_dataset(
		"wikimedia/wikipedia",
		config,
		split=split,
		streaming=True,
		cache_dir=str(output_path),
	)

	limited = []
	for article_index, article in enumerate(dataset):
		if article_index >= max_articles:
			break

		text = _ascii_only(article.get("text", "") or "")
		if not text:
			continue

		limited.append({"text": text})

	return limited


def merge_pair_tokens(lst, pair):
    left, right = pair
    result = []
    i = 0
    while i < len(lst):
        if i + 1 < len(lst) and lst[i] == left and lst[i + 1] == right:
            result.append(left + right)
            i += 2
        else:
            result.append(lst[i])
            i += 1
    return result

def build_bpe_vocabulary(
	dataset,
	output_file=r"E:\huggingface\wikipedia\vocabulary.json",
	vocab_size=8192,
):
	"""Build a char-pair-encoding vocabulary from Wikipedia text."""
	word_counts = Counter()
	article_count = 0

	for article in dataset:
		text = article.get("text", "") or ""
		if not text:
			continue

		article_count += 1
		tokens = re.findall(r"[a-zA-Z]+", text.lower())
		word_counts.update(tokens)

	if not word_counts:
		raise ValueError("No text found in the limited Wikipedia sample.")

	vocabulary = {word: list(word) + ["</w>"] for word in word_counts}
	pair_counts = Counter()
	pair_locations = {}
	merged_symbol = ""
	merged_list = []
	vocabulary_dict = {symbol: i for i, symbol in enumerate(sorted({symbol for word in vocabulary.values() for symbol in word}))}

	for word in vocabulary.keys():
		for left, right in zip(vocabulary[word], vocabulary[word][1:]):
				pair_counts[(left, right)] += word_counts[word]
				pair_locations.setdefault((left, right), set()).add(word)
	best_pair = pair_counts.most_common(1)[0][0]
	merged_list.append(best_pair)
	merged_symbol = "".join(best_pair)
	pair_counts.pop(best_pair, None)
	vocabulary_dict[merged_symbol] = len(vocabulary_dict)

	while len(vocabulary_dict) < vocab_size:
		for word in list(pair_locations[best_pair]):        # snapshot: safe to mutate original
			before = vocabulary[word]
			for pair in zip(before, before[1:]):
				pair_counts[pair] -= word_counts[word]
				pair_locations[pair].discard(word)           # set, not list

			merged = merge_pair_tokens(before, best_pair)
			vocabulary[word] = merged

			for pair in zip(merged, merged[1:]):
				pair_counts[pair] += word_counts[word]
				pair_locations.setdefault(pair, set()).add(word)

		pair_counts.pop(best_pair, None)
		best_pair = pair_counts.most_common(1)[0][0]
		merged_symbol = "".join(best_pair)
		merged_list.append(best_pair)
		if merged_symbol not in vocabulary_dict:
			vocabulary_dict[merged_symbol] = len(vocabulary_dict)


	result = {
		"algorithm": "byte-pair encoding",
		"articles_used": article_count,
		"vocab_size": len(vocabulary_dict),
		"tokens": {token: idx for token, idx in vocabulary_dict.items()},
		"merges": merged_list,
	}

	output_path = Path(output_file)
	output_path.parent.mkdir(parents=True, exist_ok=True)


	output_path.write_text(json.dumps(result), encoding="utf-8")
	return result


def load_vocabulary(vocabulary_file=r"E:\huggingface\wikipedia\vocabulary.json", return_payload=False):
	"""Load a serialized BPE vocabulary JSON file and optionally return the full payload."""
	path = Path(vocabulary_file)
	if not path.exists():
		raise FileNotFoundError(f"Vocabulary file not found: {path}")

	with path.open("r", encoding="utf-8") as f:
		payload = json.load(f)

	if not isinstance(payload, dict):
		raise ValueError(f"Unsupported vocabulary format in {path}")

	if return_payload:
		return payload
	if "tokens" in payload:
		return payload["tokens"]
	return payload


def text_to_token_sequence(text, vocabulary=None, vocabulary_file=r"E:\huggingface\wikipedia\vocabulary.json"):
	"""Convert input text into a token-id sequence using the learned BPE merge rules."""
	if vocabulary is None:
		payload = load_vocabulary(vocabulary_file, return_payload=True)
		vocabulary_tokens = payload.get("tokens", {})
		merges = payload.get("merges", [])
	elif isinstance(vocabulary, dict) and "tokens" in vocabulary:
		vocabulary_tokens = vocabulary["tokens"]
		merges = vocabulary.get("merges", [])
	else:
		vocabulary_tokens = vocabulary
		merges = []
		if Path(vocabulary_file).exists():
			payload = load_vocabulary(vocabulary_file, return_payload=True)
			merges = payload.get("merges", [])

	if not isinstance(vocabulary_tokens, dict):
		raise TypeError("Vocabulary must be a dictionary mapping token -> token_id.")

	if text is None:
		return []
	text = str(text).lower()
	if not text:
		return []

	words = re.findall(r"[a-zA-Z]+", text)
	if not words:
		return []

	sequence = []
	for word in words:
		symbols = list(word) + ["</w>"]
		for pair in merges:
			symbols = merge_pair_tokens(symbols, pair)

		for symbol in symbols:
			if symbol not in vocabulary_tokens:
				raise KeyError(f"Token {symbol!r} is not present in the vocabulary.")
			sequence.append(vocabulary_tokens[symbol])

	return sequence


def build_sinusoidal_table(max_seq_len, d_model):
    """Pure formula — no randomness, no training, computed once."""
    pos_embedding_table = np.zeros((max_seq_len, d_model))

    for pos in range(max_seq_len):
        for i in range(0, d_model, 2):
            angle = pos / (10000 ** (i / d_model))
            pos_embedding_table[pos, i]     = np.sin(angle)
            if i + 1 < d_model:
                pos_embedding_table[pos, i + 1] = np.cos(angle)

    return pos_embedding_table

def layer_norm(x, gamma, beta, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    x_norm = (x - mu) / np.sqrt(var + eps)
    return gamma * x_norm + beta


def layer_norm_backward(dout, x, gamma, beta, eps=1e-5):
    """Backward pass for layer normalization on the last axis."""
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    x_hat = (x - mu) / np.sqrt(var + eps)

    dgamma = np.sum(dout * x_hat, axis=tuple(range(dout.ndim - 1)))
    dbeta = np.sum(dout, axis=tuple(range(dout.ndim - 1)))

    dx_hat = dout * gamma
    n = x.shape[-1]
    dx = (1.0 / np.sqrt(var + eps)) * (
        (dx_hat * n) - np.sum(dx_hat, axis=-1, keepdims=True)
        - x_hat * np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
    ) / n
    return dx, dgamma, dbeta


def softmax_backward(softmax_out, dout, axis=-1):
    """Numerically stable backward pass for softmax."""
    dx = softmax_out * dout
    dx = dx - softmax_out * np.sum(dx, axis=axis, keepdims=True)
    return dx


def initialize_parameters(vocab_size, d_model=16, seed=None):
    """Create trainable Transformer parameters with variance-scaled weights."""
    rng = np.random.default_rng(seed)
    ffn_dim = 4 * d_model

    def weight(shape, fan_in, fan_out):
        scale = np.sqrt(2.0 / (fan_in + fan_out))
        return rng.normal(0.0, scale, shape).astype(np.float32)

    return {
        "embedding": rng.normal(0.0, 0.02, (vocab_size, d_model)).astype(np.float32),
        "wQ": weight((d_model, d_model), d_model, d_model),
        "wK": weight((d_model, d_model), d_model, d_model),
        "wV": weight((d_model, d_model), d_model, d_model),
        "w1": weight((d_model, ffn_dim), d_model, ffn_dim),
        "b1": np.zeros(ffn_dim, dtype=np.float32),
        "w2": weight((ffn_dim, d_model), ffn_dim, d_model),
        "b2": np.zeros(d_model, dtype=np.float32),
        "w_out": weight((d_model, vocab_size), d_model, vocab_size),
        "gamma1": np.ones(d_model, dtype=np.float32),
        "beta1": np.zeros(d_model, dtype=np.float32),
        "gamma2": np.ones(d_model, dtype=np.float32),
        "beta2": np.zeros(d_model, dtype=np.float32),
    }


def save_checkpoint(checkpoint_file, parameters):
    """Save model parameters to a compressed NumPy checkpoint."""
    if checkpoint_file is None:
        raise ValueError("checkpoint_file must not be None.")
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("parameters must be a non-empty dictionary.")

    checkpoint_path = Path(checkpoint_file)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(checkpoint_path, **parameters)


def load_checkpoint(checkpoint_file, parameters):
    """Load model parameters from a checkpoint and validate them against the model."""
    if checkpoint_file is None:
        raise ValueError("checkpoint_file must not be None.")
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("parameters must be a non-empty dictionary.")

    checkpoint_path = Path(checkpoint_file)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    with np.load(checkpoint_path, allow_pickle=False) as checkpoint:
        expected_keys = set(parameters)
        checkpoint_keys = set(checkpoint.files)
        if checkpoint_keys != expected_keys:
            missing = sorted(expected_keys - checkpoint_keys)
            unexpected = sorted(checkpoint_keys - expected_keys)
            raise ValueError(
                f"Invalid checkpoint. Missing keys: {missing}; unexpected keys: {unexpected}"
            )

        loaded_parameters = {}
        for key in parameters:
            saved_array = checkpoint[key]
            if saved_array.shape != parameters[key].shape:
                raise ValueError(
                    f"Invalid checkpoint shape for {key}: expected "
                    f"{parameters[key].shape}, got {saved_array.shape}"
                )
            loaded_parameters[key] = np.asarray(saved_array, dtype=np.float32)

    return loaded_parameters


def train_step(token_ids, parameters, pos_embedding_table, learning_rate):
    """Run one causal next-token training step and update parameters in place."""
    token_ids = np.asarray(token_ids, dtype=np.int64)
    if token_ids.ndim != 1 or len(token_ids) < 2:
        raise ValueError("A training step requires at least two token IDs.")

    d_model = parameters["embedding"].shape[1]
    input_ids = token_ids[:-1]
    target_ids = token_ids[1:]
    embedded_inputs = parameters["embedding"][input_ids] + pos_embedding_table[:len(input_ids)]

    Q = embedded_inputs @ parameters["wQ"]
    K = embedded_inputs @ parameters["wK"]
    V = embedded_inputs @ parameters["wV"]
    scores = Q @ K.T / np.sqrt(d_model)
    causal_mask = np.tril(np.ones_like(scores, dtype=bool))
    scores = np.where(causal_mask, scores, -np.inf)
    weights = softmax(scores, axis=-1)
    attn_out = weights @ V

    residual1 = embedded_inputs + attn_out
    x1 = layer_norm(residual1, parameters["gamma1"], parameters["beta1"])
    ff_hidden_pre = x1 @ parameters["w1"] + parameters["b1"]
    ff_hidden = relu(ff_hidden_pre)
    ff_output = ff_hidden @ parameters["w2"] + parameters["b2"]
    ff_input = x1 + ff_output
    x = layer_norm(ff_input, parameters["gamma2"], parameters["beta2"])
    probs = softmax(x @ parameters["w_out"], axis=-1)

    error = -np.mean(np.log(np.clip(probs[np.arange(len(target_ids)), target_ids], 1e-12, 1.0)))
    gradient_logits = probs.copy()
    gradient_logits[np.arange(len(target_ids)), target_ids] -= 1
    gradient_logits /= len(target_ids)

    gradient_w_out = x.T @ gradient_logits
    d_x = gradient_logits @ parameters["w_out"].T
    d_ff_input, d_gamma2, d_beta2 = layer_norm_backward(
        d_x, ff_input, parameters["gamma2"], parameters["beta2"]
    )

    gradient_w2 = ff_hidden.T @ d_ff_input
    gradient_b2 = d_ff_input.sum(axis=0)
    d_ff_hidden_pre = (d_ff_input @ parameters["w2"].T) * (ff_hidden_pre > 0)
    gradient_w1 = x1.T @ d_ff_hidden_pre
    gradient_b1 = d_ff_hidden_pre.sum(axis=0)

    # The input to the feed-forward sublayer also receives the residual gradient.
    d_x1 = d_ff_input + d_ff_hidden_pre @ parameters["w1"].T
    d_residual1, d_gamma1, d_beta1 = layer_norm_backward(
        d_x1, residual1, parameters["gamma1"], parameters["beta1"]
    )

    dV = weights.T @ d_residual1
    d_weights = d_residual1 @ V.T
    d_scores = softmax_backward(weights, d_weights, axis=-1)
    d_scores = np.where(causal_mask, d_scores, 0.0)
    dQ = d_scores @ K / np.sqrt(d_model)
    dK = d_scores.T @ Q / np.sqrt(d_model)

    gradients = {
        "embedding": np.zeros_like(parameters["embedding"]),
        "wQ": embedded_inputs.T @ dQ,
        "wK": embedded_inputs.T @ dK,
        "wV": embedded_inputs.T @ dV,
        "w1": gradient_w1,
        "b1": gradient_b1,
        "w2": gradient_w2,
        "b2": gradient_b2,
        "w_out": gradient_w_out,
        "gamma1": d_gamma1,
        "beta1": d_beta1,
        "gamma2": d_gamma2,
        "beta2": d_beta2,
    }
    d_embedded_inputs = (
        d_residual1
        + dQ @ parameters["wQ"].T
        + dK @ parameters["wK"].T
        + dV @ parameters["wV"].T
    )
    np.add.at(gradients["embedding"], input_ids, d_embedded_inputs)

    for name, gradient in gradients.items():
        parameters[name] -= learning_rate * gradient

    return float(error)


def _predict_next_token_id(token_ids, parameters, pos_embedding_table):
    """Return the greedy next-token prediction for an encoded context."""
    token_ids = np.asarray(token_ids, dtype=np.int64)
    if token_ids.ndim != 1 or len(token_ids) < 1:
        raise ValueError("Inference requires at least one input token.")
    token_ids = token_ids[-len(pos_embedding_table):]
    d_model = parameters["embedding"].shape[1]
    embedded_inputs = (
        parameters["embedding"][token_ids] + pos_embedding_table[:len(token_ids)]
    )

    Q = embedded_inputs @ parameters["wQ"]
    K = embedded_inputs @ parameters["wK"]
    V = embedded_inputs @ parameters["wV"]
    scores = Q @ K.T / np.sqrt(d_model)
    causal_mask = np.tril(np.ones_like(scores, dtype=bool))
    weights = softmax(np.where(causal_mask, scores, -np.inf), axis=-1)
    attn_out = weights @ V

    residual1 = embedded_inputs + attn_out
    x1 = layer_norm(residual1, parameters["gamma1"], parameters["beta1"])
    ff_hidden = relu(x1 @ parameters["w1"] + parameters["b1"])
    ff_output = ff_hidden @ parameters["w2"] + parameters["b2"]
    x = layer_norm(x1 + ff_output, parameters["gamma2"], parameters["beta2"])
    return int(np.argmax((x @ parameters["w_out"])[-1]))


def decode_token_sequence(token_ids, vocabulary):
    token_by_id = {token_id: token for token, token_id in vocabulary["tokens"].items()}
    missing_ids = sorted(set(token_ids) - set(token_by_id))
    if missing_ids:
        raise ValueError(f"Token IDs are missing from the vocabulary: {missing_ids}")
    return "".join(token_by_id[token_id] for token_id in token_ids).replace("</w>", " ").strip()


def generate_continuation(text, vocabulary, parameters, sequence_length=32, max_new_tokens=5):
    """Generate a greedy continuation of up to max_new_tokens BPE tokens."""
    if sequence_length < 1:
        raise ValueError("sequence_length must be at least 1.")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1.")

    token_ids = text_to_token_sequence(text, vocabulary)
    if not token_ids:
        raise ValueError("The inference prompt must produce at least one token.")

    d_model = parameters["embedding"].shape[1]
    pos_embedding_table = build_sinusoidal_table(sequence_length, d_model)
    generated_token_ids = []
    for _ in range(max_new_tokens):
        next_token_id = _predict_next_token_id(
            token_ids, parameters, pos_embedding_table
        )
        generated_token_ids.append(next_token_id)
        token_ids.append(next_token_id)

    return decode_token_sequence(generated_token_ids, vocabulary)


def _iter_training_text(text_file=None, max_articles=100):
    """Yield TXT lines or streamed Wikipedia articles for BPE tokenization."""
    if text_file is not None:
        path = Path(text_file)
        if not path.is_file():
            raise FileNotFoundError(f"Training text file not found: {path}")
        with path.open("r", encoding="utf-8") as text_stream:
            for line in text_stream:
                yield _ascii_only(line)
        return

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
    for article_index, article in enumerate(dataset):
        if article_index >= max_articles:
            break
        text = _ascii_only(article.get("text", "") or "")
        if text:
            yield text


def train_model(
    text_file=None,
    vocabulary_file=r"E:\huggingface\wikipedia\vocabulary.json",
    max_tokens=32768,
    sequence_length=32,
    epochs=1,
    learning_rate=0.001,
    d_model=16,
    max_articles=100,
    seed=42,
    checkpoint_dir=None,
    validation_fraction=0.1,
    inference_phrases=DEFAULT_INFERENCE_PHRASES,
):
    """Train on a bounded Wikipedia TXT/dataset sample using the saved BPE vocabulary."""
    if max_tokens < 2:
        raise ValueError("max_tokens must be at least 2.")
    if sequence_length < 1:
        raise ValueError("sequence_length must be at least 1.")
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if max_articles < 1:
        raise ValueError("max_articles must be at least 1.")
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be at least 0 and less than 1.")

    output_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
    latest_checkpoint_path = None
    best_checkpoint_path = None
    training_log_path = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        latest_checkpoint_path = output_dir / "latest_checkpoint.npz"
        best_checkpoint_path = output_dir / "best_checkpoint.npz"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        training_log_path = output_dir / f"training_log_{timestamp}.csv"

    vocabulary = load_vocabulary(vocabulary_file, return_payload=True)
    token_map = vocabulary.get("tokens", {})
    if not token_map or not all(isinstance(token_id, int) for token_id in token_map.values()):
        raise ValueError("Vocabulary must contain a non-empty tokens map with integer IDs.")
    vocab_size = max(token_map.values()) + 1
    parameters = initialize_parameters(vocab_size, d_model=d_model, seed=seed)

    if latest_checkpoint_path is not None and latest_checkpoint_path.is_file():
        parameters = load_checkpoint(latest_checkpoint_path, parameters)

    token_ids = []
    for text in _iter_training_text(text_file=text_file, max_articles=max_articles):
        token_ids.extend(text_to_token_sequence(text, vocabulary))
        if len(token_ids) >= max_tokens:
            token_ids = token_ids[:max_tokens]
            break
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
    pos_embedding_table = build_sinusoidal_table(sequence_length, d_model)
    losses = []
    validation_losses = []
    best_validation_loss = None
    epoch_records = []
    for epoch in range(epochs):
        epoch_losses = []
        for start in range(0, len(training_token_ids) - 1, sequence_length):
            batch_token_ids = training_token_ids[start:start + sequence_length + 1]
            if len(batch_token_ids) >= 2:
                loss = train_step(
                    batch_token_ids, parameters, pos_embedding_table, learning_rate
                )
                losses.append(loss)
                epoch_losses.append(loss)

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
                        train_step(
                            batch_token_ids, parameters, pos_embedding_table, learning_rate=0.0
                        )
                    )
            validation_loss = float(np.mean(epoch_validation_losses))
            validation_losses.append(validation_loss)
            log_line += f" | validation_loss={validation_loss:.6f}"
            if best_validation_loss is None or validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                if best_checkpoint_path is not None:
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
        epoch_records.append(epoch_record)

    if output_dir is not None:
        save_checkpoint(latest_checkpoint_path, parameters)
        fieldnames = [
            "epoch",
            "steps",
            "train_loss",
            "validation_loss",
            "learning_rate",
            *[f"prediction_{phrase}" for phrase in inference_phrases],
        ]
        with training_log_path.open("w", newline="", encoding="utf-8") as log_file:
            writer = csv.DictWriter(log_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(epoch_records)

    return {
        "parameters": parameters,
        "losses": losses,
        "tokens_seen": len(token_ids),
        "training_tokens_seen": len(training_token_ids),
        "validation_tokens_seen": len(validation_token_ids),
        "validation_losses": validation_losses,
        "best_validation_loss": best_validation_loss,
        "steps": len(losses),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train the small Wikipedia Transformer.")
    parser.add_argument("--text-file", help="UTF-8 Wikipedia TXT file; defaults to streamed Wikipedia.")
    parser.add_argument("--vocabulary-file", default=r"E:\huggingface\wikipedia\vocabulary.json")
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument(
        "--checkpoint-dir",
        default=r"E:\huggingface\wikipedia\school_transformer_32k",
        help="Folder for latest/best checkpoints and the per-epoch CSV log.",
    )
    args = parser.parse_args()

    training = train_model(
        text_file=args.text_file,
        vocabulary_file=args.vocabulary_file,
        max_tokens=args.max_tokens,
        sequence_length=args.sequence_length,
        epochs=args.epochs,
        checkpoint_dir=args.checkpoint_dir,
    )
    print(
        f"Training complete: {training['steps']} steps, "
        f"{training['tokens_seen']} tokens, final loss {training['losses'][-1]:.4f}"
    )
