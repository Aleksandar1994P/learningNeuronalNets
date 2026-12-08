import csv
from datetime import datetime
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

CUDA_STORAGE_DIR = Path(r"E:\huggingface\wikipedia")
if CUDA_STORAGE_DIR.is_dir():
    CUDA_TEMP_DIR = CUDA_STORAGE_DIR / "temp"
    CUDA_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(CUDA_TEMP_DIR)
    os.environ["TMP"] = str(CUDA_TEMP_DIR)
    tempfile.tempdir = str(CUDA_TEMP_DIR)
    os.environ["CUPY_CACHE_DIR"] = str(CUDA_STORAGE_DIR / "cupy_cache")

import cupy as cp
import numpy as np
from numpy import inf

DEFAULT_INFERENCE_PHRASES = (
    "I went to",
    "The weather was",
    "People in the",
    "One of the",
    "At the end of",
)
NUM_ATTENTION_HEADS = 4
NUM_TRANSFORMER_BLOCKS = 4
TOKENIZATION_CACHE_VERSION = 1
TOKENIZATION_CHECKPOINT_INTERVAL = 10_000_000
WORD_TOKEN_CACHE_VERSION = 1
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPSILON = 1e-8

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
	xp = cp.get_array_module(x)
	return xp.maximum(0, x)

def softmax(x, axis=-1):
	"""Compute the softmax of each element along an axis of X."""
	xp = cp.get_array_module(x)
	x_max = xp.max(x, axis=axis, keepdims=True)
	e_x = xp.exp(x - x_max)
	return e_x / xp.sum(e_x, axis=axis, keepdims=True)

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


def text_to_token_sequence(
    text,
    vocabulary=None,
    vocabulary_file=r"E:\huggingface\wikipedia\vocabulary.json",
    word_cache=None,
):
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
		word_token_ids = word_cache.get(word) if word_cache is not None else None
		if word_token_ids is None:
			symbols = list(word) + ["</w>"]
			for pair in merges:
				symbols = merge_pair_tokens(symbols, pair)

			word_token_ids = []
			for symbol in symbols:
				if symbol not in vocabulary_tokens:
					raise KeyError(f"Token {symbol!r} is not present in the vocabulary.")
				word_token_ids.append(vocabulary_tokens[symbol])
			if word_cache is not None:
				word_cache[word] = word_token_ids
		sequence.extend(word_token_ids)

	return sequence


def build_sinusoidal_table(max_seq_len, d_model):
    """Pure formula — no randomness, no training, computed once."""
    pos_embedding_table = np.zeros((max_seq_len, d_model), dtype=np.float32)

    for pos in range(max_seq_len):
        for i in range(0, d_model, 2):
            angle = pos / (10000 ** (i / d_model))
            pos_embedding_table[pos, i]     = np.sin(angle)
            if i + 1 < d_model:
                pos_embedding_table[pos, i + 1] = np.cos(angle)

    return pos_embedding_table

def layer_norm(x, gamma, beta, eps=1e-5):
    xp = cp.get_array_module(x)
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    x_norm = (x - mu) / xp.sqrt(var + eps)
    return gamma * x_norm + beta


def layer_norm_backward(dout, x, gamma, beta, eps=1e-5):
    """Backward pass for layer normalization on the last axis."""
    xp = cp.get_array_module(x)
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    x_hat = (x - mu) / xp.sqrt(var + eps)

    dgamma = xp.sum(dout * x_hat, axis=tuple(range(dout.ndim - 1)))
    dbeta = xp.sum(dout, axis=tuple(range(dout.ndim - 1)))

    dx_hat = dout * gamma
    n = x.shape[-1]
    dx = (1.0 / xp.sqrt(var + eps)) * (
        (dx_hat * n) - xp.sum(dx_hat, axis=-1, keepdims=True)
        - x_hat * xp.sum(dx_hat * x_hat, axis=-1, keepdims=True)
    ) / n
    return dx, dgamma, dbeta


def softmax_backward(softmax_out, dout, axis=-1):
    """Numerically stable backward pass for softmax."""
    xp = cp.get_array_module(softmax_out)
    dx = softmax_out * dout
    dx = dx - softmax_out * xp.sum(dx, axis=axis, keepdims=True)
    return dx


def initialize_parameters(vocab_size, d_model=128, seed=None):
    """Create a four-block Transformer with four attention heads per block."""
    if d_model < NUM_ATTENTION_HEADS or d_model % NUM_ATTENTION_HEADS != 0:
        raise ValueError("d_model must be positive and divisible by four attention heads.")
    rng = np.random.default_rng(seed)
    ffn_dim = 4 * d_model

    def weight(shape, fan_in, fan_out):
        scale = np.sqrt(2.0 / (fan_in + fan_out))
        return rng.normal(0.0, scale, shape).astype(np.float32)

    parameters = {
        "embedding": rng.normal(0.0, 0.02, (vocab_size, d_model)).astype(np.float32),
        "w_out": weight((d_model, vocab_size), d_model, vocab_size),
    }
    for block_index in range(NUM_TRANSFORMER_BLOCKS):
        prefix = f"block_{block_index}_"
        parameters.update({
            f"{prefix}wQ": weight((d_model, d_model), d_model, d_model),
            f"{prefix}wK": weight((d_model, d_model), d_model, d_model),
            f"{prefix}wV": weight((d_model, d_model), d_model, d_model),
            f"{prefix}wO": weight((d_model, d_model), d_model, d_model),
            f"{prefix}w1": weight((d_model, ffn_dim), d_model, ffn_dim),
            f"{prefix}b1": np.zeros(ffn_dim, dtype=np.float32),
            f"{prefix}w2": weight((ffn_dim, d_model), ffn_dim, d_model),
            f"{prefix}b2": np.zeros(d_model, dtype=np.float32),
            f"{prefix}gamma1": np.ones(d_model, dtype=np.float32),
            f"{prefix}beta1": np.zeros(d_model, dtype=np.float32),
            f"{prefix}gamma2": np.ones(d_model, dtype=np.float32),
            f"{prefix}beta2": np.zeros(d_model, dtype=np.float32),
        })
    return parameters


def save_checkpoint(checkpoint_file, parameters):
    """Save model parameters to a compressed NumPy checkpoint."""
    if checkpoint_file is None:
        raise ValueError("checkpoint_file must not be None.")
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("parameters must be a non-empty dictionary.")

    checkpoint_path = Path(checkpoint_file)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_parameters = {
        name: cp.asnumpy(value) if isinstance(value, cp.ndarray) else value
        for name, value in parameters.items()
    }
    np.savez_compressed(checkpoint_path, **cpu_parameters)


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


def _run_transformer_blocks(inputs, parameters):
    xp = cp.get_array_module(inputs)
    d_model = inputs.shape[1]
    if d_model % NUM_ATTENTION_HEADS != 0:
        raise ValueError("d_model must be divisible by the number of attention heads.")
    head_dim = d_model // NUM_ATTENTION_HEADS
    causal_mask = xp.tril(
        xp.ones((len(inputs), len(inputs)), dtype=bool)
    )[None, :, :]
    block_caches = []
    x = inputs

    for block_index in range(NUM_TRANSFORMER_BLOCKS):
        prefix = f"block_{block_index}_"
        block_input = x
        # Transformer block starts.
        # Attention sublayer starts.
        Q = (block_input @ parameters[f"{prefix}wQ"]).reshape(
            -1, NUM_ATTENTION_HEADS, head_dim
        ).transpose(1, 0, 2)
        K = (block_input @ parameters[f"{prefix}wK"]).reshape(
            -1, NUM_ATTENTION_HEADS, head_dim
        ).transpose(1, 0, 2)
        V = (block_input @ parameters[f"{prefix}wV"]).reshape(
            -1, NUM_ATTENTION_HEADS, head_dim
        ).transpose(1, 0, 2)
        scores = Q @ K.transpose(0, 2, 1) / xp.sqrt(head_dim)
        weights = softmax(xp.where(causal_mask, scores, -xp.inf), axis=-1)
        head_outputs = weights @ V
        concatenated_heads = head_outputs.transpose(1, 0, 2).reshape(-1, d_model)
        attn_out = concatenated_heads @ parameters[f"{prefix}wO"]
        # Attention sublayer ends.

        residual1 = block_input + attn_out
        x1 = layer_norm(
            residual1, parameters[f"{prefix}gamma1"], parameters[f"{prefix}beta1"]
        )
        ff_hidden_pre = x1 @ parameters[f"{prefix}w1"] + parameters[f"{prefix}b1"]
        ff_hidden = relu(ff_hidden_pre)
        ff_output = ff_hidden @ parameters[f"{prefix}w2"] + parameters[f"{prefix}b2"]
        ff_input = x1 + ff_output
        x = layer_norm(
            ff_input, parameters[f"{prefix}gamma2"], parameters[f"{prefix}beta2"]
        )
        # Transformer block ends; x is the block output.

        block_caches.append({
            "block_input": block_input,
            "Q": Q,
            "K": K,
            "V": V,
            "weights": weights,
            "concatenated_heads": concatenated_heads,
            "causal_mask": causal_mask,
            "residual1": residual1,
            "x1": x1,
            "ff_hidden_pre": ff_hidden_pre,
            "ff_hidden": ff_hidden,
            "ff_input": ff_input,
        })

    return x, block_caches


def _forward_pass(token_ids, parameters, pos_embedding_table):
    xp = cp.get_array_module(parameters["embedding"])
    token_ids = xp.asarray(token_ids, dtype=xp.int64)
    if token_ids.ndim != 1 or len(token_ids) < 2:
        raise ValueError("A forward pass requires at least two token IDs.")

    input_ids = token_ids[:-1]
    target_ids = token_ids[1:]
    embedded_inputs = (
        parameters["embedding"][input_ids] + pos_embedding_table[:len(input_ids)]
    )
    x, block_caches = _run_transformer_blocks(embedded_inputs, parameters)
    probs = softmax(x @ parameters["w_out"], axis=-1)

    error = -xp.mean(xp.log(xp.clip(
        probs[xp.arange(len(target_ids)), target_ids], 1e-12, 1.0
    )))

    return {
        "xp": xp,
        "input_ids": input_ids,
        "target_ids": target_ids,
        "block_caches": block_caches,
        "x": x,
        "probs": probs,
        "error": error,
    }


def evaluate_loss(token_ids, parameters, pos_embedding_table):
    """Compute causal next-token loss without updating model parameters."""
    forward = _forward_pass(token_ids, parameters, pos_embedding_table)
    error = forward["error"]
    return float(error.item()) if forward["xp"] is cp else float(error)


def _compute_gradients(token_ids, parameters, pos_embedding_table):
    """Run a forward/backward pass and return the loss and parameter gradients."""
    forward = _forward_pass(token_ids, parameters, pos_embedding_table)
    xp = forward["xp"]
    d_model = parameters["embedding"].shape[1]
    head_dim = d_model // NUM_ATTENTION_HEADS
    input_ids = forward["input_ids"]
    target_ids = forward["target_ids"]
    x = forward["x"]
    probs = forward["probs"]
    error = forward["error"]

    gradient_logits = probs.copy()
    gradient_logits[xp.arange(len(target_ids)), target_ids] -= 1
    gradient_logits /= len(target_ids)

    gradient_w_out = x.T @ gradient_logits
    d_x = gradient_logits @ parameters["w_out"].T
    gradients = {name: xp.zeros_like(value) for name, value in parameters.items()}
    gradients["w_out"] = gradient_w_out

    for block_index in reversed(range(NUM_TRANSFORMER_BLOCKS)):
        prefix = f"block_{block_index}_"
        cache = forward["block_caches"][block_index]
        Q = cache["Q"]
        K = cache["K"]
        V = cache["V"]
        weights = cache["weights"]
        block_input = cache["block_input"]
        concatenated_heads = cache["concatenated_heads"]

        d_ff_input, gradients[f"{prefix}gamma2"], gradients[f"{prefix}beta2"] = (
            layer_norm_backward(
                d_x,
                cache["ff_input"],
                parameters[f"{prefix}gamma2"],
                parameters[f"{prefix}beta2"],
            )
        )
        gradients[f"{prefix}w2"] = cache["ff_hidden"].T @ d_ff_input
        gradients[f"{prefix}b2"] = d_ff_input.sum(axis=0)
        d_ff_hidden_pre = (
            d_ff_input @ parameters[f"{prefix}w2"].T
        ) * (cache["ff_hidden_pre"] > 0)
        gradients[f"{prefix}w1"] = cache["x1"].T @ d_ff_hidden_pre
        gradients[f"{prefix}b1"] = d_ff_hidden_pre.sum(axis=0)
        d_x1 = d_ff_input + d_ff_hidden_pre @ parameters[f"{prefix}w1"].T
        d_residual1, gradients[f"{prefix}gamma1"], gradients[f"{prefix}beta1"] = (
            layer_norm_backward(
                d_x1,
                cache["residual1"],
                parameters[f"{prefix}gamma1"],
                parameters[f"{prefix}beta1"],
            )
        )

        gradients[f"{prefix}wO"] = concatenated_heads.T @ d_residual1
        d_concatenated_heads = d_residual1 @ parameters[f"{prefix}wO"].T
        d_head_outputs = d_concatenated_heads.reshape(
            -1, NUM_ATTENTION_HEADS, head_dim
        ).transpose(1, 0, 2)
        dV_heads = weights.transpose(0, 2, 1) @ d_head_outputs
        d_weights = d_head_outputs @ V.transpose(0, 2, 1)
        d_scores = softmax_backward(weights, d_weights, axis=-1)
        d_scores = xp.where(cache["causal_mask"], d_scores, 0.0)
        dQ_heads = d_scores @ K / xp.sqrt(head_dim)
        dK_heads = d_scores.transpose(0, 2, 1) @ Q / xp.sqrt(head_dim)
        dQ = dQ_heads.transpose(1, 0, 2).reshape(-1, d_model)
        dK = dK_heads.transpose(1, 0, 2).reshape(-1, d_model)
        dV = dV_heads.transpose(1, 0, 2).reshape(-1, d_model)
        gradients[f"{prefix}wQ"] = block_input.T @ dQ
        gradients[f"{prefix}wK"] = block_input.T @ dK
        gradients[f"{prefix}wV"] = block_input.T @ dV
        d_x = (
            d_residual1
            + dQ @ parameters[f"{prefix}wQ"].T
            + dK @ parameters[f"{prefix}wK"].T
            + dV @ parameters[f"{prefix}wV"].T
        )

    xp.add.at(gradients["embedding"], input_ids, d_x)

    return float(error.item()) if xp is cp else float(error), gradients


def initialize_adam_state(parameters):
    """Create fresh Adam moments for one training run."""
    xp = cp.get_array_module(parameters["embedding"])
    return {
        "step": 0,
        "first_moment": {
            name: xp.zeros_like(value) for name, value in parameters.items()
        },
        "second_moment": {
            name: xp.zeros_like(value) for name, value in parameters.items()
        },
    }


def train_step(
    token_ids,
    parameters,
    pos_embedding_table,
    learning_rate,
    optimizer_state=None,
):
    """Run one training step and update parameters with Adam."""
    loss, gradients = _compute_gradients(token_ids, parameters, pos_embedding_table)
    if optimizer_state is None:
        optimizer_state = initialize_adam_state(parameters)

    optimizer_state["step"] += 1
    step = optimizer_state["step"]
    first_moment = optimizer_state["first_moment"]
    second_moment = optimizer_state["second_moment"]
    xp = cp.get_array_module(parameters["embedding"])

    for name, gradient in gradients.items():
        first_moment[name] *= ADAM_BETA1
        first_moment[name] += (1.0 - ADAM_BETA1) * gradient
        second_moment[name] *= ADAM_BETA2
        second_moment[name] += (1.0 - ADAM_BETA2) * gradient * gradient

        corrected_first_moment = first_moment[name] / (1.0 - ADAM_BETA1 ** step)
        corrected_second_moment = second_moment[name] / (1.0 - ADAM_BETA2 ** step)
        parameters[name] -= (
            learning_rate
            * corrected_first_moment
            / (xp.sqrt(corrected_second_moment) + ADAM_EPSILON)
        )

    return loss


def _predict_next_token_id(token_ids, parameters, pos_embedding_table):
    """Return the greedy next-token prediction for an encoded context."""
    xp = cp.get_array_module(parameters["embedding"])
    token_ids = xp.asarray(token_ids, dtype=xp.int64)
    if token_ids.ndim != 1 or len(token_ids) < 1:
        raise ValueError("Inference requires at least one input token.")
    token_ids = token_ids[-len(pos_embedding_table):]
    embedded_inputs = (
        parameters["embedding"][token_ids] + pos_embedding_table[:len(token_ids)]
    )
    x, _ = _run_transformer_blocks(embedded_inputs, parameters)
    return int(xp.argmax((x @ parameters["w_out"])[-1]).item())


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
    xp = cp.get_array_module(parameters["embedding"])
    pos_embedding_table = xp.asarray(build_sinusoidal_table(sequence_length, d_model))
    generated_token_ids = []
    for _ in range(max_new_tokens):
        next_token_id = _predict_next_token_id(
            token_ids, parameters, pos_embedding_table
        )
        generated_token_ids.append(next_token_id)
        token_ids.append(next_token_id)

    return decode_token_sequence(generated_token_ids, vocabulary)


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
    repository_dir = Path(__file__).resolve().parent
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
    if word_cache_exists:
        print(f"Word cache found: {len(word_cache):,} unique words")
    else:
        print(f"Word cache not found: {word_cache_path}; starting empty.")
    token_ids = []
    next_cache_checkpoint = TOKENIZATION_CHECKPOINT_INTERVAL
    for text in _iter_training_text():
        token_ids.extend(
            text_to_token_sequence(text, vocabulary, word_cache=word_cache)
        )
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
        with training_log_path.open("w", newline="", encoding="utf-8") as log_file:
            log_file.write("# " + json.dumps(metadata, sort_keys=True) + "\n")
            csv.DictWriter(log_file, fieldnames=training_log_fieldnames).writeheader()
            log_file.flush()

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
        if training_log_path is not None:
            with training_log_path.open("a", newline="", encoding="utf-8") as log_file:
                writer = csv.DictWriter(log_file, fieldnames=training_log_fieldnames)
                writer.writerow(epoch_record)
                log_file.flush()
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


if __name__ == "__main__":
    import argparse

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
    args = parser.parse_args()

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
