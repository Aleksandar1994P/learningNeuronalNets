from email.mime import text
from pathlib import Path
from collections import Counter
import heapq
import json
import re

import numpy as np
from numpy import inf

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

d_model = 16
pos_embedding_table = build_sinusoidal_table(32, d_model)   # fixed, never updated

embedding_vector = np.random.randn(len(load_vocabulary()), d_model).astype(np.float32)
wQ = np.random.randn(d_model, d_model).astype(np.float32)
wK = np.random.randn(d_model, d_model).astype(np.float32)
wV = np.random.randn(d_model, d_model).astype(np.float32)

# Transformer feed-forward and output parameters.
ffn_dim = 4 * d_model
w1 = np.random.randn(d_model, ffn_dim).astype(np.float32)
b1 = np.zeros(ffn_dim, dtype=np.float32)
w2 = np.random.randn(ffn_dim, d_model).astype(np.float32)
b2 = np.zeros(d_model, dtype=np.float32)
w_out = np.random.randn(d_model, len(load_vocabulary())).astype(np.float32)

# LayerNorm starts as an identity transform and is learned during training.
gamma1 = np.ones(d_model, dtype=np.float32)
beta1 = np.zeros(d_model, dtype=np.float32)
gamma2 = np.ones(d_model, dtype=np.float32)
beta2 = np.zeros(d_model, dtype=np.float32)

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


if __name__ == "__main__":
    vocab = load_vocabulary()
    token_ids = text_to_token_sequence("hello world", vocab)
    print(token_ids)

    id_to_token = {v: k for k, v in vocab.items()}

    embedded_inputs = []
    for token_id in token_ids:
        print(f"Token ID: {token_id}, Token: {id_to_token[token_id]}")
        print(f"Embedding Vector: {embedding_vector[token_id]}")
        embedded_inputs.append(embedding_vector[token_id])

    embedded_inputs = np.array(embedded_inputs)                         # (seq_len, d_model)
    embedded_inputs = embedded_inputs + pos_embedding_table[:len(embedded_inputs)]

	# --- Transformer block begins ---
	# --- Attention block begins ---
    Q = embedded_inputs @ wQ
    K = embedded_inputs @ wK
    V = embedded_inputs @ wV
    scores = Q @ K.T / np.sqrt(d_model)
    scores = np.tril(scores)          # mask future positions (causal)
    scores = np.where(scores == 0, -np.inf, scores)  # don't forget to mask BEFORE softmax
    weights = softmax(scores, axis=-1)
    attn_out = weights @ V
	# --- Attention block ends ---

    # Residual + LayerNorm #1
    x = layer_norm(embedded_inputs + attn_out, gamma1, beta1)

    # --- Feed-forward block ---
    ff_hidden_pre = x @ w1 + b1
    ff_hidden = relu(ff_hidden_pre)
    ff_output = ff_hidden @ w2 + b2

    # Residual + LayerNorm #2
    ff_input = x + ff_output
    x = layer_norm(ff_input, gamma2, beta2)
	# --- Transformer block ends ---

    # --- Output prediction ---
    logits = x @ w_out                 # (seq_len, vocab_size)
    probs = softmax(logits, axis=-1)
    predicted_ids = np.argmax(probs, axis=-1)
    predicted_tokens = [id_to_token[token_id] for token_id in predicted_ids]

    print(embedded_inputs.shape)   # (seq_len, d_model) — this is your model input
    print("Predicted IDs:", predicted_ids)
    print("Predicted tokens:", predicted_tokens)
    print("Next token:", predicted_tokens[-1])

    # Compare each prediction with the next token in the input sequence.
    if len(token_ids) > 1:
        target_ids = np.array(token_ids[1:])
        effective_input = embedded_inputs[:-1]

        # Re-run the block on the effective training window so the gradients match the positions
        # used by the next-token loss.
        Q = effective_input @ wQ
        K = effective_input @ wK
        V = effective_input @ wV
        scores = Q @ K.T / np.sqrt(d_model)
        causal_mask = np.tril(np.ones_like(scores, dtype=bool))
        scores = np.where(causal_mask, scores, -np.inf)
        weights = softmax(scores, axis=-1)
        attn_out = weights @ V

        residual1 = effective_input + attn_out
        x1 = layer_norm(residual1, gamma1, beta1)

        ff_hidden_pre = x1 @ w1 + b1
        ff_hidden = relu(ff_hidden_pre)
        ff_output = ff_hidden @ w2 + b2
        ff_input = x1 + ff_output
        x = layer_norm(ff_input, gamma2, beta2)
        logits = x @ w_out
        probs = softmax(logits, axis=-1)

        target_probs = probs[np.arange(len(target_ids)), target_ids]
        error = -np.mean(np.log(np.clip(target_probs, 1e-12, 1.0)))

        gradient_logits = probs.copy()
        gradient_logits[np.arange(len(target_ids)), target_ids] -= 1
        gradient_logits /= len(target_ids)

        # Output projection: logits = x @ w_out
        gradient_w_out = x.T @ gradient_logits
        d_x = gradient_logits @ w_out.T

        # LayerNorm #2: x = layer_norm(x + ff_output, gamma2, beta2)
        d_ff_input, d_gamma2, d_beta2 = layer_norm_backward(d_x, ff_input, gamma2, beta2)

        # Feed-forward output: ff_output = ff_hidden @ w2 + b2
        gradient_w2 = ff_hidden.T @ d_ff_input
        gradient_b2 = d_ff_input.sum(axis=0)

        d_ff_hidden = d_ff_input @ w2.T
        d_ff_hidden_pre = d_ff_hidden * (ff_hidden_pre > 0)

        # Feed-forward input: ff_hidden_pre = x @ w1 + b1
        gradient_w1 = x1.T @ d_ff_hidden_pre
        gradient_b1 = d_ff_hidden_pre.sum(axis=0)

        # Residual connection before LayerNorm #2.
        d_x1 = d_ff_input

        # LayerNorm #1: x1 = layer_norm(effective_input + attn_out, gamma1, beta1)
        d_residual1, d_gamma1, d_beta1 = layer_norm_backward(d_x1, residual1, gamma1, beta1)
        d_attn_out = d_residual1

        # Attention weights: attn_out = weights @ V, with weights = softmax(scores)
        dV = weights.T @ d_attn_out
        d_weights = d_attn_out @ V.T
        d_scores = softmax_backward(weights, d_weights, axis=-1)
        d_scores = np.where(np.isfinite(scores), d_scores, 0.0)

        dQ = d_scores @ K / np.sqrt(d_model)
        dK = d_scores.T @ Q / np.sqrt(d_model)

        gradient_wQ = effective_input.T @ dQ
        gradient_wK = effective_input.T @ dK
        gradient_wV = effective_input.T @ dV

        # Residual path from the attention block back to the embedding inputs.
        d_effective_input = d_residual1 + dQ @ wQ.T + dK @ wK.T + dV @ wV.T

        embedding_grad = np.zeros_like(embedding_vector)
        for token_index, token_id in enumerate(token_ids[:-1]):
            embedding_grad[token_id] += d_effective_input[token_index]

        # Update all trainable parameters seen in this forward pass.
        learning_rate = 0.01
        embedding_vector -= learning_rate * embedding_grad
        w_out -= learning_rate * gradient_w_out
        w2 -= learning_rate * gradient_w2
        b2 -= learning_rate * gradient_b2
        w1 -= learning_rate * gradient_w1
        b1 -= learning_rate * gradient_b1
        wQ -= learning_rate * gradient_wQ
        wK -= learning_rate * gradient_wK
        wV -= learning_rate * gradient_wV
        gamma2 -= learning_rate * d_gamma2
        beta2 -= learning_rate * d_beta2
        gamma1 -= learning_rate * d_gamma1
        beta1 -= learning_rate * d_beta1

        print("Cross-entropy error:", error)
        print("Gradient w_out norm:", np.linalg.norm(gradient_w_out))
        print("Gradient w2 norm:", np.linalg.norm(gradient_w2))
        print("Gradient w1 norm:", np.linalg.norm(gradient_w1))
        print("Gradient wQ norm:", np.linalg.norm(gradient_wQ))
        print("Gradient wK norm:", np.linalg.norm(gradient_wK))
        print("Gradient wV norm:", np.linalg.norm(gradient_wV))
