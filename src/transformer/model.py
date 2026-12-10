from .backend import cp, np
from .constants import NUM_ATTENTION_HEADS, NUM_TRANSFORMER_BLOCKS
from .tokenizer import decode_token_sequence, text_to_token_sequence


def relu(x):
	xp = cp.get_array_module(x)
	return xp.maximum(0, x)

def softmax(x, axis=-1):
	"""Compute the softmax of each element along an axis of X."""
	xp = cp.get_array_module(x)
	x_max = xp.max(x, axis=axis, keepdims=True)
	e_x = xp.exp(x - x_max)
	return e_x / xp.sum(e_x, axis=axis, keepdims=True)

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
        scale = np.float32(np.sqrt(2.0 / (fan_in + fan_out)))
        return rng.standard_normal(shape, dtype=np.float32) * scale

    parameters = {
        "embedding": (
            rng.standard_normal((vocab_size, d_model), dtype=np.float32)
            * np.float32(0.02)
        ),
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

def _run_transformer_blocks(inputs, parameters):
    xp = cp.get_array_module(inputs)
    d_model = inputs.shape[1]
    if d_model % NUM_ATTENTION_HEADS != 0:
        raise ValueError("d_model must be divisible by the number of attention heads.")
    head_dim = d_model // NUM_ATTENTION_HEADS
    attention_scale = np.float32(1.0 / np.sqrt(head_dim))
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
        scores = (Q @ K.transpose(0, 2, 1)) * attention_scale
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

def forward_pass(token_ids, parameters, pos_embedding_table):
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
    forward = forward_pass(token_ids, parameters, pos_embedding_table)
    error = forward["error"]
    return float(error.item()) if forward["xp"] is cp else float(error)

def compute_gradients(token_ids, parameters, pos_embedding_table):
    """Run a forward/backward pass and return the loss and parameter gradients."""
    forward = forward_pass(token_ids, parameters, pos_embedding_table)
    xp = forward["xp"]
    d_model = parameters["embedding"].shape[1]
    head_dim = d_model // NUM_ATTENTION_HEADS
    attention_scale = np.float32(1.0 / np.sqrt(head_dim))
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
        dQ_heads = (d_scores @ K) * attention_scale
        dK_heads = (d_scores.transpose(0, 2, 1) @ Q) * attention_scale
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

def predict_next_token_id(token_ids, parameters, pos_embedding_table):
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
        next_token_id = predict_next_token_id(
            token_ids, parameters, pos_embedding_table
        )
        generated_token_ids.append(next_token_id)
        token_ids.append(next_token_id)

    return decode_token_sequence(generated_token_ids, vocabulary)
