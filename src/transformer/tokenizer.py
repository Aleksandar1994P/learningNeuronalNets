from collections import Counter
import json
from pathlib import Path
import re

def _ascii_only(text):
	"""Keep only extended ASCII characters (0-255) and remove everything else."""
	if not isinstance(text, str):
		text = str(text)
	return "".join(char for char in text if ord(char) < 256)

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

class BPETokenizer:
    def __init__(self, vocabulary, merges=None):
        if isinstance(vocabulary, dict) and "tokens" in vocabulary:
            self.vocabulary_tokens = vocabulary["tokens"]
            self.merges = vocabulary.get("merges", [])
        else:
            self.vocabulary_tokens = vocabulary
            self.merges = [] if merges is None else merges

        if not isinstance(self.vocabulary_tokens, dict):
            raise TypeError("Vocabulary must be a dictionary mapping token -> token_id.")

    def encode(self, text, word_cache=None):
        if text is None:
            return []
        text = str(text).lower()
        if not text:
            return []

        words = re.findall(r"[a-zA-Z]+", text)
        sequence = []
        for word in words:
            word_token_ids = word_cache.get(word) if word_cache is not None else None
            if word_token_ids is None:
                symbols = list(word) + ["</w>"]
                for pair in self.merges:
                    symbols = merge_pair_tokens(symbols, pair)

                word_token_ids = []
                for symbol in symbols:
                    if symbol not in self.vocabulary_tokens:
                        raise KeyError(f"Token {symbol!r} is not present in the vocabulary.")
                    word_token_ids.append(self.vocabulary_tokens[symbol])
                if word_cache is not None:
                    word_cache[word] = word_token_ids
            sequence.extend(word_token_ids)

        return sequence


def text_to_token_sequence(
    text,
    vocabulary=None,
    vocabulary_file=r"E:\huggingface\wikipedia\vocabulary.json",
    word_cache=None,
):
	"""Convert input text into a token-id sequence using the learned BPE merge rules."""
	if vocabulary is None:
		vocabulary = load_vocabulary(vocabulary_file, return_payload=True)
		merges = None
	elif isinstance(vocabulary, dict) and "tokens" in vocabulary:
		merges = None
	else:
		merges = []
		if Path(vocabulary_file).exists():
			payload = load_vocabulary(vocabulary_file, return_payload=True)
			merges = payload.get("merges", [])

	return BPETokenizer(vocabulary, merges).encode(text, word_cache=word_cache)

def decode_token_sequence(token_ids, vocabulary):
    token_by_id = {token_id: token for token, token_id in vocabulary["tokens"].items()}
    missing_ids = sorted(set(token_ids) - set(token_by_id))
    if missing_ids:
        raise ValueError(f"Token IDs are missing from the vocabulary: {missing_ids}")
    return "".join(token_by_id[token_id] for token_id in token_ids).replace("</w>", " ").strip()
