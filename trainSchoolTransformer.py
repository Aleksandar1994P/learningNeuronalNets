from pathlib import Path
from collections import Counter
import heapq
import json

from numpy import inf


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


def merge_adjacent_if_substring(lst, source):
    result = []
    i = 0
    while i < len(lst):
        if i + 1 < len(lst) and (lst[i] + lst[i+1]) in source:
            result.append(lst[i] + lst[i+1])
            i += 2  # skip both merged elements
        else:
            result.append(lst[i])
            i += 1
    return result

def build_bpe_vocabulary(
	dataset,
	output_file=r"E:\huggingface\wikipedia\vocabulary.json",
	vocab_size=8192,
):
	"""Build a byte-pair-encoding vocabulary from Wikipedia text."""
	word_counts = Counter()
	article_count = 0

	for article in dataset:
		text = article.get("text", "") or ""
		if not text:
			continue

		article_count += 1
		word_counts.update(text.lower().split())

	if not word_counts:
		raise ValueError("No text found in the limited Wikipedia sample.")

	vocabulary = {word: list(word) + ["</w>"] for word in word_counts}
	vocabulary_dict = {symbol: i for i, symbol in enumerate(sorted({symbol for word in vocabulary.values() for symbol in word}))}
	pair_counts = Counter()
	inserted = 0
	merged_symbol = ""
	while len(vocabulary_dict) < vocab_size:
		for word in vocabulary.keys():
			vocabulary[word] = merge_adjacent_if_substring(vocabulary[word], vocabulary_dict)
			for left, right in zip(vocabulary[word], vocabulary[word][1:]):
				pair_counts[(left, right)] += word_counts[word]
		aux = pair_counts.most_common() 
		merged_symbol = "".join(aux[inserted][0])
		if merged_symbol not in vocabulary_dict:
			vocabulary_dict[merged_symbol] = len(vocabulary_dict)
		inserted += 1

	merge_heap = [(-count, pair) for pair, count in pair_counts.items()]
	heapq.heapify(merge_heap)
	merges = []

	while merge_heap and len(merges) + 256 < vocab_size:
		neg_count, best_pair = heapq.heappop(merge_heap)
		count = -neg_count
		if pair_counts.get(best_pair, 0) != count:
			continue

		merged_symbol = "".join(best_pair)
		merges.append([best_pair[0], best_pair[1]])

		for word in list(vocabulary):
			symbols = vocabulary[word]
			merged_symbols = []
			symbol_index = 0
			while symbol_index < len(symbols):
				if (
					symbol_index + 1 < len(symbols)
					and (symbols[symbol_index], symbols[symbol_index + 1]) == best_pair
				):
					merged_symbols.append(merged_symbol)
					symbol_index += 2
				else:
					merged_symbols.append(symbols[symbol_index])
					symbol_index += 1
			vocabulary[word] = merged_symbols

		new_pair_counts = Counter()
		for word, symbols in vocabulary.items():
			for left, right in zip(symbols, symbols[1:]):
				new_pair_counts[(left, right)] += word_counts[word]

		for pair in list(pair_counts):
			if pair not in new_pair_counts:
				del pair_counts[pair]
		for pair, pair_count in new_pair_counts.items():
			pair_counts[pair] = pair_count

		merge_heap = [(-count, pair) for pair, count in pair_counts.items()]
		heapq.heapify(merge_heap)

	symbols = sorted({symbol for word in vocabulary.values() for symbol in word})
	result = {
		"algorithm": "byte-pair encoding",
		"articles_used": article_count,
		"vocab_size": len(symbols),
		"tokens": symbols,
		"merges": merges,
	}

	output_path = Path(output_file)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	output_path.write_text(json.dumps(result), encoding="utf-8")
	return result


if __name__ == "__main__":
	build_bpe_vocabulary(
		dataset=download_wikipedia(max_articles=100))