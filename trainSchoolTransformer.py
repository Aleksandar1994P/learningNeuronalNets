from pathlib import Path
from collections import Counter
import heapq
import json


def download_wikipedia(
	output_dir=r"E:\huggingface\wikipedia",
	config="20231101.en",
	split="train",
	max_articles=50000,
	max_chars=1_000_000_000,
):
	"""Download a manageable slice of Wikipedia for a lightweight BPE run."""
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
	used_chars = 0
	for article_index, article in enumerate(dataset):
		if article_index >= max_articles:
			break

		text = article.get("text", "") or ""
		if not text:
			continue

		remaining = max_chars - used_chars
		if remaining <= 0:
			break

		if len(text) > remaining:
			text = text[:remaining]

		limited.append({"text": text})
		used_chars += len(text)

		if used_chars >= max_chars:
			break

	return limited


def build_bpe_vocabulary(
	dataset,
	output_file=r"E:\huggingface\wikipedia\vocabulary.json",
	vocab_size=8192,
	max_articles=50000,
	max_chars=1_000_000_000,
):
	"""Build a byte-pair-encoding vocabulary from a capped sample of Wikipedia text."""
	word_counts = Counter()
	article_count = 0
	used_chars = 0

	for article in dataset:
		if article_count >= max_articles:
			break

		text = article.get("text", "") or ""
		if not text:
			continue

		remaining = max_chars - used_chars
		if remaining <= 0:
			break

		if len(text) > remaining:
			text = text[:remaining]

		article_count += 1
		used_chars += len(text)
		word_counts.update(text.lower().split())

	if not word_counts:
		raise ValueError("No text found in the limited Wikipedia sample.")

	vocabulary = {word: list(word) + ["</w>"] for word in word_counts}
	pair_counts = Counter()
	for word, symbols in vocabulary.items():
		for left, right in zip(symbols, symbols[1:]):
			pair_counts[(left, right)] += word_counts[word]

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
		"chars_used": used_chars,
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
		dataset=download_wikipedia())