from pathlib import Path

from .tokenizer import _ascii_only


def download_wikipedia(
    output_dir=r"E:\huggingface\wikipedia",
    config="20231101.en",
    split="train",
    max_articles=float("inf"),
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
        if text:
            limited.append({"text": text})

    return limited
