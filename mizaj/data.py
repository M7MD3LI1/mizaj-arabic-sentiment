"""Dataset download and cleaning.

Source: Arabic Sentiment Twitter Corpus (ASTC), mirrored as Parquet on
Hugging Face at ``arbml/Arabic_Sentiment_Twitter_Corpus`` (public, no login
required). The corpus ships pre-split train/test files, but the two files
share thousands of identical tweets, so evaluating on the shipped test file
would leak training text into the test set. This module therefore merges
both files, deduplicates on the *normalized* text, drops texts that carry
conflicting labels, and lets the training code make its own stratified
split. The dataset is downloaded at runtime into ``data/`` (gitignored);
it is never committed to this repository.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

from .normalize import normalize_text

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

PARQUET_URLS = {
    "astc_train.parquet": (
        "https://huggingface.co/api/datasets/arbml/"
        "Arabic_Sentiment_Twitter_Corpus/parquet/default/train/0.parquet"
    ),
    "astc_test.parquet": (
        "https://huggingface.co/api/datasets/arbml/"
        "Arabic_Sentiment_Twitter_Corpus/parquet/default/test/0.parquet"
    ),
}

# ClassLabel names in the source dataset: 0 -> "neg", 1 -> "pos".
LABEL_NAMES = {0: "negative", 1: "positive"}


def download_dataset(data_dir: Path = DATA_DIR) -> list[Path]:
    """Download the Parquet files if they are not already cached."""
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for filename, url in PARQUET_URLS.items():
        path = data_dir / filename
        if not path.exists() or path.stat().st_size == 0:
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            path.write_bytes(response.content)
        paths.append(path)
    return paths


def clean_dataframe(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Normalize, deduplicate and resolve label conflicts.

    Returns the cleaned frame (columns: ``text``, ``normalized``, ``label``)
    plus a stats dict describing every row that was removed and why.
    """
    stats: dict = {"rows_raw": int(len(frame))}
    df = frame.copy()
    df["tweet"] = df["tweet"].astype(str)
    df["label"] = df["label"].astype(int).map(LABEL_NAMES)
    df = df.dropna(subset=["label"])
    df["normalized"] = df["tweet"].map(normalize_text)
    empty = df["normalized"].str.len() == 0
    stats["rows_empty_after_normalization"] = int(empty.sum())
    df = df[~empty]

    # A normalized text that appears with both labels is label noise;
    # keeping either copy would teach the model a contradiction.
    labels_per_text = df.groupby("normalized")["label"].nunique()
    conflicting = labels_per_text[labels_per_text > 1].index
    stats["texts_with_conflicting_labels"] = int(len(conflicting))
    stats["rows_with_conflicting_labels"] = int(df["normalized"].isin(conflicting).sum())
    df = df[~df["normalized"].isin(conflicting)]

    before = len(df)
    df = df.drop_duplicates(subset="normalized", keep="first")
    stats["duplicate_rows_removed"] = int(before - len(df))

    df = df.rename(columns={"tweet": "text"})[["text", "normalized", "label"]]
    df = df.reset_index(drop=True)
    stats["rows_clean"] = int(len(df))
    stats["label_counts"] = {
        str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()
    }
    return df, stats


def load_dataset(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, dict]:
    """Download (if needed) and return the cleaned dataset with stats."""
    paths = download_dataset(data_dir)
    frames = [pd.read_parquet(path) for path in paths]
    stats = {
        "source": "arbml/Arabic_Sentiment_Twitter_Corpus (Hugging Face Parquet)",
        "urls": list(PARQUET_URLS.values()),
        "rows_per_file": [int(len(f)) for f in frames],
    }
    cleaned, clean_stats = clean_dataframe(pd.concat(frames, ignore_index=True))
    stats.update(clean_stats)
    return cleaned, stats
