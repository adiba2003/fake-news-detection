"""Dataset downloading, local loading, and schema validation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATASET_PATH = DATA_DIR / "fake_or_real_news.csv"
DEFAULT_DATASET_URL = (
    "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv"
)

LABEL_MAP = {
    "FAKE": 1,
    "fake": 1,
    "1": 1,
    1: 1,
    "REAL": 0,
    "real": 0,
    "TRUE": 0,
    "true": 0,
    "0": 0,
    0: 0,
}


def download_dataset(
    url: str = DEFAULT_DATASET_URL,
    dest: Path = DEFAULT_DATASET_PATH,
    timeout: int = 120,
) -> Path:
    """Download the public Fake/Real news CSV dataset if not already cached."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"[data_loader] Using cached dataset: {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest

    print(f"[data_loader] Downloading dataset from {url} ...")
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        tmp_path = dest.with_suffix(".csv.part")
        with open(tmp_path, "wb") as handle:
            for chunk in response.iter_content(chunk_size=65536):
                if chunk:
                    handle.write(chunk)
        tmp_path.replace(dest)

    print(f"[data_loader] Saved dataset to {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
    return dest


def load_raw_dataset(data_dir: Path = DATA_DIR) -> Tuple[pd.DataFrame, str]:
    """Load dataset from local Kaggle Fake.csv/True.csv or default CSV."""
    kaggle_fake = data_dir / "Fake.csv"
    kaggle_true = data_dir / "True.csv"

    if kaggle_fake.exists() and kaggle_true.exists():
        print("[data_loader] Detected Kaggle Fake.csv and True.csv; merging.")
        df_fake = pd.read_csv(kaggle_fake)
        df_fake["label"] = "FAKE"
        df_true = pd.read_csv(kaggle_true)
        df_true["label"] = "REAL"
        df = pd.concat([df_fake, df_true], ignore_index=True)
        return df, "Kaggle Fake.csv + True.csv"

    csv_path = data_dir / "fake_or_real_news.csv"
    if not csv_path.exists():
        download_dataset(dest=csv_path)

    df = pd.read_csv(csv_path)
    return df, "fake_or_real_news.csv (George McIntire / lutzhamel mirror)"


def validate_and_clean_schema(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Validate required columns, drop unusable rows, deduplicate, and summarize."""
    raw_rows = int(len(df))
    raw_columns = list(df.columns)

    # Normalize column names
    rename_map = {}
    for col in df.columns:
        low = col.strip().lower()
        if low in {"title", "headline"}:
            rename_map[col] = "title"
        elif low in {"text", "content", "article", "body"}:
            rename_map[col] = "text"
        elif low in {"label", "target", "class"}:
            rename_map[col] = "label"
    df = df.rename(columns=rename_map)

    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(
            f"Dataset must contain 'text' and 'label' columns. Found: {raw_columns}"
        )

    if "title" not in df.columns:
        df["title"] = ""

    missing_title_before = int(df["title"].isna().sum())
    missing_text_before = int(df["text"].isna().sum())
    missing_label_before = int(df["label"].isna().sum())

    # Map labels and drop unmapped / null target rows
    df["target"] = df["label"].map(LABEL_MAP)
    invalid_label_rows = int(df["target"].isna().sum())
    df = df.dropna(subset=["target"]).copy()
    df["target"] = df["target"].astype(int)

    # Fill missing title with empty string; drop rows with blank title AND blank text
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["text"] = df["text"].fillna("").astype(str).str.strip()

    empty_content_mask = (df["title"].str.len() == 0) & (df["text"].str.len() == 0)
    empty_content_rows = int(empty_content_mask.sum())
    df = df.loc[~empty_content_mask].copy()

    # Drop exact duplicate articles to avoid train/test leakage
    df["combined_raw"] = (df["title"] + " " + df["text"]).str.strip()
    very_short_mask = df["combined_raw"].str.split().str.len() < 5
    very_short_rows = int(very_short_mask.sum())
    df = df.loc[~very_short_mask].copy()

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["combined_raw"]).reset_index(drop=True)
    duplicate_rows = int(before_dedup - len(df))

    df["word_count"] = df["combined_raw"].str.split().str.len()

    label_counts = df["target"].value_counts().to_dict()
    summary = {
        "raw_rows": raw_rows,
        "raw_columns": raw_columns,
        "clean_rows": int(len(df)),
        "missing_title_before": missing_title_before,
        "missing_text_before": missing_text_before,
        "missing_label_before": missing_label_before,
        "dropped_invalid_label_rows": invalid_label_rows,
        "dropped_empty_content_rows": empty_content_rows,
        "dropped_very_short_rows": very_short_rows,
        "dropped_duplicate_rows": duplicate_rows,
        "real_count": int(label_counts.get(0, 0)),
        "fake_count": int(label_counts.get(1, 0)),
        "avg_word_count": round(float(df["word_count"].mean()), 1),
        "median_word_count": round(float(df["word_count"].median()), 1),
        "avg_word_count_real": round(float(df.loc[df["target"] == 0, "word_count"].mean()), 1),
        "avg_word_count_fake": round(float(df.loc[df["target"] == 1, "word_count"].mean()), 1),
        "min_word_count": int(df["word_count"].min()),
        "max_word_count": int(df["word_count"].max()),
    }
    return df[["title", "text", "combined_raw", "word_count", "target"]], summary


if __name__ == "__main__":
    raw_df, source_name = load_raw_dataset()
    clean_df, info = validate_and_clean_schema(raw_df)
    print(f"[data_loader] Source: {source_name}")
    for key, val in info.items():
        print(f"  {key}: {val}")
