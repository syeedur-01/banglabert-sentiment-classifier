"""
src/eda/analysis.py
-------------------
Reusable EDA functions for the SentNoB dataset.
Covers every analysis item listed in plan.md Section 6.

Usage (run directly for a full EDA report):
    python src/eda/analysis.py

Outputs are printed to stdout and any plots are saved to results/.
"""

import os
import re
import sys
import logging
import collections
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless — no display required
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── Project imports ────────────────────────────────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
sys.path.insert(0, PROJECT_ROOT)

from src.data.loader import load_all_splits, LABEL_MAP, TEXT_COL, LABEL_COL
from src.utils.common import get_logger, load_config

logger = get_logger(__name__)

# ── Results directory ──────────────────────────────────────────────────────────
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Regex patterns for noise detection ────────────────────────────────────────
_URL_RE       = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE   = re.compile(r"@\w+")
_HASHTAG_RE   = re.compile(r"#\w+")
_EMOJI_RE     = re.compile(
    "["
    "\U0001F600-\U0001F64F"   # emoticons
    "\U0001F300-\U0001F5FF"   # symbols & pictographs
    "\U0001F680-\U0001F6FF"   # transport & map
    "\U0001F1E0-\U0001F1FF"   # flags
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\U0001f926-\U0001f937"
    "\U00010000-\U0010ffff"
    "\u2640-\u2642"
    "\u2600-\u2B55"
    "\u200d"
    "\u23cf\u23e9\u231a\u3030\u23f3"
    "]+", flags=re.UNICODE
)
# Simple heuristic for English words (ASCII letters only, length ≥ 2)
_EN_WORD_RE   = re.compile(r"\b[a-zA-Z]{2,}\b")
# Bangla Unicode range U+0980–U+09FF
_BANGLA_CHAR_RE = re.compile(r"[\u0980-\u09FF]")


# ══════════════════════════════════════════════════════════════════════════════
# 1. Class distribution
# ══════════════════════════════════════════════════════════════════════════════

def class_distribution(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Count and percentage of each label, per split."""
    rows = []
    for split, df in splits.items():
        dist = df[LABEL_COL].value_counts().sort_index()
        for label_int, count in dist.items():
            rows.append({
                "split":      split,
                "label_int":  label_int,
                "label_name": LABEL_MAP[label_int],
                "count":      count,
                "pct":        count / len(df) * 100,
            })
    return pd.DataFrame(rows)


def plot_class_distribution(splits: Dict[str, pd.DataFrame], save: bool = True) -> None:
    """Grouped bar chart of class distribution across splits."""
    dist_df = class_distribution(splits)
    split_names  = list(splits.keys())
    label_names  = [LABEL_MAP[i] for i in sorted(LABEL_MAP)]
    colors       = ["#4C72B0", "#55A868", "#C44E52"]  # Neutral / Positive / Negative

    x      = np.arange(len(split_names))
    width  = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))

    for i, (label_int, label_name) in enumerate(LABEL_MAP.items()):
        counts = [
            dist_df[(dist_df["split"] == s) & (dist_df["label_int"] == label_int)]["count"].values[0]
            for s in split_names
        ]
        bars = ax.bar(x + i * width, counts, width, label=label_name, color=colors[i])
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 20,
                    str(int(bar.get_height())),
                    ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Split")
    ax.set_ylabel("Sample count")
    ax.set_title("SentNoB — Class Distribution per Split")
    ax.set_xticks(x + width)
    ax.set_xticklabels([s.capitalize() for s in split_names])
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    fig.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, "eda_class_distribution.png")
        fig.savefig(path, dpi=150)
        logger.info("Saved class distribution plot → %s", path)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# 2. Missing values & duplicates
# ══════════════════════════════════════════════════════════════════════════════

def missing_and_duplicates(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Null text rows and exact duplicate texts, within each split."""
    rows = []
    for split, df in splits.items():
        null_count      = df[TEXT_COL].isna().sum()
        dup_count       = df[TEXT_COL].duplicated(keep=False).sum()
        dup_unique_count = df[TEXT_COL].duplicated(keep="first").sum()
        rows.append({
            "split":           split,
            "total_rows":      len(df),
            "null_text":       null_count,
            "duplicate_rows":  dup_count,
            "duplicate_unique": dup_unique_count,
        })
    return pd.DataFrame(rows)


def cross_split_duplicates(splits: Dict[str, pd.DataFrame]) -> Dict[Tuple[str, str], int]:
    """Count texts that appear in more than one split (train/val/test leakage check)."""
    split_items = list(splits.items())
    result = {}
    for i in range(len(split_items)):
        for j in range(i + 1, len(split_items)):
            name_a, df_a = split_items[i]
            name_b, df_b = split_items[j]
            shared = set(df_a[TEXT_COL].dropna()) & set(df_b[TEXT_COL].dropna())
            result[(name_a, name_b)] = len(shared)
    return result


# ══════════════════════════════════════════════════════════════════════════════
# 3. Sentence length statistics
# ══════════════════════════════════════════════════════════════════════════════

def length_stats(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Word count and character count statistics per split."""
    rows = []
    for split, df in splits.items():
        texts        = df[TEXT_COL].fillna("")
        word_counts  = texts.str.split().str.len()
        char_counts  = texts.str.len()
        for metric, series in [("word_count", word_counts), ("char_count", char_counts)]:
            rows.append({
                "split":  split,
                "metric": metric,
                "min":    series.min(),
                "p25":    series.quantile(0.25),
                "median": series.median(),
                "mean":   round(series.mean(), 1),
                "p75":    series.quantile(0.75),
                "p90":    series.quantile(0.90),
                "p95":    series.quantile(0.95),
                "p99":    series.quantile(0.99),
                "max":    series.max(),
            })
    return pd.DataFrame(rows)


def plot_length_distribution(splits: Dict[str, pd.DataFrame], save: bool = True) -> None:
    """Histogram of word counts for each split (train only for clarity)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = {"train": "#4C72B0", "val": "#55A868", "test": "#C44E52"}

    for split, df in splits.items():
        texts       = df[TEXT_COL].fillna("")
        word_counts = texts.str.split().str.len()
        char_counts = texts.str.len()
        axes[0].hist(word_counts, bins=50, alpha=0.55,
                     label=split.capitalize(), color=colors.get(split))
        axes[1].hist(char_counts, bins=50, alpha=0.55,
                     label=split.capitalize(), color=colors.get(split))

    for ax, title, xlabel in zip(
        axes,
        ["Word Count Distribution", "Character Count Distribution"],
        ["Words per sample", "Characters per sample"],
    ):
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Frequency")
        ax.legend()

    # Mark the 95th and 99th percentiles on word-count plot (train)
    wc = splits["train"][TEXT_COL].fillna("").str.split().str.len()
    for pct, ls in [(95, "--"), (99, ":")]:
        val = wc.quantile(pct / 100)
        axes[0].axvline(val, color="red", linestyle=ls, linewidth=1.2,
                        label=f"p{pct}={int(val)}")
    axes[0].legend(fontsize=8)

    fig.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, "eda_length_distribution.png")
        fig.savefig(path, dpi=150)
        logger.info("Saved length distribution plot → %s", path)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# 4. Noise pattern analysis
# ══════════════════════════════════════════════════════════════════════════════

def _count_pattern(texts: pd.Series, pattern: re.Pattern) -> pd.Series:
    """Number of matches of pattern per text."""
    return texts.fillna("").apply(lambda t: len(pattern.findall(t)))


def noise_analysis(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    For each split, count rows containing URLs, @mentions, hashtags,
    emojis, English words (code-mixing), and Bangla characters.
    """
    rows = []
    for split, df in splits.items():
        texts = df[TEXT_COL].fillna("")
        n     = len(df)
        rows.append({
            "split":              split,
            "total":              n,
            "has_url":            (texts.str.contains(_URL_RE)).sum(),
            "has_mention":        (texts.str.contains(_MENTION_RE)).sum(),
            "has_hashtag":        (texts.str.contains(_HASHTAG_RE)).sum(),
            "has_emoji":          (texts.str.contains(_EMOJI_RE)).sum(),
            "has_english_word":   (texts.str.contains(_EN_WORD_RE)).sum(),
            "has_bangla_char":    (texts.str.contains(_BANGLA_CHAR_RE)).sum(),
            "pct_url":            round((texts.str.contains(_URL_RE)).sum() / n * 100, 2),
            "pct_mention":        round((texts.str.contains(_MENTION_RE)).sum() / n * 100, 2),
            "pct_hashtag":        round((texts.str.contains(_HASHTAG_RE)).sum() / n * 100, 2),
            "pct_emoji":          round((texts.str.contains(_EMOJI_RE)).sum() / n * 100, 2),
            "pct_english_word":   round((texts.str.contains(_EN_WORD_RE)).sum() / n * 100, 2),
        })
    return pd.DataFrame(rows)


def repeated_char_analysis(splits: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Count rows with 3+ consecutive repeated characters
    (e.g. 'আহহহহহ', 'hahaaaa') — a common informality signal.
    """
    _REPEAT_RE = re.compile(r"(.)\1{2,}")   # any char repeated 3+ times
    rows = []
    for split, df in splits.items():
        texts = df[TEXT_COL].fillna("")
        has_repeat = texts.str.contains(_REPEAT_RE)
        rows.append({
            "split":              split,
            "rows_with_repeats":  has_repeat.sum(),
            "pct_repeats":        round(has_repeat.sum() / len(df) * 100, 2),
        })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# 5. Sample inspection helpers
# ══════════════════════════════════════════════════════════════════════════════

def sample_by_label(df: pd.DataFrame, n: int = 3, seed: int = 42) -> pd.DataFrame:
    """Return n random examples per label from df."""
    rng = np.random.default_rng(seed)
    rows = []
    for label_int, label_name in LABEL_MAP.items():
        subset = df[df[LABEL_COL] == label_int]
        idx    = rng.choice(len(subset), size=min(n, len(subset)), replace=False)
        sample = subset.iloc[idx][[TEXT_COL, LABEL_COL]].copy()
        sample["label_name"] = label_name
        rows.append(sample)
    return pd.concat(rows, ignore_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# 6. Full EDA report (run directly)
# ══════════════════════════════════════════════════════════════════════════════

def _section(title: str) -> None:
    print(f"\n{'=' * 64}")
    print(f"  {title}")
    print("=" * 64)


def run_full_eda() -> None:
    """Run all analyses and print a consolidated report."""
    logging.basicConfig(level=logging.WARNING)   # suppress info noise during report
    splits = load_all_splits()

    # ── 1. Class distribution ─────────────────────────────────────────────────
    _section("1. CLASS DISTRIBUTION")
    dist_df = class_distribution(splits)
    print(dist_df.to_string(index=False))
    plot_class_distribution(splits)

    # ── 2. Missing values & duplicates ────────────────────────────────────────
    _section("2. MISSING VALUES & DUPLICATES (within split)")
    md_df = missing_and_duplicates(splits)
    print(md_df.to_string(index=False))

    _section("2b. CROSS-SPLIT DUPLICATES (data leakage check)")
    cross = cross_split_duplicates(splits)
    for (a, b), count in cross.items():
        status = "⚠ LEAKAGE" if count > 0 else "OK"
        print(f"  {a} ↔ {b}: {count} shared texts  [{status}]")

    # ── 3. Sentence length statistics ─────────────────────────────────────────
    _section("3. SENTENCE LENGTH STATISTICS")
    len_df = length_stats(splits)
    print(len_df.to_string(index=False))
    plot_length_distribution(splits)

    # ── 4. Noise patterns ─────────────────────────────────────────────────────
    _section("4. NOISE PATTERN ANALYSIS")
    noise_df = noise_analysis(splits)
    cols = ["split", "total", "has_url", "pct_url",
            "has_mention", "pct_mention", "has_hashtag", "pct_hashtag",
            "has_emoji", "pct_emoji", "has_english_word", "pct_english_word"]
    print(noise_df[cols].to_string(index=False))

    _section("4b. REPEATED CHARACTERS (3+ consecutive)")
    rep_df = repeated_char_analysis(splits)
    print(rep_df.to_string(index=False))

    # ── 5. Sample inspection ──────────────────────────────────────────────────
    _section("5. SAMPLE TEXTS PER CLASS (Train, n=2 each)")
    samples = sample_by_label(splits["train"], n=2)
    for _, row in samples.iterrows():
        print(f"\n  [{row['label_name']}] {row[TEXT_COL][:120]}")

    # ── Summary ───────────────────────────────────────────────────────────────
    _section("FINDINGS SUMMARY")
    train_wc = splits["train"][TEXT_COL].fillna("").str.split().str.len()
    p95_words = int(train_wc.quantile(0.95))
    p99_words = int(train_wc.quantile(0.99))
    noise_train = noise_df[noise_df["split"] == "train"].iloc[0]

    print(f"""
  Dataset       : SentNoB  |  Total rows: 15,728
  Class balance : Positive ~40% / Negative ~36% / Neutral ~23%
                  Mild imbalance — macro-F1 is the right primary metric.

  Text length   : p95 = {p95_words} words  |  p99 = {p99_words} words (Train)
                  → max_seq_length = 128 is a safe starting point.
                    Will revisit after tokenizer-level token counts in Phase 5.

  Noise (Train) :
    URLs         : {noise_train['has_url']:>5} rows ({noise_train['pct_url']}%)
    @mentions    : {noise_train['has_mention']:>5} rows ({noise_train['pct_mention']}%)
    Hashtags     : {noise_train['has_hashtag']:>5} rows ({noise_train['pct_hashtag']}%)
    Emojis       : {noise_train['has_emoji']:>5} rows ({noise_train['pct_emoji']}%)
    English words: {noise_train['has_english_word']:>5} rows ({noise_train['pct_english_word']}%)

  Preprocessing decisions (to be applied in Phase 4):
    ✔ Apply csebuetnlp normalizer (required for BanglaBERT)
    ✔ Replace URLs with [URL] placeholder
    ✔ Strip @mentions (not sentiment-bearing)
    ✔ Keep hashtag word, strip # symbol
    ✔ Keep emojis (sentiment-bearing; BanglaBERT normalizer handles them)
    ✔ Collapse repeated characters (3+ → 2)
    ✔ Strip extra whitespace
    ✗ No stopword removal (harmful for transformers)
    ✗ No lowercasing (Bangla has no case; preserves English code-mix casing)
""")
    print(f"  Plots saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    run_full_eda()
