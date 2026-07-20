"""
src/preprocessing/clean.py
--------------------------
Text preprocessing for BanglaBERT fine-tuning on SentNoB.

Preprocessing decisions (derived from Phase 3 EDA findings):

  APPLY:
    ✔ csebuetnlp normalizer     — Required. BanglaBERT was pretrained with this exact
                                   normalizer. Skipping it is the single biggest mistake.
    ✔ URL → [URL] placeholder   — Defensive (0 URLs found in EDA, but correct for new data).
    ✔ Strip @mentions           — Not sentiment-bearing (only 1 in entire train set).
    ✔ Hashtag # strip           — Keep the word, drop the # symbol (only 3 in train).
    ✔ Collapse repeated chars   — 3+ consecutive same-char → 2 (affects ~0.8% of texts).
    ✔ Strip extra whitespace    — Always safe; collapses multiple spaces, trims edges.

  DO NOT APPLY:
    ✗ Stopword removal          — Harmful for transformers; destroys grammatical context.
    ✗ Lowercasing               — Bangla has no case; English code-mix casing preserved.
    ✗ Emoji removal             — Emojis appear in 2.3% of texts and are sentiment-bearing.
    ✗ Aggressive punctuation    — Punctuation carries emphasis signal (!!! ???); preserved.

Usage:
    from src.preprocessing.clean import clean_text, preprocess_split, preprocess_all

    cleaned = clean_text("আমি খুশি!!! @user #love")
    df_clean = preprocess_split(df_raw)
    preprocess_all()   # reads data/raw/, writes data/processed/
"""

import os
import re
import sys
import logging
from typing import Optional

import pandas as pd

# ── Project imports ────────────────────────────────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
sys.path.insert(0, PROJECT_ROOT)

from src.data.loader import (
    load_all_splits, TEXT_COL, LABEL_COL, LABEL_MAP, _SPLIT_FILES
)
from src.utils.common import get_logger, load_config

logger = get_logger(__name__)

# ── BanglaBERT normalizer ──────────────────────────────────────────────────────
try:
    from normalizer import normalize as _bn_normalize
    _NORMALIZER_AVAILABLE = True
except Exception as e:
    logger.warning(
        "csebuetnlp normalizer not available: %s\n"
        "Install with: pip install git+https://github.com/csebuetnlp/normalizer\n"
        "Unicode normalization will be skipped.", e
    )
    _NORMALIZER_AVAILABLE = False

# ── Regex patterns ─────────────────────────────────────────────────────────────
_URL_RE     = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")          # group 1 = the word after #
_REPEAT_RE  = re.compile(r"(.)\1{2,}")       # 3+ consecutive same char


# ══════════════════════════════════════════════════════════════════════════════
# Core cleaning function
# ══════════════════════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """
    Apply the full preprocessing pipeline to a single string.

    Pipeline order (order matters):
      1. Null guard
      2. URL replacement
      3. Mention stripping
      4. Hashtag # stripping (keep word)
      5. Repeated-character collapsing
      6. Whitespace normalisation
      7. csebuetnlp Unicode normalisation (applied last, as recommended)

    Args:
        text : Raw input string.

    Returns:
        Cleaned string ready for BanglaBERT tokenisation.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # 1. Replace URLs with a placeholder token
    text = _URL_RE.sub("[URL]", text)

    # 2. Strip @mentions entirely (not sentiment-bearing)
    text = _MENTION_RE.sub("", text)

    # 3. Hashtag: strip # but keep the word (e.g. #ভালো → ভালো)
    text = _HASHTAG_RE.sub(r"\1", text)

    # 4. Collapse repeated characters: আহহহহ → আহহ, haaaa → haa
    text = _REPEAT_RE.sub(r"\1\1", text)

    # 5. Collapse multiple spaces; strip leading/trailing whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # 6. Apply the BanglaBERT normalizer last (handles Unicode normalization,
    #    Bangla-specific character variants, and emoji text conversion)
    if _NORMALIZER_AVAILABLE:
        try:
            text = _bn_normalize(text)
        except Exception as exc:
            logger.debug("Normalizer failed on text (skipping): %s | error: %s",
                         text[:50], exc)

    return text


# ══════════════════════════════════════════════════════════════════════════════
# DataFrame-level preprocessing
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_split(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply clean_text to every row in a split DataFrame.

    Args:
        df : Raw split DataFrame with columns [TEXT_COL, LABEL_COL].

    Returns:
        New DataFrame with cleaned text; label column is unchanged.
        Rows where cleaning produces an empty string are dropped with a warning.
    """
    df = df.copy()
    df[TEXT_COL] = df[TEXT_COL].apply(clean_text)

    # Drop rows where cleaning wiped out all content
    empty_mask = df[TEXT_COL] == ""
    if empty_mask.sum() > 0:
        logger.warning(
            "Dropped %d rows where text became empty after cleaning.", empty_mask.sum()
        )
        df = df[~empty_mask].reset_index(drop=True)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# Full pipeline: raw → processed
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_all(
    raw_dir: Optional[str] = None,
    out_dir: Optional[str] = None,
) -> None:
    """
    Read all three raw splits, preprocess them, and save to data/processed/.

    Output filenames mirror the input: Train.csv, Val.csv, Test.csv.
    The label column is written as-is (integers, no re-mapping).

    Args:
        raw_dir : Source directory (default: data/raw/).
        out_dir : Destination directory (default: data/processed/).
    """
    cfg = load_config()
    if raw_dir is None:
        raw_dir = os.path.join(PROJECT_ROOT, cfg["paths"]["raw_dir"])
    if out_dir is None:
        out_dir = os.path.join(PROJECT_ROOT, cfg["paths"]["processed_dir"])

    os.makedirs(out_dir, exist_ok=True)

    splits = load_all_splits(raw_dir=raw_dir)

    for split_name, df_raw in splits.items():
        logger.info("Preprocessing split: %s (%d rows) ...", split_name, len(df_raw))
        df_clean = preprocess_split(df_raw)

        # Verify label integrity after preprocessing
        _verify_labels(df_clean, split_name)

        out_fname = _SPLIT_FILES[split_name]   # Train.csv / Val.csv / Test.csv
        out_path  = os.path.join(out_dir, out_fname)
        df_clean[[TEXT_COL, LABEL_COL]].to_csv(out_path, index=False, encoding="utf-8")
        logger.info("  Saved → %s  (%d rows)", out_path, len(df_clean))


def _verify_labels(df: pd.DataFrame, split: str) -> None:
    """Raise if any unexpected label values are present after preprocessing."""
    expected = set(LABEL_MAP.keys())
    actual   = set(df[LABEL_COL].unique())
    unexpected = actual - expected
    if unexpected:
        raise ValueError(
            f"[{split}] Unexpected label values after preprocessing: {unexpected}\n"
            f"Expected: {expected}  (0=Neutral, 1=Positive, 2=Negative)"
        )


# ══════════════════════════════════════════════════════════════════════════════
# Sanity-check (run directly)
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # ── Test individual examples ───────────────────────────────────────────────
    test_cases = [
        # (input,                                   description)
        ("আমি খুশি!!! @user #love",                  "mention + hashtag + punct"),
        ("এটা https://example.com দেখো",             "URL"),
        ("আহহহহহহ কি দারুণ!!!",                      "repeated chars + punct"),
        ("ভাই এইটা চট্টগ্রাম , বাংলাদেশ হবে , ☺",   "emoji"),
        ("   অনেক    ভালো   লাগলো  ",                "extra whitespace"),
        ("",                                          "empty string"),
        (None,                                        "None input"),
    ]

    print("=" * 64)
    print("  CLEAN_TEXT UNIT TESTS")
    print("=" * 64)
    all_pass = True
    for text, desc in test_cases:
        result = clean_text(text)
        print(f"  [{desc}]")
        print(f"    IN : {repr(text)}")
        print(f"    OUT: {repr(result)}")
        print()

    # ── Run full preprocessing pipeline ───────────────────────────────────────
    print("=" * 64)
    print("  RUNNING FULL PREPROCESSING PIPELINE")
    print("=" * 64)
    preprocess_all()

    # ── Quick diff: raw vs cleaned row count ──────────────────────────────────
    cfg     = load_config()
    raw_dir = os.path.join(PROJECT_ROOT, cfg["paths"]["raw_dir"])
    out_dir = os.path.join(PROJECT_ROOT, cfg["paths"]["processed_dir"])
    print("\nRow count comparison (raw vs processed):")
    for split, fname in _SPLIT_FILES.items():
        raw_path = os.path.join(raw_dir, fname)
        out_path = os.path.join(out_dir, fname)
        raw_n    = len(pd.read_csv(raw_path))
        out_n    = len(pd.read_csv(out_path))
        diff     = raw_n - out_n
        status   = f"({diff} dropped)" if diff > 0 else "no rows dropped"
        print(f"  {split:<6}: raw={raw_n} → processed={out_n}  [{status}]")

    print("\nPreprocessing complete.")
