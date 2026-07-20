"""
src/data/loader.py
------------------
Load the raw SentNoB CSV splits into a consistent in-memory format.

Label mapping (fixed — must never change):
    0 → Neutral
    1 → Positive
    2 → Negative

Column names (as they appear in the raw CSVs):
    Data  → the raw Bangla social media text
    Label → integer sentiment label (0/1/2)

Usage:
    from src.data.loader import load_split, load_all_splits, LABEL_MAP

    train_df = load_split("train")
    all_dfs  = load_all_splits()   # {"train": df, "val": df, "test": df}
"""

import os
import logging
import pandas as pd
from typing import Dict

logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")

# ── Column names (exactly as they appear in the raw CSVs) ─────────────────────
TEXT_COL  = "Data"
LABEL_COL = "Label"

# ── Label mapping — single source of truth for the entire project ─────────────
# 0 = Neutral, 1 = Positive, 2 = Negative
# This mapping must be used identically in preprocessing, training,
# evaluation, and inference. Never infer or reassign it.
LABEL_MAP: Dict[int, str] = {
    0: "Neutral",
    1: "Positive",
    2: "Negative",
}
INT_TO_LABEL = LABEL_MAP                        # alias for clarity
LABEL_TO_INT: Dict[str, int] = {v: k for k, v in LABEL_MAP.items()}
NUM_LABELS = len(LABEL_MAP)                     # 3

# ── Split filename mapping ─────────────────────────────────────────────────────
_SPLIT_FILES: Dict[str, str] = {
    "train": "Train.csv",
    "val":   "Val.csv",
    "test":  "Test.csv",
}


def load_split(
    split: str,
    raw_dir: str = RAW_DIR,
    validate: bool = True,
) -> pd.DataFrame:
    """
    Load one split of the SentNoB dataset.

    Args:
        split    : One of "train", "val", "test" (case-insensitive).
        raw_dir  : Directory containing the raw CSV files.
        validate : If True, raise ValueError on unexpected columns or labels.

    Returns:
        pd.DataFrame with columns [TEXT_COL, LABEL_COL] and integer labels.

    Raises:
        FileNotFoundError : If the CSV file does not exist.
        ValueError        : If columns or label values are unexpected.
    """
    split_key = split.lower()
    if split_key not in _SPLIT_FILES:
        raise ValueError(
            f"Unknown split '{split}'. Valid options: {list(_SPLIT_FILES.keys())}"
        )

    fpath = os.path.join(raw_dir, _SPLIT_FILES[split_key])
    if not os.path.isfile(fpath):
        raise FileNotFoundError(
            f"Raw data file not found: {fpath}\n"
            "Run  python src/data/download.py  to download the dataset."
        )

    logger.info("Loading %s split from %s ...", split_key, fpath)
    df = pd.read_csv(fpath, encoding="utf-8")

    if validate:
        _validate(df, split_key, fpath)

    logger.info("  %s: %d rows loaded.", split_key, len(df))
    return df


def load_all_splits(
    raw_dir: str = RAW_DIR,
    validate: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Load all three splits at once.

    Returns:
        {"train": df_train, "val": df_val, "test": df_test}
    """
    return {
        split: load_split(split, raw_dir=raw_dir, validate=validate)
        for split in _SPLIT_FILES
    }


# ── Internal helpers ───────────────────────────────────────────────────────────

def _validate(df: pd.DataFrame, split: str, fpath: str) -> None:
    """Raise ValueError if columns or label values are not as expected."""
    # Column check
    expected_cols = {TEXT_COL, LABEL_COL}
    actual_cols   = set(df.columns)
    if not expected_cols.issubset(actual_cols):
        raise ValueError(
            f"[{split}] Expected columns {expected_cols}, "
            f"got {actual_cols} in {fpath}"
        )

    # Label value check
    expected_labels = set(LABEL_MAP.keys())        # {0, 1, 2}
    actual_labels   = set(df[LABEL_COL].unique())
    unknown = actual_labels - expected_labels
    if unknown:
        raise ValueError(
            f"[{split}] Unexpected label values {unknown} in {fpath}.\n"
            f"Expected only: {expected_labels}  (0=Neutral, 1=Positive, 2=Negative)"
        )

    # Null text check
    null_count = df[TEXT_COL].isna().sum()
    if null_count > 0:
        logger.warning("[%s] Found %d null text rows.", split, null_count)


# ── Quick sanity-check (run this file directly) ───────────────────────────────
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("Label mapping:", LABEL_MAP)
    print()

    splits = load_all_splits()
    for name, df in splits.items():
        dist = df[LABEL_COL].value_counts().sort_index()
        print(f"{name:>5}: {len(df):>6} rows | "
              + " | ".join(f"{LABEL_MAP[k]}={v}" for k, v in dist.items()))

    print("\nAll splits loaded successfully.")
    sys.exit(0)
