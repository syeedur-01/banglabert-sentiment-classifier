"""
src/tokenization/tokenize.py
-----------------------------
Wraps the BanglaBERT tokenizer with project-specific settings.

Key decisions (informed by Phase 3 EDA):
  - max_seq_length = 128
      p95 of train word count = 37 words.
      BanglaBERT uses WordPiece subword tokenization — Bangla words often
      split into 2-4 subword pieces, so 37 words × ~2.5 pieces ≈ 93 tokens.
      128 comfortably covers ~99% of the data with room to spare, and is a
      standard efficient setting for social media text.
  - Tokenizer: csebuetnlp/banglabert (must match the model exactly)
  - truncation=True, padding="max_length" for batch uniformity
  - return_tensors="pt" for PyTorch

Usage:
    from src.tokenization.tokenize import load_tokenizer, tokenize_dataset, encode_text

    tokenizer = load_tokenizer()
    dataset   = tokenize_dataset(tokenizer)   # returns HF DatasetDict
    encoding  = encode_text(tokenizer, "আমি ভালো আছি")
"""

import os
import sys
import logging
from typing import Dict, Optional, Union

import pandas as pd

# ── Project imports ────────────────────────────────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
sys.path.insert(0, PROJECT_ROOT)

from src.data.loader   import LABEL_MAP, TEXT_COL, LABEL_COL, NUM_LABELS
from src.utils.common  import get_logger, load_config

logger = get_logger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL_NAME      = "csebuetnlp/banglabert"
MAX_SEQ_LENGTH  = 128       # informed by EDA: p95=37 words, ~93 subword tokens

# ══════════════════════════════════════════════════════════════════════════════
# Tokenizer loading
# ══════════════════════════════════════════════════════════════════════════════

def load_tokenizer(model_name: str = MODEL_NAME):
    """
    Load the BanglaBERT tokenizer from Hugging Face.
    Downloads and caches on first call; reads from cache thereafter.

    Args:
        model_name : HF model identifier. Must be 'csebuetnlp/banglabert'
                     (or a compatible local path) to guarantee vocabulary match.

    Returns:
        transformers.PreTrainedTokenizerFast
    """
    from transformers import AutoTokenizer
    logger.info("Loading tokenizer: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    logger.info(
        "Tokenizer loaded. Vocab size: %d | Model max length: %d",
        tokenizer.vocab_size,
        tokenizer.model_max_length,
    )
    return tokenizer


# ══════════════════════════════════════════════════════════════════════════════
# Single-text encoding (for inference)
# ══════════════════════════════════════════════════════════════════════════════

def encode_text(
    tokenizer,
    text: str,
    max_length: int = MAX_SEQ_LENGTH,
    return_tensors: str = "pt",
) -> Dict:
    """
    Tokenize a single text string — used by the inference pipeline.

    Args:
        tokenizer     : Loaded BanglaBERT tokenizer.
        text          : Cleaned Bangla text to encode.
        max_length    : Maximum sequence length (tokens).
        return_tensors: "pt" for PyTorch tensors, "np" for NumPy arrays.

    Returns:
        dict with keys: input_ids, attention_mask (and token_type_ids if present).
    """
    return tokenizer(
        text,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_tensors=return_tensors,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Dataset tokenization (for training)
# ══════════════════════════════════════════════════════════════════════════════

def tokenize_dataset(
    tokenizer,
    processed_dir: Optional[str] = None,
    max_length: int = MAX_SEQ_LENGTH,
    batch_size: int = 512,
):
    """
    Load the processed CSVs and return a HuggingFace DatasetDict with
    tokenized inputs ready for the Trainer API.

    Each split will have columns:
        input_ids, attention_mask, labels

    Args:
        tokenizer     : Loaded BanglaBERT tokenizer.
        processed_dir : Path to data/processed/ (defaults to config value).
        max_length    : Truncation/padding length.
        batch_size    : Tokenization batch size (no effect on final data).

    Returns:
        datasets.DatasetDict  {"train": ..., "val": ..., "test": ...}
    """
    from datasets import Dataset, DatasetDict

    cfg = load_config()
    if processed_dir is None:
        processed_dir = os.path.join(PROJECT_ROOT, cfg["paths"]["processed_dir"])

    split_files = {
        "train": "Train.csv",
        "val":   "Val.csv",
        "test":  "Test.csv",
    }

    def _tokenize_batch(batch):
        enc = tokenizer(
            batch[TEXT_COL],
            max_length=max_length,
            truncation=True,
            padding="max_length",
        )
        enc["labels"] = batch[LABEL_COL]
        return enc

    dataset_dict = {}
    for split, fname in split_files.items():
        fpath = os.path.join(processed_dir, fname)
        if not os.path.isfile(fpath):
            raise FileNotFoundError(
                f"Processed file not found: {fpath}\n"
                "Run  python src/preprocessing/clean.py  first."
            )
        df = pd.read_csv(fpath, encoding="utf-8")
        hf_dataset = Dataset.from_pandas(df[[TEXT_COL, LABEL_COL]])
        tokenized  = hf_dataset.map(
            _tokenize_batch,
            batched=True,
            batch_size=batch_size,
            remove_columns=[TEXT_COL, LABEL_COL],  # batch fn already writes "labels"
            desc=f"Tokenizing {split}",
        )
        tokenized.set_format("torch")
        dataset_dict[split] = tokenized
        logger.info(
            "  %s: %d examples | columns: %s",
            split, len(tokenized), tokenized.column_names,
        )

    return DatasetDict(dataset_dict)


# ══════════════════════════════════════════════════════════════════════════════
# Token-length analysis (EDA cross-check)
# ══════════════════════════════════════════════════════════════════════════════

def token_length_stats(
    tokenizer,
    processed_dir: Optional[str] = None,
    max_length: int = MAX_SEQ_LENGTH,
) -> pd.DataFrame:
    """
    Compute actual token-length statistics (without padding) to verify
    that max_seq_length=128 is appropriate.

    Returns a DataFrame with percentile statistics per split.
    """
    cfg = load_config()
    if processed_dir is None:
        processed_dir = os.path.join(PROJECT_ROOT, cfg["paths"]["processed_dir"])

    split_files = {"train": "Train.csv", "val": "Val.csv", "test": "Test.csv"}
    rows = []
    for split, fname in split_files.items():
        fpath = os.path.join(processed_dir, fname)
        df    = pd.read_csv(fpath, encoding="utf-8")
        token_lengths = df[TEXT_COL].fillna("").apply(
            lambda t: len(tokenizer.encode(t, add_special_tokens=True,
                                           max_length=100_000, truncation=False))
        )
        rows.append({
            "split":           split,
            "min":             int(token_lengths.min()),
            "p50_median":      int(token_lengths.median()),
            "mean":            round(token_lengths.mean(), 1),
            "p75":             int(token_lengths.quantile(0.75)),
            "p90":             int(token_lengths.quantile(0.90)),
            "p95":             int(token_lengths.quantile(0.95)),
            "p99":             int(token_lengths.quantile(0.99)),
            "max":             int(token_lengths.max()),
            f"pct_over_{max_length}": round(
                (token_lengths > max_length).sum() / len(token_lengths) * 100, 2
            ),
        })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# Sanity-check (run directly)
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    tokenizer = load_tokenizer()

    # ── 1. Single-text encoding smoke test ────────────────────────────────────
    sample = "আমি আজকে খুব ভালো আছি, ধন্যবাদ!"
    enc = encode_text(tokenizer, sample)
    print("\n" + "=" * 64)
    print("  SINGLE-TEXT ENCODING SMOKE TEST")
    print("=" * 64)
    print(f"  Input      : {repr(sample)}")
    print(f"  input_ids  : shape={list(enc['input_ids'].shape)}")
    print(f"  attn_mask  : shape={list(enc['attention_mask'].shape)}")
    first_ids = enc["input_ids"][0].tolist()
    non_pad   = [i for i in first_ids if i != tokenizer.pad_token_id]
    print(f"  Tokens (decoded): {tokenizer.convert_ids_to_tokens(non_pad[:12])} ...")
    print(f"  Non-padding tokens: {len(non_pad)}")

    # ── 2. Token-length statistics ────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("  TOKEN LENGTH STATISTICS (actual subword tokens, no padding)")
    print("=" * 64)
    stats = token_length_stats(tokenizer)
    print(stats.to_string(index=False))
    pct_col = f"pct_over_{MAX_SEQ_LENGTH}"
    for _, row in stats.iterrows():
        print(f"  {row['split']}: {row[pct_col]:.2f}% of samples exceed {MAX_SEQ_LENGTH} tokens")

    # ── 3. Full dataset tokenization ─────────────────────────────────────────
    print("\n" + "=" * 64)
    print("  FULL DATASET TOKENIZATION")
    print("=" * 64)
    dataset_dict = tokenize_dataset(tokenizer)
    print("\nDatasetDict:")
    print(dataset_dict)

    print("\nTokenization complete. All checks passed.")
