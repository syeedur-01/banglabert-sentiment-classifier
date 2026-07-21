"""
tests/test_tokenization.py
---------------------------
Unit tests for src/tokenization/tokenizer.py

Covers:
  - Tokenizer loads with the correct vocab size
  - encode_text() returns the right tensor shapes for a single input
  - Padding pads to max_length
  - Truncation is applied when text exceeds max_length
  - Special tokens [CLS] and [SEP] are present in every encoding
  - tokenize_dataset() returns a DatasetDict with correct splits and columns
  - All token lengths are within bounds (0% exceed 128)

Note: tests marked @pytest.mark.slow require the tokenizer fixture (model checkpoint).
      Run with:  pytest --run-slow
"""

import pytest
import torch

from src.tokenization.tokenizer import MAX_SEQ_LENGTH, encode_text


# ── Tokenizer properties ──────────────────────────────────────────────────────

class TestTokenizerProperties:
    @pytest.mark.slow
    def test_vocab_size(self, tokenizer):
        assert tokenizer.vocab_size == 32000

    @pytest.mark.slow
    def test_special_tokens_present(self, tokenizer):
        assert tokenizer.cls_token is not None
        assert tokenizer.sep_token is not None
        assert tokenizer.pad_token is not None

    @pytest.mark.slow
    def test_pad_token_id_defined(self, tokenizer):
        assert tokenizer.pad_token_id is not None


# ── encode_text() ─────────────────────────────────────────────────────────────

class TestEncodeText:
    @pytest.mark.slow
    def test_output_keys(self, tokenizer):
        enc = encode_text(tokenizer, "আমি ভালো আছি")
        assert "input_ids"      in enc
        assert "attention_mask" in enc

    @pytest.mark.slow
    def test_input_ids_shape(self, tokenizer):
        enc = encode_text(tokenizer, "আমি ভালো আছি")
        assert enc["input_ids"].shape == (1, MAX_SEQ_LENGTH)

    @pytest.mark.slow
    def test_attention_mask_shape(self, tokenizer):
        enc = encode_text(tokenizer, "আমি ভালো আছি")
        assert enc["attention_mask"].shape == (1, MAX_SEQ_LENGTH)

    @pytest.mark.slow
    def test_returns_pytorch_tensors(self, tokenizer):
        enc = encode_text(tokenizer, "আমি ভালো আছি")
        assert isinstance(enc["input_ids"], torch.Tensor)

    @pytest.mark.slow
    def test_cls_token_at_position_zero(self, tokenizer):
        enc     = encode_text(tokenizer, "আমি ভালো আছি")
        ids     = enc["input_ids"][0].tolist()
        assert ids[0] == tokenizer.cls_token_id

    @pytest.mark.slow
    def test_padding_fills_to_max_length(self, tokenizer):
        # Short text — most positions should be padding
        enc    = encode_text(tokenizer, "হ্যালো")
        ids    = enc["input_ids"][0].tolist()
        pad_id = tokenizer.pad_token_id
        pad_count = ids.count(pad_id)
        assert pad_count > 0, "Expected padding for a very short input"

    @pytest.mark.slow
    def test_truncation_clips_to_max_length(self, tokenizer):
        # Generate a very long text (~500 words)
        long_text = " ".join(["আমি ভালো আছি"] * 100)
        enc = encode_text(tokenizer, long_text, max_length=MAX_SEQ_LENGTH)
        assert enc["input_ids"].shape == (1, MAX_SEQ_LENGTH)

    @pytest.mark.slow
    def test_empty_string_still_returns_tensor(self, tokenizer):
        from src.preprocessing.clean import clean_text
        cleaned = clean_text("")          # returns ""
        enc = encode_text(tokenizer, cleaned if cleaned else "[PAD]")
        assert enc["input_ids"].shape[1] == MAX_SEQ_LENGTH


# ── tokenize_dataset() ────────────────────────────────────────────────────────

class TestTokenizeDataset:
    @pytest.mark.slow
    def test_returns_dataset_dict(self, tokenizer):
        from src.tokenization.tokenizer import tokenize_dataset
        from datasets import DatasetDict
        ds = tokenize_dataset(tokenizer)
        assert isinstance(ds, DatasetDict)

    @pytest.mark.slow
    def test_split_keys(self, tokenizer):
        from src.tokenization.tokenizer import tokenize_dataset
        ds = tokenize_dataset(tokenizer)
        assert set(ds.keys()) == {"train", "val", "test"}

    @pytest.mark.slow
    def test_required_columns_present(self, tokenizer):
        from src.tokenization.tokenizer import tokenize_dataset
        ds = tokenize_dataset(tokenizer)
        required = {"input_ids", "attention_mask", "labels"}
        for split in ("train", "val", "test"):
            assert required.issubset(set(ds[split].column_names)), (
                f"Missing columns in {split}: {required - set(ds[split].column_names)}"
            )

    @pytest.mark.slow
    def test_split_sizes(self, tokenizer):
        from src.tokenization.tokenizer import tokenize_dataset
        ds = tokenize_dataset(tokenizer)
        assert len(ds["train"]) == 12575
        assert len(ds["val"])   == 1567
        assert len(ds["test"])  == 1586

    @pytest.mark.slow
    def test_no_tokens_exceed_max_length(self, tokenizer):
        """
        Verify that 0% of processed samples exceed MAX_SEQ_LENGTH tokens.
        This cross-checks the EDA finding that p99 = 55 tokens.
        """
        import pandas as pd
        import os
        from src.utils.common import load_config

        cfg           = load_config()
        processed_dir = os.path.join(
            pytest.project_root if hasattr(pytest, "project_root") else
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
            cfg["paths"]["processed_dir"]
        )
        df = pd.read_csv(os.path.join(processed_dir, "Train.csv"))
        over_limit = df["Data"].fillna("").apply(
            lambda t: len(tokenizer.encode(t, add_special_tokens=True,
                                           max_length=100_000, truncation=False))
            > MAX_SEQ_LENGTH
        ).sum()
        assert over_limit == 0, (
            f"{over_limit} training samples exceed {MAX_SEQ_LENGTH} tokens"
        )
