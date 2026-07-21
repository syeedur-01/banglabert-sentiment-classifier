"""
tests/test_data_loader.py
--------------------------
Unit tests for src/data/loader.py

Covers:
  - LABEL_MAP is exactly {0:"Neutral", 1:"Positive", 2:"Negative"}
  - load_split() loads correct row counts and column names
  - load_all_splits() returns all three splits
  - load_split() raises FileNotFoundError for a bad path
  - load_split() raises ValueError for an unknown split name
  - Label column contains only {0, 1, 2}
  - No null values in the text column
"""

import os
import pytest

from src.data.loader import (
    load_split,
    load_all_splits,
    LABEL_MAP,
    NUM_LABELS,
    TEXT_COL,
    LABEL_COL,
)

# ── Label mapping ─────────────────────────────────────────────────────────────

class TestLabelMap:
    def test_label_map_length(self):
        assert len(LABEL_MAP) == 3

    def test_label_map_keys(self):
        assert set(LABEL_MAP.keys()) == {0, 1, 2}

    def test_label_map_neutral(self):
        assert LABEL_MAP[0] == "Neutral"

    def test_label_map_positive(self):
        assert LABEL_MAP[1] == "Positive"

    def test_label_map_negative(self):
        assert LABEL_MAP[2] == "Negative"

    def test_num_labels(self):
        assert NUM_LABELS == 3

    def test_column_names(self):
        assert TEXT_COL  == "Data"
        assert LABEL_COL == "Label"


# ── Split loading ─────────────────────────────────────────────────────────────

class TestLoadSplit:
    def test_train_row_count(self, raw_dir):
        df = load_split("train", raw_dir=raw_dir)
        assert len(df) == 12575

    def test_val_row_count(self, raw_dir):
        df = load_split("val", raw_dir=raw_dir)
        assert len(df) == 1567

    def test_test_row_count(self, raw_dir):
        df = load_split("test", raw_dir=raw_dir)
        assert len(df) == 1586

    def test_columns_present(self, raw_dir):
        df = load_split("train", raw_dir=raw_dir)
        assert TEXT_COL  in df.columns
        assert LABEL_COL in df.columns

    def test_case_insensitive_split_name(self, raw_dir):
        df = load_split("TRAIN", raw_dir=raw_dir)
        assert len(df) == 12575

    def test_unknown_split_raises(self, raw_dir):
        with pytest.raises(ValueError, match="Unknown split"):
            load_split("dev", raw_dir=raw_dir)

    def test_bad_path_raises(self):
        with pytest.raises(FileNotFoundError):
            load_split("train", raw_dir="/nonexistent/path")


# ── Data integrity ────────────────────────────────────────────────────────────

class TestDataIntegrity:
    @pytest.mark.parametrize("split", ["train", "val", "test"])
    def test_no_null_text(self, all_splits, split):
        df = all_splits[split]
        assert df[TEXT_COL].isna().sum() == 0, f"{split}: found null text rows"

    @pytest.mark.parametrize("split", ["train", "val", "test"])
    def test_labels_are_valid(self, all_splits, split):
        df   = all_splits[split]
        vals = set(df[LABEL_COL].unique())
        assert vals.issubset({0, 1, 2}), f"{split}: unexpected label values {vals}"

    @pytest.mark.parametrize("split", ["train", "val", "test"])
    def test_all_classes_present(self, all_splits, split):
        df     = all_splits[split]
        labels = set(df[LABEL_COL].unique())
        assert labels == {0, 1, 2}, f"{split}: missing label classes"

    def test_total_row_count(self, all_splits):
        total = sum(len(df) for df in all_splits.values())
        assert total == 15728

    def test_load_all_splits_keys(self, all_splits):
        assert set(all_splits.keys()) == {"train", "val", "test"}
