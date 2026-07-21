"""
tests/test_preprocessing.py
----------------------------
Unit tests for src/preprocessing/clean.py

Covers:
  - None and empty string guard
  - URL replacement → [URL]
  - @mention stripping
  - Hashtag # stripping (word preserved)
  - Repeated-character collapsing (3+ → 2)
  - Whitespace normalisation
  - Emoji preservation
  - Label column is unchanged after preprocess_split()
  - Row count is preserved when no empty-after-clean rows exist
  - Processed CSVs exist on disk with correct columns
"""

import os
import pytest
import pandas as pd

from src.preprocessing.clean import clean_text, preprocess_split
from src.data.loader import TEXT_COL, LABEL_COL, LABEL_MAP


# ── clean_text() unit tests ───────────────────────────────────────────────────

class TestCleanText:
    def test_none_returns_empty(self):
        assert clean_text(None) == ""

    def test_empty_string_returns_empty(self):
        assert clean_text("") == ""

    def test_whitespace_only_returns_empty(self):
        assert clean_text("   ") == ""

    def test_url_replaced(self):
        result = clean_text("দেখো https://example.com এখানে")
        assert "[URL]" in result
        assert "https://" not in result

    def test_www_url_replaced(self):
        result = clean_text("www.google.com সাইট")
        assert "[URL]" in result

    def test_mention_stripped(self):
        result = clean_text("@user ভালো আছেন?")
        assert "@user" not in result
        assert "ভালো" in result

    def test_hashtag_symbol_stripped_word_kept(self):
        result = clean_text("#ভালো দিন")
        assert "#" not in result
        assert "ভালো" in result

    def test_hashtag_english_word_kept(self):
        result = clean_text("#love #peace")
        assert "#" not in result
        # words should still be present (possibly normalised)
        assert "love" in result or "peace" in result

    def test_repeated_chars_collapsed(self):
        # আহহহহহহ should become আহহ (3+ → 2)
        result = clean_text("আহহহহহহ কি দারুণ")
        # The repeated hhh chars should be at most 2 consecutive
        import re
        assert not re.search(r"(.)\1{2,}", result), (
            f"Repeated chars not collapsed: {result}"
        )

    def test_extra_whitespace_collapsed(self):
        result = clean_text("অনেক    ভালো   লাগলো")
        assert "  " not in result          # no double spaces
        assert result == result.strip()    # no leading/trailing space

    def test_emoji_preserved(self):
        # Emojis are sentiment-bearing and must NOT be removed
        result = clean_text("ভালো আছি ☺")
        assert "☺" in result

    def test_plain_bangla_unchanged_content(self):
        text   = "আমি ভালো আছি"
        result = clean_text(text)
        # Core words should survive normalisation
        assert len(result) > 0

    def test_combined_noise(self):
        """URL + mention + hashtag + repeat all handled in one pass."""
        text   = "@user দেখো https://x.com #ভালো আহহহহ"
        result = clean_text(text)
        assert "@user" not in result
        assert "https://" not in result
        assert "#" not in result
        import re
        assert not re.search(r"(.)\1{2,}", result)


# ── preprocess_split() tests ──────────────────────────────────────────────────

@pytest.fixture(scope="module")
def small_df():
    """A minimal synthetic DataFrame matching the raw schema."""
    return pd.DataFrame({
        TEXT_COL:  [
            "আমি ভালো আছি",
            "@user দেখো https://example.com #ভালো",
            "আহহহহহহহ কি মজা",
            "পুরাই বাজে ছিল",
        ],
        LABEL_COL: [0, 1, 2, 2],
    })


class TestPreprocessSplit:

    def test_returns_dataframe(self, small_df):
        result = preprocess_split(small_df)
        assert isinstance(result, pd.DataFrame)

    def test_label_column_unchanged(self, small_df):
        result = preprocess_split(small_df)
        assert list(result[LABEL_COL]) == list(small_df[LABEL_COL])

    def test_text_column_present(self, small_df):
        result = preprocess_split(small_df)
        assert TEXT_COL in result.columns

    def test_row_count_preserved(self, small_df):
        result = preprocess_split(small_df)
        assert len(result) == len(small_df)

    def test_labels_still_valid_after_clean(self, small_df):
        result = preprocess_split(small_df)
        assert set(result[LABEL_COL].unique()).issubset({0, 1, 2})


# ── Processed CSVs on disk ────────────────────────────────────────────────────

class TestProcessedFiles:
    @pytest.mark.parametrize("fname", ["Train.csv", "Val.csv", "Test.csv"])
    def test_processed_file_exists(self, processed_dir, fname):
        path = os.path.join(processed_dir, fname)
        assert os.path.isfile(path), f"Missing: {path}"

    @pytest.mark.parametrize("fname,expected_rows", [
        ("Train.csv", 12575),
        ("Val.csv",   1567),
        ("Test.csv",  1586),
    ])
    def test_processed_row_count(self, processed_dir, fname, expected_rows):
        df = pd.read_csv(os.path.join(processed_dir, fname))
        assert len(df) == expected_rows

    @pytest.mark.parametrize("fname", ["Train.csv", "Val.csv", "Test.csv"])
    def test_processed_columns(self, processed_dir, fname):
        df = pd.read_csv(os.path.join(processed_dir, fname))
        assert TEXT_COL  in df.columns
        assert LABEL_COL in df.columns

    @pytest.mark.parametrize("fname", ["Train.csv", "Val.csv", "Test.csv"])
    def test_processed_labels_valid(self, processed_dir, fname):
        df   = pd.read_csv(os.path.join(processed_dir, fname))
        vals = set(df[LABEL_COL].unique())
        assert vals.issubset({0, 1, 2})
