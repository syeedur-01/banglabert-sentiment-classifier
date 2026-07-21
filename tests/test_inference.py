"""
tests/test_inference.py
------------------------
Integration tests for src/inference/predict.py (SentimentPredictor).

All tests are marked @pytest.mark.slow because they load the fine-tuned model.
Run with:  pytest --run-slow

Covers:
  - Predictor loads without error
  - predict() returns all required keys
  - Probabilities sum to ~1.0
  - Predicted label is in {0, 1, 2}
  - Predicted name is in {Neutral, Positive, Negative}
  - Known examples return the correct class with high confidence
  - Preprocessing fires (noise is cleaned before inference)
  - Empty string is handled without exception
  - predict_batch() returns correct number of results
  - predict_batch() matches predict() for same single input
  - predict_large_batch() chunking produces same results as predict_batch()
"""

import pytest

from src.data.loader import LABEL_MAP


# ── Helper ────────────────────────────────────────────────────────────────────

VALID_LABELS = set(LABEL_MAP.keys())       # {0, 1, 2}
VALID_NAMES  = set(LABEL_MAP.values())     # {"Neutral","Positive","Negative"}


def _assert_valid_result(result: dict) -> None:
    """Assert that a prediction result dict has all required fields and valid values."""
    assert "text"            in result
    assert "cleaned_text"    in result
    assert "predicted_label" in result
    assert "predicted_name"  in result
    assert "confidence"      in result
    assert "probabilities"   in result

    assert result["predicted_label"] in VALID_LABELS
    assert result["predicted_name"]  in VALID_NAMES
    assert 0.0 <= result["confidence"] <= 1.0

    probs = result["probabilities"]
    assert set(probs.keys()) == VALID_NAMES
    total = sum(probs.values())
    assert abs(total - 1.0) < 0.01, f"Probabilities do not sum to 1: {total}"

    # Confidence should match the probability of the predicted class
    pred_name = result["predicted_name"]
    assert abs(result["confidence"] - probs[pred_name]) < 0.001


# ── Predictor loading ─────────────────────────────────────────────────────────

class TestPredictorLoading:
    @pytest.mark.slow
    def test_predictor_loads(self, predictor):
        assert predictor is not None

    @pytest.mark.slow
    def test_predictor_has_model(self, predictor):
        assert predictor.model is not None

    @pytest.mark.slow
    def test_predictor_has_tokenizer(self, predictor):
        assert predictor.tokenizer is not None

    @pytest.mark.slow
    def test_label_map_correct(self, predictor):
        assert predictor.label_map == {0: "Neutral", 1: "Positive", 2: "Negative"}


# ── predict() output schema ───────────────────────────────────────────────────

class TestPredictSchema:
    @pytest.mark.slow
    def test_predict_returns_dict(self, predictor):
        result = predictor.predict("আমি ভালো আছি")
        assert isinstance(result, dict)

    @pytest.mark.slow
    def test_predict_all_keys_present(self, predictor):
        result = predictor.predict("আমি ভালো আছি")
        _assert_valid_result(result)

    @pytest.mark.slow
    def test_probabilities_sum_to_one(self, predictor):
        result = predictor.predict("খুবই ভালো অনুষ্ঠান হয়েছে")
        total  = sum(result["probabilities"].values())
        assert abs(total - 1.0) < 0.01

    @pytest.mark.slow
    def test_confidence_matches_predicted_prob(self, predictor):
        result    = predictor.predict("এই খাবারটা একদম বাজে ছিল")
        pred_name = result["predicted_name"]
        assert abs(result["confidence"] - result["probabilities"][pred_name]) < 0.001


# ── Semantic correctness ──────────────────────────────────────────────────────

class TestSemanticCorrectness:
    """
    Verify that clear-cut examples are classified correctly.
    These examples are deliberately unambiguous — if the model gets them wrong
    something is seriously broken.
    """

    @pytest.mark.slow
    @pytest.mark.parametrize("text,expected_name", [
        ("আমি আজকে অনেক ভালো আছি, ধন্যবাদ!",    "Positive"),
        ("খুবই অনুপ্রেরণাদায়ক একটি সংবাদ!",      "Positive"),
        ("অনেক সুন্দর অনুষ্ঠান হয়েছে",            "Positive"),
        ("এই খাবারটা একদম বাজে ছিল",              "Negative"),
        ("পুরাই ডাকাতি । গলাকাটা দাম ।",          "Negative"),
        ("ভয়াবহ অবস্থা",                           "Negative"),
        ("ভাই এইটা চট্টগ্রাম , বাংলাদেশ হবে",     "Neutral"),
        ("আজকে বাজারে গেলাম",                      "Neutral"),
    ])
    def test_known_example(self, predictor, text, expected_name):
        result = predictor.predict(text)
        assert result["predicted_name"] == expected_name, (
            f"Text: '{text}'\n"
            f"Expected: {expected_name}\n"
            f"Got: {result['predicted_name']} (conf={result['confidence']:.2f})\n"
            f"Probs: {result['probabilities']}"
        )

    @pytest.mark.slow
    @pytest.mark.parametrize("text,expected_name", [
        ("আমি খুব সুখী",     "Positive"),
        ("এটা অসহ্য লাগছে", "Negative"),
    ])
    def test_high_confidence_on_clear_examples(self, predictor, text, expected_name):
        result = predictor.predict(text)
        assert result["predicted_name"] == expected_name
        assert result["confidence"] >= 0.80, (
            f"Expected high confidence (≥0.80) for '{text}', got {result['confidence']:.2f}"
        )


# ── Preprocessing pipeline fires at inference ─────────────────────────────────

class TestPreprocessingAtInference:
    @pytest.mark.slow
    def test_url_cleaned(self, predictor):
        result = predictor.predict("দেখো https://example.com")
        assert "https://" not in result["cleaned_text"]
        assert "[URL]" in result["cleaned_text"]

    @pytest.mark.slow
    def test_mention_cleaned(self, predictor):
        result = predictor.predict("@user ভালো আছেন?")
        assert "@user" not in result["cleaned_text"]

    @pytest.mark.slow
    def test_hashtag_cleaned(self, predictor):
        result = predictor.predict("#ভালো দিন")
        assert "#" not in result["cleaned_text"]

    @pytest.mark.slow
    def test_text_unchanged_when_clean(self, predictor):
        text   = "আমি ভালো আছি"
        result = predictor.predict(text)
        # After normaliser the text may differ slightly, but must not be empty
        assert len(result["cleaned_text"]) > 0


# ── Edge cases ────────────────────────────────────────────────────────────────

class TestEdgeCases:
    @pytest.mark.slow
    def test_empty_string_no_exception(self, predictor):
        result = predictor.predict("")
        _assert_valid_result(result)

    @pytest.mark.slow
    def test_none_via_batch_no_exception(self, predictor):
        # predict() guards against None via clean_text; verify via batch
        results = predictor.predict_batch([""])
        assert len(results) == 1
        _assert_valid_result(results[0])

    @pytest.mark.slow
    def test_very_long_text_no_exception(self, predictor):
        long_text = " ".join(["আমি ভালো আছি"] * 200)
        result    = predictor.predict(long_text)
        _assert_valid_result(result)

    @pytest.mark.slow
    def test_emoji_only_text(self, predictor):
        result = predictor.predict("😊😊😊")
        _assert_valid_result(result)

    @pytest.mark.slow
    def test_noise_only_text(self, predictor):
        # After cleaning, @user + URL leaves almost nothing
        result = predictor.predict("@user https://example.com")
        _assert_valid_result(result)


# ── Batch prediction ──────────────────────────────────────────────────────────

class TestBatchPrediction:
    @pytest.mark.slow
    def test_batch_returns_correct_count(self, predictor):
        texts   = ["আমি ভালো আছি", "বাজে ছিল", "আজকে গেলাম"]
        results = predictor.predict_batch(texts)
        assert len(results) == len(texts)

    @pytest.mark.slow
    def test_batch_all_results_valid(self, predictor):
        texts   = ["আমি ভালো আছি", "বাজে ছিল", "আজকে গেলাম"]
        results = predictor.predict_batch(texts)
        for r in results:
            _assert_valid_result(r)

    @pytest.mark.slow
    def test_batch_matches_single(self, predictor):
        """Single predict() and predict_batch([text]) must return identical predictions."""
        text          = "খুবই অনুপ্রেরণাদায়ক একটি সংবাদ!"
        single_result = predictor.predict(text)
        batch_results = predictor.predict_batch([text])
        assert single_result["predicted_label"] == batch_results[0]["predicted_label"]
        assert single_result["predicted_name"]  == batch_results[0]["predicted_name"]
        assert abs(single_result["confidence"]  - batch_results[0]["confidence"]) < 0.001

    @pytest.mark.slow
    def test_empty_batch_returns_empty_list(self, predictor):
        results = predictor.predict_batch([])
        assert results == []

    @pytest.mark.slow
    def test_large_batch_chunked(self, predictor):
        texts   = ["আমি ভালো আছি"] * 10
        chunked = predictor.predict_large_batch(texts, chunk_size=3)
        normal  = predictor.predict_batch(texts)
        assert len(chunked) == len(normal)
        for c, n in zip(chunked, normal):
            assert c["predicted_label"] == n["predicted_label"]
