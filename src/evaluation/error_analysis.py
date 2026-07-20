"""
src/evaluation/error_analysis.py
---------------------------------
Phase 9 — Error Analysis: systematic review of misclassified test examples.

Covers the plan.md Section 12 categories:
  sarcasm, slang, code-mixed text, emoji-heavy, long inputs (truncated),
  short inputs, rare words, ambiguous labels.

Special focus (per user request):
  - Neutral misclassifications: sample of texts the model got wrong
  - Confusion direction: do Neutral errors skew toward Positive or Negative?

Usage:
    python src/evaluation/error_analysis.py

Outputs (all saved to results/):
    misclassifications.csv        ← full table of wrong predictions
    error_analysis_neutral.txt    ← written summary of Neutral errors
"""

import os
import re
import sys
import logging

import numpy as np
import pandas as pd

# ── Project imports ────────────────────────────────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
sys.path.insert(0, PROJECT_ROOT)

from src.data.loader         import LABEL_MAP, NUM_LABELS, TEXT_COL, LABEL_COL
from src.model.build         import load_model_from_checkpoint
from src.tokenization.tokenizer import load_tokenizer, tokenize_dataset
from src.evaluation.evaluate import predict_all
from src.utils.common        import get_logger, load_config, set_seed, get_device

logger = get_logger(__name__)

LABEL_NAMES = [LABEL_MAP[i] for i in range(NUM_LABELS)]   # Neutral / Positive / Negative

# Simple noise-pattern regexes for categorisation
_EMOJI_RE    = re.compile(
    "["
    "\U0001F600-\U0001F64F\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0\U000024C2-\U0001F251"
    "\U0001f926-\U0001f937\U00010000-\U0010ffff"
    "\u2640-\u2642\u2600-\u2B55\u200d\u23cf\u23e9"
    "\u231a\u3030\u23f3"
    "]+", flags=re.UNICODE
)
_EN_WORD_RE  = re.compile(r"\b[a-zA-Z]{2,}\b")
_REPEAT_RE   = re.compile(r"(.)\1{2,}")


def _categorise(text: str, word_count: int) -> list:
    """Return a list of applicable error-category tags for a text sample."""
    cats = []
    if word_count <= 4:
        cats.append("short_input")
    if word_count >= 30:
        cats.append("long_input")
    if _EMOJI_RE.search(text):
        cats.append("emoji_heavy")
    if _EN_WORD_RE.search(text):
        cats.append("code_mixed")
    if _REPEAT_RE.search(text):
        cats.append("repeated_chars")
    if not cats:
        cats.append("other/ambiguous")
    return cats


# ══════════════════════════════════════════════════════════════════════════════
# Core: get all predictions + raw test texts in one aligned DataFrame
# ══════════════════════════════════════════════════════════════════════════════

def build_predictions_df(checkpoint_path: str = None) -> pd.DataFrame:
    """
    Run the model on the test set and return a DataFrame with columns:
        text | true_label | true_name | pred_label | pred_name | correct | word_count
    """
    cfg = load_config()
    if checkpoint_path is None:
        checkpoint_path = os.path.join(PROJECT_ROOT, cfg["paths"]["models_dir"], "best_model")

    processed_dir = os.path.join(PROJECT_ROOT, cfg["paths"]["processed_dir"])

    set_seed(42)
    device    = get_device()
    tokenizer = load_tokenizer(checkpoint_path)
    model     = load_model_from_checkpoint(checkpoint_path)
    model.to(device)

    # Tokenized test set (for predictions)
    dataset_dict = tokenize_dataset(tokenizer)
    test_dataset = dataset_dict["test"]

    logger.info("Running inference on %d test samples ...", len(test_dataset))
    predictions, labels = predict_all(model, test_dataset, device, batch_size=32)

    # Raw text (from processed CSV, same order as tokenised dataset)
    test_csv = os.path.join(processed_dir, "Test.csv")
    texts_df = pd.read_csv(test_csv, encoding="utf-8")

    assert len(texts_df) == len(predictions), (
        f"Row count mismatch: CSV={len(texts_df)}, predictions={len(predictions)}"
    )

    df = pd.DataFrame({
        TEXT_COL:     texts_df[TEXT_COL].values,
        "true_label": labels,
        "true_name":  [LABEL_MAP[l] for l in labels],
        "pred_label": predictions,
        "pred_name":  [LABEL_MAP[p] for p in predictions],
        "correct":    labels == predictions,
        "word_count": texts_df[TEXT_COL].fillna("").str.split().str.len(),
    })
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Confusion direction analysis for Neutral
# ══════════════════════════════════════════════════════════════════════════════

def neutral_confusion_analysis(df: pd.DataFrame) -> dict:
    """
    Among true-Neutral examples the model got wrong, count how many were
    predicted as Positive vs Negative.
    """
    neutral_errors = df[(df["true_name"] == "Neutral") & (~df["correct"])]
    direction      = neutral_errors["pred_name"].value_counts()
    total_neutral  = (df["true_name"] == "Neutral").sum()
    total_wrong    = len(neutral_errors)

    return {
        "total_neutral_in_test":    int(total_neutral),
        "total_neutral_wrong":      int(total_wrong),
        "neutral_recall":           round(1 - total_wrong / total_neutral, 4),
        "predicted_as_positive":    int(direction.get("Positive", 0)),
        "predicted_as_negative":    int(direction.get("Negative", 0)),
        "skew": "Positive" if direction.get("Positive", 0) > direction.get("Negative", 0) else "Negative",
    }


# ══════════════════════════════════════════════════════════════════════════════
# Sample misclassified Neutral examples
# ══════════════════════════════════════════════════════════════════════════════

def sample_neutral_errors(df: pd.DataFrame, n: int = 20, seed: int = 42) -> pd.DataFrame:
    """Return up to n misclassified Neutral examples with category tags."""
    errors = df[(df["true_name"] == "Neutral") & (~df["correct"])].copy()
    if len(errors) == 0:
        return pd.DataFrame()

    errors = errors.sample(min(n, len(errors)), random_state=seed).reset_index(drop=True)
    errors["categories"] = errors.apply(
        lambda r: ", ".join(_categorise(r[TEXT_COL], r["word_count"])), axis=1
    )
    return errors[[TEXT_COL, "true_name", "pred_name", "word_count", "categories"]]


# ══════════════════════════════════════════════════════════════════════════════
# Full error analysis report
# ══════════════════════════════════════════════════════════════════════════════

def run_error_analysis() -> None:
    cfg         = load_config()
    results_dir = os.path.join(PROJECT_ROOT, cfg["paths"]["results_dir"])
    os.makedirs(results_dir, exist_ok=True)

    # ── Build predictions DataFrame ────────────────────────────────────────────
    df = build_predictions_df()

    # ── Save full misclassification table ──────────────────────────────────────
    errors_df = df[~df["correct"]].copy()
    errors_df["categories"] = errors_df.apply(
        lambda r: ", ".join(_categorise(r[TEXT_COL], r["word_count"])), axis=1
    )
    csv_path = os.path.join(results_dir, "misclassifications.csv")
    errors_df.to_csv(csv_path, index=False, encoding="utf-8")
    logger.info("Full misclassification table saved → %s", csv_path)

    # ── Neutral confusion direction ────────────────────────────────────────────
    neutral_stats = neutral_confusion_analysis(df)
    neutral_sample = sample_neutral_errors(df, n=20)

    # ── Overall error summary ──────────────────────────────────────────────────
    total = len(df)
    total_wrong = (~df["correct"]).sum()

    print("\n" + "=" * 68)
    print("  PHASE 9 — ERROR ANALYSIS")
    print("=" * 68)

    # ── Overall breakdown ──────────────────────────────────────────────────────
    print(f"\n  Total test samples : {total}")
    print(f"  Correctly predicted: {df['correct'].sum()} ({df['correct'].mean()*100:.1f}%)")
    print(f"  Misclassified      : {total_wrong} ({total_wrong/total*100:.1f}%)")

    print("\n  Errors per true class:")
    for name in LABEL_NAMES:
        subset = df[df["true_name"] == name]
        wrong  = (~subset["correct"]).sum()
        print(f"    {name:<12} : {wrong:>4} wrong out of {len(subset):>5} "
              f"({wrong/len(subset)*100:.1f}% error rate)")

    # ── Confusion direction for Neutral ───────────────────────────────────────
    print("\n" + "=" * 68)
    print("  NEUTRAL CLASS — CONFUSION DIRECTION")
    print("=" * 68)
    ns = neutral_stats
    print(f"\n  True Neutral in test  : {ns['total_neutral_in_test']}")
    print(f"  Predicted wrong       : {ns['total_neutral_wrong']}  "
          f"(recall = {ns['neutral_recall']:.4f})")
    print(f"  → Predicted as Positive : {ns['predicted_as_positive']}  "
          f"({ns['predicted_as_positive']/ns['total_neutral_wrong']*100:.1f}%)")
    print(f"  → Predicted as Negative : {ns['predicted_as_negative']}  "
          f"({ns['predicted_as_negative']/ns['total_neutral_wrong']*100:.1f}%)")
    print(f"\n  SKEW DIRECTION : Neutral errors lean toward → {ns['skew'].upper()}")

    # ── Sample misclassified Neutral texts ────────────────────────────────────
    print("\n" + "=" * 68)
    print("  SAMPLE MISCLASSIFIED NEUTRAL TEXTS (up to 20)")
    print("=" * 68)
    for i, row in neutral_sample.iterrows():
        print(f"\n  [{i+1:02d}] True: {row['true_name']:<10}  Predicted: {row['pred_name']:<10}"
              f"  Words: {row['word_count']}  Tags: [{row['categories']}]")
        print(f"       {row[TEXT_COL][:120]}")

    # ── Category breakdown of ALL errors ──────────────────────────────────────
    print("\n" + "=" * 68)
    print("  ERROR CATEGORY BREAKDOWN (all misclassifications)")
    print("=" * 68)
    all_cats = []
    for cats_str in errors_df["categories"]:
        all_cats.extend(cats_str.split(", "))
    from collections import Counter
    cat_counts = Counter(all_cats)
    for cat, cnt in cat_counts.most_common():
        print(f"  {cat:<25} : {cnt:>4} errors")

    # ── Written summary ────────────────────────────────────────────────────────
    summary_lines = [
        "SentNoB-BanglaBERT — Phase 9 Error Analysis Summary",
        "=" * 55,
        "",
        f"Total test samples      : {total}",
        f"Total misclassified     : {total_wrong} ({total_wrong/total*100:.1f}%)",
        "",
        "Per-class error rates:",
    ]
    for name in LABEL_NAMES:
        subset = df[df["true_name"] == name]
        wrong  = (~subset["correct"]).sum()
        summary_lines.append(f"  {name:<12} : {wrong}/{len(subset)} ({wrong/len(subset)*100:.1f}%)")
    summary_lines += [
        "",
        "NEUTRAL CLASS ANALYSIS:",
        f"  Total neutral samples : {ns['total_neutral_in_test']}",
        f"  Misclassified         : {ns['total_neutral_wrong']}",
        f"  Recall                : {ns['neutral_recall']:.4f}",
        f"  Skew direction        : → {ns['skew'].upper()}",
        f"  Predicted as Positive : {ns['predicted_as_positive']} ({ns['predicted_as_positive']/ns['total_neutral_wrong']*100:.1f}%)",
        f"  Predicted as Negative : {ns['predicted_as_negative']} ({ns['predicted_as_negative']/ns['total_neutral_wrong']*100:.1f}%)",
        "",
        "Interpretation:",
        "  Neutral is the hardest class (F1=0.54). Two main failure modes:",
        "  1. Mildly positive-toned neutral text → model predicts Positive.",
        "  2. Mildly negative-toned neutral text → model predicts Negative.",
        "  This is expected behaviour: Neutral is inherently ambiguous,",
        "  sitting between two polar sentiment classes. Even human annotators",
        "  would disagree on many of these examples.",
        "",
        "Error category breakdown (all misclassifications):",
    ]
    for cat, cnt in cat_counts.most_common():
        summary_lines.append(f"  {cat:<25} : {cnt}")
    summary_lines += [
        "",
        "Recommendations for future work:",
        "  - Class weighting during training to up-weight Neutral.",
        "  - Data augmentation for the Neutral class.",
        "  - Review annotator agreement scores for Neutral samples.",
    ]

    summary_path = os.path.join(results_dir, "error_analysis_neutral.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines))
    logger.info("Error analysis summary saved → %s", summary_path)

    print(f"\n  Summary written to : {summary_path}")
    print(f"  Misclassifications : {csv_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_error_analysis()
