"""
src/inference/predict.py
------------------------
Production-ready inference pipeline for the fine-tuned BanglaBERT sentiment model.

The pipeline applies the *exact same* steps used during training:
  1. clean_text()  (src/preprocessing/clean.py)   — URL/mention/hashtag/repeat/whitespace/normalizer
  2. tokenizer()   (csebuetnlp/banglabert)         — WordPiece, max_length=128, padding
  3. model()       (fine-tuned checkpoint)         — ELECTRA → classification head → logits
  4. softmax + argmax                              — probabilities + predicted label

Label mapping (fixed — mirrors src/data/loader.py):
    0 = Neutral  |  1 = Positive  |  2 = Negative

Usage:
    # Single text
    from src.inference.predict import SentimentPredictor
    predictor = SentimentPredictor()
    result = predictor.predict("আমি আজকে অনেক ভালো আছি!")
    # {'text': '...', 'predicted_label': 1, 'predicted_name': 'Positive',
    #  'confidence': 0.923, 'probabilities': {'Neutral': 0.031, 'Positive': 0.923, 'Negative': 0.046}}

    # Batch
    results = predictor.predict_batch(["text1", "text2"])

    # CLI
    python src/inference/predict.py "আমি আজকে অনেক ভালো আছি!"
    python src/inference/predict.py --file texts.txt
    python src/inference/predict.py --interactive
"""

import os
import sys
import json
import argparse
import logging
from typing import Dict, List, Optional, Union

import torch
import torch.nn.functional as F

# ── Project imports ────────────────────────────────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
sys.path.insert(0, PROJECT_ROOT)

from src.data.loader        import LABEL_MAP, NUM_LABELS
from src.preprocessing.clean import clean_text
from src.model.build         import load_model_from_checkpoint
from src.tokenization.tokenizer import load_tokenizer, MAX_SEQ_LENGTH
from src.utils.common        import get_logger, load_config, get_device

logger = get_logger(__name__)

# ── Label names in label-integer order ────────────────────────────────────────
LABEL_NAMES = [LABEL_MAP[i] for i in range(NUM_LABELS)]  # ["Neutral","Positive","Negative"]


# ══════════════════════════════════════════════════════════════════════════════
# Core predictor class
# ══════════════════════════════════════════════════════════════════════════════

class SentimentPredictor:
    """
    End-to-end Bangla sentiment predictor.

    Wraps the full inference pipeline:
        raw text → clean → tokenize → model → probabilities → label

    Args:
        checkpoint_path : Path to fine-tuned model directory.
                          Defaults to models/best_model/ from config.
        device          : torch.device to run inference on.
                          Defaults to GPU if available, else CPU.
        max_seq_length  : Tokenizer truncation length (must match training value).
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: Optional[torch.device] = None,
        max_seq_length: int = MAX_SEQ_LENGTH,
    ):
        cfg = load_config()
        if checkpoint_path is None:
            checkpoint_path = os.path.join(
                PROJECT_ROOT, cfg["paths"]["models_dir"], "best_model"
            )

        self.device         = device or get_device()
        self.max_seq_length = max_seq_length
        self.label_map      = LABEL_MAP

        logger.info("Loading tokenizer from %s ...", checkpoint_path)
        self.tokenizer = load_tokenizer(checkpoint_path)

        logger.info("Loading model from %s ...", checkpoint_path)
        self.model = load_model_from_checkpoint(checkpoint_path)
        self.model.to(self.device)
        self.model.eval()

        logger.info(
            "SentimentPredictor ready | device=%s | max_seq_length=%d",
            self.device, self.max_seq_length,
        )

    # ── Single text prediction ────────────────────────────────────────────────

    def predict(self, text: str) -> Dict:
        """
        Predict sentiment for a single raw Bangla text string.

        Args:
            text : Raw input text (any encoding; Bangla or mixed).

        Returns:
            dict with keys:
                text             : original input
                cleaned_text     : text after preprocessing
                predicted_label  : integer label (0 / 1 / 2)
                predicted_name   : label name ('Neutral' / 'Positive' / 'Negative')
                confidence       : float probability of the predicted class
                probabilities    : dict mapping each label name to its probability
        """
        results = self.predict_batch([text])
        return results[0]

    # ── Batch prediction ──────────────────────────────────────────────────────

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """
        Predict sentiment for a list of raw Bangla text strings.

        Processes the full batch in a single forward pass (efficient for
        small-to-medium batches). For very large lists, call in chunks.

        Args:
            texts : List of raw input strings.

        Returns:
            List of dicts (same schema as predict()).
        """
        if not texts:
            return []

        # Step 1 — Preprocess (same pipeline as training)
        cleaned = [clean_text(t) for t in texts]

        # Step 2 — Tokenize
        encodings = self.tokenizer(
            cleaned,
            max_length=self.max_seq_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        encodings = {k: v.to(self.device) for k, v in encodings.items()}

        # Step 3 — Forward pass
        with torch.no_grad():
            outputs = self.model(**encodings)

        # Step 4 — Probabilities and labels
        probs      = F.softmax(outputs.logits, dim=-1).cpu()   # (batch, 3)
        pred_ids   = probs.argmax(dim=-1).tolist()
        probs_list = probs.tolist()

        results = []
        for i, (orig, clean, pred_id, prob_row) in enumerate(
            zip(texts, cleaned, pred_ids, probs_list)
        ):
            results.append({
                "text":            orig,
                "cleaned_text":    clean,
                "predicted_label": int(pred_id),
                "predicted_name":  LABEL_MAP[pred_id],
                "confidence":      round(float(prob_row[pred_id]), 4),
                "probabilities": {
                    LABEL_MAP[j]: round(float(p), 4)
                    for j, p in enumerate(prob_row)
                },
            })

        return results

    # ── Chunked batch (for large lists) ───────────────────────────────────────

    def predict_large_batch(
        self, texts: List[str], chunk_size: int = 64
    ) -> List[Dict]:
        """Process a large list of texts in chunks to avoid OOM."""
        all_results = []
        for start in range(0, len(texts), chunk_size):
            chunk = texts[start : start + chunk_size]
            all_results.extend(self.predict_batch(chunk))
        return all_results


# ══════════════════════════════════════════════════════════════════════════════
# Pretty printing helpers
# ══════════════════════════════════════════════════════════════════════════════

_EMOJI = {"Neutral": "😐", "Positive": "😊", "Negative": "😠"}
_BAR_WIDTH = 20


def _prob_bar(prob: float) -> str:
    filled = int(round(prob * _BAR_WIDTH))
    return "█" * filled + "░" * (_BAR_WIDTH - filled)


def print_result(result: Dict) -> None:
    """Pretty-print a single prediction result."""
    name  = result["predicted_name"]
    emoji = _EMOJI.get(name, "")
    print(f"\n  Input   : {result['text'][:100]}")
    if result["cleaned_text"] != result["text"]:
        print(f"  Cleaned : {result['cleaned_text'][:100]}")
    print(f"  Result  : {emoji}  {name}  (confidence: {result['confidence']*100:.1f}%)")
    print("  Probabilities:")
    for label, prob in result["probabilities"].items():
        bar = _prob_bar(prob)
        print(f"    {label:<10} {bar} {prob*100:5.1f}%")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Bangla sentiment inference — BanglaBERT fine-tuned on SentNoB."
    )
    p.add_argument(
        "text", nargs="?", default=None,
        help="Raw Bangla text to classify (positional argument).",
    )
    p.add_argument(
        "--file", "-f", default=None,
        help="Path to a .txt file with one text per line (batch mode).",
    )
    p.add_argument(
        "--interactive", "-i", action="store_true",
        help="Launch an interactive REPL for repeated queries.",
    )
    p.add_argument(
        "--checkpoint", default=None,
        help="Override path to model checkpoint directory.",
    )
    p.add_argument(
        "--output-json", default=None,
        help="Save predictions as JSON to this file path.",
    )
    return p


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = _build_parser().parse_args()

    predictor = SentimentPredictor(checkpoint_path=args.checkpoint)

    # ── Single text (positional) ───────────────────────────────────────────────
    if args.text and not args.file and not args.interactive:
        result = predictor.predict(args.text)
        print_result(result)
        if args.output_json:
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
        return

    # ── Batch from file ────────────────────────────────────────────────────────
    if args.file:
        if not os.path.isfile(args.file):
            print(f"Error: file not found — {args.file}")
            sys.exit(1)
        with open(args.file, encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]
        print(f"Running batch inference on {len(texts)} texts ...")
        results = predictor.predict_large_batch(texts)
        for r in results:
            print_result(r)
        if args.output_json:
            with open(args.output_json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"\nPredictions saved → {args.output_json}")
        return

    # ── Interactive REPL ───────────────────────────────────────────────────────
    if args.interactive or args.text is None:
        print("\nBanglaBERT Sentiment Predictor — Interactive Mode")
        print("Type Bangla text and press Enter. Type 'quit' or 'exit' to stop.\n")
        while True:
            try:
                user_input = input(">>> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break
            if user_input.lower() in ("quit", "exit", "q"):
                print("Goodbye.")
                break
            if not user_input:
                continue
            result = predictor.predict(user_input)
            print_result(result)
            print()


if __name__ == "__main__":
    main()
