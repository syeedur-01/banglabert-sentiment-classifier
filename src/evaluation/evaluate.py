"""
src/evaluation/evaluate.py
--------------------------
Evaluate the fine-tuned BanglaBERT checkpoint on the held-out test set.

Computes every metric from plan.md Section 11:
  - Accuracy
  - Precision / Recall / F1 per class
  - Macro F1 (primary metric)
  - Weighted F1
  - Confusion matrix (saved as PNG)
  - Full classification report

Usage:
    python src/evaluation/evaluate.py
    python src/evaluation/evaluate.py --checkpoint models/best_model
"""

import os
import sys
import json
import argparse
import logging

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Project imports ────────────────────────────────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
sys.path.insert(0, PROJECT_ROOT)

from src.data.loader        import LABEL_MAP, NUM_LABELS, TEXT_COL, LABEL_COL
from src.model.build        import load_model_from_checkpoint
from src.tokenization.tokenizer import load_tokenizer, tokenize_dataset
from src.utils.common       import get_logger, load_config, set_seed, get_device

logger = get_logger(__name__)

LABEL_NAMES = [LABEL_MAP[i] for i in range(NUM_LABELS)]   # ["Neutral","Positive","Negative"]


# ══════════════════════════════════════════════════════════════════════════════
# Core evaluation
# ══════════════════════════════════════════════════════════════════════════════

def predict_all(model, dataset, device, batch_size: int = 32):
    """
    Run the model on every example in dataset and return
    (all_predictions, all_labels) as numpy arrays.
    """
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_preds, all_labels = [], []

    model.eval()
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").to(device)
            batch  = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds   = outputs.logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return np.array(all_preds), np.array(all_labels)


def compute_all_metrics(predictions: np.ndarray, labels: np.ndarray) -> dict:
    """
    Compute the full metric suite from plan.md Section 11.
    Returns a dict containing all scalar metrics and per-class breakdowns.
    """
    from sklearn.metrics import (
        accuracy_score, classification_report,
        confusion_matrix, f1_score, precision_score, recall_score,
    )

    acc          = accuracy_score(labels, predictions)
    macro_f1     = f1_score(labels, predictions, average="macro")
    weighted_f1  = f1_score(labels, predictions, average="weighted")
    prec_per     = precision_score(labels, predictions, average=None)
    rec_per      = recall_score(labels, predictions, average=None)
    f1_per       = f1_score(labels, predictions, average=None)
    cm           = confusion_matrix(labels, predictions)
    report       = classification_report(
        labels, predictions,
        target_names=LABEL_NAMES,
        digits=4,
    )

    return {
        "accuracy":         float(acc),
        "macro_f1":         float(macro_f1),
        "weighted_f1":      float(weighted_f1),
        "precision_per_class": {LABEL_MAP[i]: float(prec_per[i]) for i in range(NUM_LABELS)},
        "recall_per_class":    {LABEL_MAP[i]: float(rec_per[i])  for i in range(NUM_LABELS)},
        "f1_per_class":        {LABEL_MAP[i]: float(f1_per[i])   for i in range(NUM_LABELS)},
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Confusion matrix plot
# ══════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(cm: list, save_path: str) -> None:
    """Save a labelled confusion matrix as a PNG."""
    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(NUM_LABELS))
    ax.set_yticks(range(NUM_LABELS))
    ax.set_xticklabels(LABEL_NAMES)
    ax.set_yticklabels(LABEL_NAMES)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    thresh = cm_arr.max() / 2
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(j, i, str(cm_arr[i, j]),
                    ha="center", va="center",
                    color="white" if cm_arr[i, j] > thresh else "black")

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix — Test Set")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Confusion matrix saved → %s", save_path)


# ══════════════════════════════════════════════════════════════════════════════
# Full evaluation pipeline
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(checkpoint_path: str = None, results_dir: str = None, batch_size: int = 32) -> dict:
    """
    Load the best checkpoint, run on the test split, compute all metrics,
    save confusion matrix and JSON results.

    Args:
        checkpoint_path : Path to fine-tuned model directory.
        results_dir     : Where to save outputs.
        batch_size      : Inference batch size.

    Returns:
        dict of all computed metrics.
    """
    cfg = load_config()
    if checkpoint_path is None:
        checkpoint_path = os.path.join(PROJECT_ROOT, cfg["paths"]["models_dir"], "best_model")
    if results_dir is None:
        results_dir = os.path.join(PROJECT_ROOT, cfg["paths"]["results_dir"])
    os.makedirs(results_dir, exist_ok=True)

    set_seed(42)
    device    = get_device()
    tokenizer = load_tokenizer(checkpoint_path)  # use checkpoint's tokenizer
    model     = load_model_from_checkpoint(checkpoint_path)
    model.to(device)

    logger.info("Tokenizing test split ...")
    dataset_dict = tokenize_dataset(tokenizer)
    test_dataset = dataset_dict["test"]

    logger.info("Running inference on test set (%d samples) ...", len(test_dataset))
    predictions, labels = predict_all(model, test_dataset, device, batch_size)

    logger.info("Computing metrics ...")
    metrics = compute_all_metrics(predictions, labels)

    # ── Save results JSON ──────────────────────────────────────────────────────
    results_path = os.path.join(results_dir, "test_metrics.json")
    save_metrics = {k: v for k, v in metrics.items() if k != "classification_report"}
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(save_metrics, f, indent=2)
    logger.info("Test metrics saved → %s", results_path)

    # ── Save confusion matrix ──────────────────────────────────────────────────
    cm_path = os.path.join(results_dir, "confusion_matrix.png")
    plot_confusion_matrix(metrics["confusion_matrix"], cm_path)

    # ── Save classification report as text ────────────────────────────────────
    report_path = os.path.join(results_dir, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("SentNoB-BanglaBERT — Test Set Evaluation\n")
        f.write("=" * 50 + "\n\n")
        f.write(metrics["classification_report"])
    logger.info("Classification report saved → %s", report_path)

    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# CLI / direct run
# ══════════════════════════════════════════════════════════════════════════════

def _print_results(metrics: dict) -> None:
    print("\n" + "=" * 64)
    print("  TEST SET EVALUATION RESULTS")
    print("=" * 64)
    print(f"  Accuracy     : {metrics['accuracy']:.4f}")
    print(f"  Macro F1     : {metrics['macro_f1']:.4f}   ← primary metric")
    print(f"  Weighted F1  : {metrics['weighted_f1']:.4f}")
    print()
    print("  Per-class breakdown:")
    print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("  " + "-" * 44)
    for label in LABEL_NAMES:
        p = metrics["precision_per_class"][label]
        r = metrics["recall_per_class"][label]
        f = metrics["f1_per_class"][label]
        print(f"  {label:<12} {p:>10.4f} {r:>10.4f} {f:>10.4f}")
    print()
    print("  Classification Report:")
    print(metrics["classification_report"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    p = argparse.ArgumentParser(description="Evaluate fine-tuned BanglaBERT on the test set.")
    p.add_argument("--checkpoint", default=None, help="Path to model checkpoint directory")
    p.add_argument("--batch-size", type=int, default=32, help="Inference batch size")
    args = p.parse_args()

    metrics = evaluate(checkpoint_path=args.checkpoint, batch_size=args.batch_size)
    _print_results(metrics)
