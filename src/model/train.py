"""
src/model/train.py
------------------
Fine-tuning BanglaBERT on the preprocessed SentNoB dataset.

Training strategy (from plan.md Section 10):
  - Optimizer    : AdamW (HuggingFace Trainer default)
  - Scheduler    : Linear warmup (10% of steps) → linear decay
  - Epochs       : 5
  - Batch size   : 16 (fits RTX 4060 8 GB VRAM with fp16)
  - LR           : 2e-5 (standard for BERT fine-tuning)
  - fp16         : True (GPU mixed-precision — ~2× speedup)
  - Seed         : 42
  - Best model   : tracked by macro-F1 on validation set
  - Early stop   : 3 epochs patience

Usage:
    python src/model/train.py
    python src/model/train.py --epochs 3 --batch-size 8 --lr 3e-5

Outputs:
    models/best_model/   ← best checkpoint by val macro-F1
    results/training_log.json
"""

import os
import sys
import json
import argparse
import logging
from typing import Dict

import numpy as np

# ── Project imports ────────────────────────────────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
sys.path.insert(0, PROJECT_ROOT)

from src.data.loader        import NUM_LABELS
from src.model.build        import load_model
from src.tokenization.tokenizer import load_tokenizer, tokenize_dataset
from src.utils.common       import get_logger, load_config, set_seed, get_device

logger = get_logger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Metric computation
# ══════════════════════════════════════════════════════════════════════════════

def build_compute_metrics():
    """
    Return a compute_metrics function compatible with the HuggingFace Trainer.
    Computes accuracy, macro-F1, and weighted-F1.
    The Trainer selects the best checkpoint based on eval_macro_f1.
    """
    import evaluate as hf_evaluate
    accuracy_metric  = hf_evaluate.load("accuracy")
    f1_metric        = hf_evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions    = np.argmax(logits, axis=-1)

        acc        = accuracy_metric.compute(predictions=predictions, references=labels)
        macro_f1   = f1_metric.compute(predictions=predictions, references=labels,
                                       average="macro")
        weighted_f1 = f1_metric.compute(predictions=predictions, references=labels,
                                        average="weighted")
        return {
            "accuracy":    acc["accuracy"],
            "macro_f1":    macro_f1["f1"],
            "weighted_f1": weighted_f1["f1"],
        }

    return compute_metrics


# ══════════════════════════════════════════════════════════════════════════════
# Training entry point
# ══════════════════════════════════════════════════════════════════════════════

def train(
    num_epochs:  int   = 5,
    batch_size:  int   = 16,
    lr:          float = 2e-5,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
    seed:        int   = 42,
    fp16:        bool  = True,
    output_dir:  str   = None,
    results_dir: str   = None,
) -> None:
    """
    Run the full fine-tuning loop.

    Args:
        num_epochs   : Number of training epochs.
        batch_size   : Per-device train and eval batch size.
        lr           : Peak learning rate.
        warmup_ratio : Fraction of total steps used for LR warm-up.
        weight_decay : L2 regularisation coefficient.
        seed         : Random seed for reproducibility.
        fp16         : Enable mixed-precision training (GPU required).
        output_dir   : Where to save the best model (default: models/best_model/).
        results_dir  : Where to save training logs (default: results/).
    """
    from transformers import TrainingArguments, Trainer, EarlyStoppingCallback

    cfg = load_config()
    if output_dir is None:
        output_dir = os.path.join(PROJECT_ROOT, cfg["paths"]["models_dir"], "best_model")
    if results_dir is None:
        results_dir = os.path.join(PROJECT_ROOT, cfg["paths"]["results_dir"])

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # ── Setup ──────────────────────────────────────────────────────────────────
    set_seed(seed)
    device    = get_device()
    tokenizer = load_tokenizer()
    model     = load_model()
    model.to(device)

    # ── Data ───────────────────────────────────────────────────────────────────
    logger.info("Preparing tokenized datasets ...")
    dataset_dict = tokenize_dataset(tokenizer)
    train_ds = dataset_dict["train"]
    val_ds   = dataset_dict["val"]

    # ── Detect fp16 availability ────────────────────────────────────────────────
    import torch
    use_fp16 = fp16 and torch.cuda.is_available()
    if fp16 and not torch.cuda.is_available():
        logger.warning("fp16=True but no GPU detected — disabling fp16.")

    # ── TrainingArguments ──────────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=os.path.join(PROJECT_ROOT, cfg["paths"]["models_dir"], "checkpoints"),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        fp16=use_fp16,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1",
        greater_is_better=True,
        logging_dir=os.path.join(results_dir, "logs"),
        logging_steps=50,
        report_to="none",        # disable W&B / MLflow — keep it simple
        seed=seed,
        dataloader_num_workers=0,   # Windows: keep at 0 to avoid multiprocessing issues
    )

    # ── Trainer ────────────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=build_compute_metrics(),
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=3),
        ],
    )

    # ── Train ──────────────────────────────────────────────────────────────────
    logger.info(
        "Starting training | epochs=%d | batch=%d | lr=%s | fp16=%s | device=%s",
        num_epochs, batch_size, lr, use_fp16, device,
    )
    train_result = trainer.train()

    # ── Save best model ────────────────────────────────────────────────────────
    logger.info("Saving best model to %s ...", output_dir)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # ── Save training log ──────────────────────────────────────────────────────
    log_path = os.path.join(results_dir, "training_log.json")
    log_data = {
        "train_runtime_seconds": train_result.metrics.get("train_runtime"),
        "train_samples_per_second": train_result.metrics.get("train_samples_per_second"),
        "train_loss": train_result.metrics.get("train_loss"),
        "epoch_logs": trainer.state.log_history,
        "hyperparameters": {
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "lr": lr,
            "warmup_ratio": warmup_ratio,
            "weight_decay": weight_decay,
            "fp16": use_fp16,
            "seed": seed,
            "max_seq_length": 128,
            "model": "csebuetnlp/banglabert",
        },
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=2, ensure_ascii=False)
    logger.info("Training log saved → %s", log_path)

    # ── Final validation metrics ───────────────────────────────────────────────
    val_metrics = trainer.evaluate(eval_dataset=val_ds)
    logger.info("Final val metrics: %s", val_metrics)

    print("\n" + "=" * 64)
    print("  TRAINING COMPLETE")
    print("=" * 64)
    print(f"  Best model saved to : {output_dir}")
    print(f"  Training log        : {log_path}")
    print(f"  Val accuracy        : {val_metrics.get('eval_accuracy', 'N/A'):.4f}")
    print(f"  Val macro-F1        : {val_metrics.get('eval_macro_f1', 'N/A'):.4f}")
    print(f"  Val weighted-F1     : {val_metrics.get('eval_weighted_f1', 'N/A'):.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune BanglaBERT on SentNoB.")
    p.add_argument("--epochs",       type=int,   default=5,    help="Number of training epochs (default: 5)")
    p.add_argument("--batch-size",   type=int,   default=16,   help="Per-device batch size (default: 16)")
    p.add_argument("--lr",           type=float, default=2e-5, help="Learning rate (default: 2e-5)")
    p.add_argument("--warmup-ratio", type=float, default=0.1,  help="Warm-up fraction of total steps (default: 0.1)")
    p.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay (default: 0.01)")
    p.add_argument("--no-fp16",      action="store_true",       help="Disable mixed-precision training")
    p.add_argument("--seed",         type=int,   default=42,   help="Random seed (default: 42)")
    p.add_argument("--output-dir",   type=str,   default=None, help="Override model output directory")
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    train(
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        seed=args.seed,
        fp16=not args.no_fp16,
        output_dir=args.output_dir,
    )
