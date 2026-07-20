"""
src/model/build.py
------------------
Load BanglaBERT from Hugging Face and attach a 3-class classification head.

Key design decisions:
  - Uses AutoModelForSequenceClassification, which automatically adds a
    randomly-initialized linear classification head on top of the pretrained
    BanglaBERT body. Only this head (plus fine-tuned BanglaBERT weights)
    is learned during training.
  - id2label / label2id are set on the model config so that
    model.config.id2label returns human-readable labels everywhere —
    including in inference output and HuggingFace model cards.
  - Label mapping must match the one in src/data/loader.py exactly.

Usage:
    from src.model.build import load_model, load_model_from_checkpoint

    model = load_model()                        # fresh pretrained + new head
    model = load_model_from_checkpoint(path)    # fine-tuned checkpoint
"""

import os
import sys
import logging

# ── Project imports ────────────────────────────────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
sys.path.insert(0, PROJECT_ROOT)

from src.data.loader  import LABEL_MAP, NUM_LABELS
from src.utils.common import get_logger, load_config

logger = get_logger(__name__)

MODEL_NAME = "csebuetnlp/banglabert"

# id2label / label2id — must mirror LABEL_MAP exactly
ID2LABEL = {int(k): v for k, v in LABEL_MAP.items()}   # {0:"Neutral", 1:"Positive", 2:"Negative"}
LABEL2ID = {v: int(k) for k, v in LABEL_MAP.items()}   # {"Neutral":0, "Positive":1, "Negative":2}


# ══════════════════════════════════════════════════════════════════════════════
# Model loading
# ══════════════════════════════════════════════════════════════════════════════

def load_model(model_name: str = MODEL_NAME):
    """
    Load BanglaBERT with a fresh 3-class sequence-classification head.

    The pretrained BanglaBERT body weights are loaded as-is; the new
    classification head is randomly initialized and will be learned during
    fine-tuning. You should see a warning like:
        "Some weights of BertForSequenceClassification were not initialized
         from the model checkpoint..."
    This is expected and correct behaviour.

    Args:
        model_name : HuggingFace model identifier or local path.

    Returns:
        transformers.BertForSequenceClassification (on CPU by default;
        call model.to(device) before training).
    """
    from transformers import AutoModelForSequenceClassification

    logger.info("Loading model: %s  (num_labels=%d)", model_name, NUM_LABELS)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    _log_model_info(model)
    return model


def load_model_from_checkpoint(checkpoint_path: str):
    """
    Load a fine-tuned model checkpoint saved by the Trainer.

    Args:
        checkpoint_path : Path to a directory produced by Trainer.save_model()
                          or a checkpoint directory (e.g. models/best_model/).

    Returns:
        transformers.BertForSequenceClassification with fine-tuned weights.
    """
    from transformers import AutoModelForSequenceClassification

    if not os.path.isdir(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint directory not found: {checkpoint_path}\n"
            "Run training first:  python src/model/train.py"
        )

    logger.info("Loading fine-tuned model from checkpoint: %s", checkpoint_path)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_path)
    _log_model_info(model)
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _log_model_info(model) -> None:
    """Log key model configuration details."""
    cfg = model.config
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Model ready: %s | labels=%s | total_params=%s | trainable=%s",
        cfg.model_type,
        cfg.id2label,
        f"{total_params:,}",
        f"{trainable_params:,}",
    )


def forward_pass_sanity_check(model, tokenizer) -> None:
    """
    Run a single forward pass with a dummy input to confirm the model
    produces the expected output shape (batch=1, num_labels=3).

    Raises AssertionError if shapes are wrong.
    """
    import torch
    from src.tokenization.tokenizer import encode_text

    logger.info("Running forward-pass sanity check ...")
    dummy_text = "এটি একটি পরীক্ষামূলক বাক্য।"
    enc    = encode_text(tokenizer, dummy_text)
    device = next(model.parameters()).device
    enc    = {k: v.to(device) for k, v in enc.items()}

    model.eval()
    with torch.no_grad():
        outputs = model(**enc)

    logits = outputs.logits
    assert logits.shape == (1, NUM_LABELS), (
        f"Unexpected logit shape: {logits.shape}  (expected (1, {NUM_LABELS}))"
    )
    logger.info(
        "Sanity check passed. Output logits shape: %s  values: %s",
        list(logits.shape),
        logits.squeeze().tolist(),
    )


# ══════════════════════════════════════════════════════════════════════════════
# Sanity-check (run directly)
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import torch
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    from src.tokenization.tokenizer import load_tokenizer
    from src.utils.common import get_device

    device    = get_device()
    tokenizer = load_tokenizer()
    model     = load_model()
    model.to(device)

    print("\n" + "=" * 64)
    print("  MODEL CONFIGURATION")
    print("=" * 64)
    print(f"  Model type   : {model.config.model_type}")
    print(f"  Num labels   : {model.config.num_labels}")
    print(f"  id2label     : {model.config.id2label}")
    print(f"  label2id     : {model.config.label2id}")
    print(f"  Hidden size  : {model.config.hidden_size}")
    print(f"  Num layers   : {model.config.num_hidden_layers}")
    print(f"  Num heads    : {model.config.num_attention_heads}")
    print(f"  Device       : {device}")

    forward_pass_sanity_check(model, tokenizer)
    print("\nAll checks passed. Model is ready for training.")
