"""
src/utils/common.py
-------------------
Shared helpers used across all pipeline stages:
  - Seed setting (reproducibility)
  - Logging configuration
  - Config loading
  - Path management
  - Device detection

Usage:
    from src.utils.common import set_seed, get_device, load_config, get_logger
"""

import os
import random
import logging
import yaml
from typing import Any, Dict

# ── Paths ──────────────────────────────────────────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
CONFIG_PATH  = os.path.join(PROJECT_ROOT, "configs", "config.yaml")


# ── Logging ───────────────────────────────────────────────────────────────────

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a consistently formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                              datefmt="%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


_logger = get_logger(__name__)


# ── Config ────────────────────────────────────────────────────────────────────

def load_config(path: str = CONFIG_PATH) -> Dict[str, Any]:
    """Load and return the project config.yaml as a nested dict."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


# ── Reproducibility ───────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """
    Fix random seeds for Python, NumPy, and PyTorch (CPU + GPU).
    Call this once at the start of every script that trains or evaluates a model.
    """
    random.seed(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # For deterministic behaviour (slight speed cost — enable only if needed)
        # torch.backends.cudnn.deterministic = True
        # torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    _logger.info("Random seed set to %d.", seed)


# ── Device detection ──────────────────────────────────────────────────────────

def get_device():
    """
    Return the best available torch device: cuda > cpu.
    Logs which device is being used.
    """
    try:
        import torch
        if torch.cuda.is_available():
            device = torch.device("cuda")
            _logger.info("Using GPU: %s", torch.cuda.get_device_name(0))
        else:
            device = torch.device("cpu")
            _logger.info("GPU not available — using CPU.")
        return device
    except ImportError:
        _logger.warning("PyTorch not installed — cannot determine device.")
        return None


# ── Path helpers ──────────────────────────────────────────────────────────────

def get_raw_dir(cfg: Dict = None) -> str:
    """Return the absolute path to data/raw/."""
    if cfg is None:
        cfg = load_config()
    return os.path.join(PROJECT_ROOT, cfg["paths"]["raw_dir"])


def get_processed_dir(cfg: Dict = None) -> str:
    """Return the absolute path to data/processed/."""
    if cfg is None:
        cfg = load_config()
    return os.path.join(PROJECT_ROOT, cfg["paths"]["processed_dir"])


def get_models_dir(cfg: Dict = None) -> str:
    """Return the absolute path to models/."""
    if cfg is None:
        cfg = load_config()
    return os.path.join(PROJECT_ROOT, cfg["paths"]["models_dir"])


def get_results_dir(cfg: Dict = None) -> str:
    """Return the absolute path to results/."""
    if cfg is None:
        cfg = load_config()
    return os.path.join(PROJECT_ROOT, cfg["paths"]["results_dir"])


# ── Quick sanity-check ────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cfg = load_config()
    print("Config loaded OK.")
    print(f"  Project root : {PROJECT_ROOT}")
    print(f"  Model        : {cfg['model']['pretrained_name']}")
    print(f"  Label map    : {cfg['dataset']['label_map']}")

    set_seed(cfg["training"]["seed"])
    device = get_device()
    print(f"  Device       : {device}")
