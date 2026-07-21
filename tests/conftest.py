"""
tests/conftest.py
-----------------
Shared pytest fixtures and configuration for the sentnob-banglabert test suite.
"""

import os
import sys
import pytest

# ── Ensure project root is importable from any test invocation directory ──────
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def project_root():
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def raw_dir(project_root):
    return os.path.join(project_root, "data", "raw")


@pytest.fixture(scope="session")
def processed_dir(project_root):
    return os.path.join(project_root, "data", "processed")


@pytest.fixture(scope="session")
def checkpoint_dir(project_root):
    return os.path.join(project_root, "models", "best_model")


@pytest.fixture(scope="session")
def all_splits(raw_dir):
    """Load all three raw splits once per test session."""
    from src.data.loader import load_all_splits
    return load_all_splits(raw_dir=raw_dir)


@pytest.fixture(scope="session")
def tokenizer(checkpoint_dir):
    """Load the BanglaBERT tokenizer once per test session."""
    from src.tokenization.tokenizer import load_tokenizer
    return load_tokenizer(checkpoint_dir)


@pytest.fixture(scope="session")
def predictor(checkpoint_dir):
    """
    Load the full SentimentPredictor once per test session.
    Marked slow — skipped unless --run-slow is passed.
    """
    from src.inference.predict import SentimentPredictor
    return SentimentPredictor(checkpoint_path=checkpoint_dir)


def pytest_addoption(parser):
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="Include slow tests that load the full model.",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (requires model load; use --run-slow)"
    )


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-slow"):
        skip_slow = pytest.mark.skip(reason="Pass --run-slow to run model-dependent tests.")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip_slow)
