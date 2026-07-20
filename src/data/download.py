"""
src/data/download.py
--------------------
Scripted, repeatable download of the SentNoB dataset from Kaggle.

Usage (from project root, with banglasent env active):
    python src/data/download.py

Prerequisites:
    1. Install the kaggle CLI:  pip install kaggle
    2. Place your Kaggle API credentials at:
           Windows : C:\\Users\\<you>\\.kaggle\\kaggle.json
           Linux   : ~/.kaggle/kaggle.json
       To get credentials: https://www.kaggle.com/settings → "Create New Token"

The script downloads to data/raw/ and leaves files untouched.
All preprocessing happens later, in src/preprocessing/clean.py.
"""

import os
import sys
import zipfile
import argparse
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")

# ── Dataset identifier on Kaggle ───────────────────────────────────────────────
# Source: https://www.kaggle.com/datasets/crypticwizard/sentnob
KAGGLE_DATASET = "crypticwizard/sentnob"

# ── Expected files after download ──────────────────────────────────────────────
EXPECTED_FILES = ["Train.csv", "Val.csv", "Test.csv"]


def check_already_downloaded(raw_dir: str) -> bool:
    """Return True if all expected files already exist in raw_dir."""
    present = [f for f in EXPECTED_FILES if os.path.isfile(os.path.join(raw_dir, f))]
    if len(present) == len(EXPECTED_FILES):
        logger.info("All dataset files already present in %s — skipping download.", raw_dir)
        return True
    missing = set(EXPECTED_FILES) - set(present)
    logger.info("Missing files: %s — proceeding with download.", missing)
    return False


def download_sentnob(raw_dir: str, force: bool = False) -> None:
    """
    Download the SentNoB dataset from Kaggle into raw_dir.

    Args:
        raw_dir : Destination directory (data/raw/).
        force   : If True, re-download even if files already exist.
    """
    if not force and check_already_downloaded(raw_dir):
        return

    try:
        from kaggle.api.kaggle_api_extended import KaggleApiClient
        api = KaggleApiClient()
        api.authenticate()
    except ImportError:
        logger.error("kaggle package not installed. Run: pip install kaggle")
        sys.exit(1)
    except OSError as exc:
        logger.error(
            "Kaggle credentials not found.\n"
            "  1. Go to https://www.kaggle.com/settings and click 'Create New Token'.\n"
            "  2. Save the downloaded kaggle.json to: %s\n"
            "  Error: %s",
            os.path.join(os.path.expanduser("~"), ".kaggle", "kaggle.json"),
            exc,
        )
        sys.exit(1)

    os.makedirs(raw_dir, exist_ok=True)
    logger.info("Downloading dataset '%s' to %s ...", KAGGLE_DATASET, raw_dir)

    try:
        api.dataset_download_files(KAGGLE_DATASET, path=raw_dir, unzip=False, quiet=False)
    except Exception as exc:
        logger.error("Download failed: %s", exc)
        sys.exit(1)

    # Unzip any .zip files that were downloaded
    for fname in os.listdir(raw_dir):
        if fname.endswith(".zip"):
            zip_path = os.path.join(raw_dir, fname)
            logger.info("Extracting %s ...", zip_path)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(raw_dir)
            os.remove(zip_path)
            logger.info("Removed archive: %s", zip_path)

    # Verify
    missing = [f for f in EXPECTED_FILES if not os.path.isfile(os.path.join(raw_dir, f))]
    if missing:
        logger.warning(
            "Download completed but these expected files are still missing: %s\n"
            "Check the Kaggle dataset page for the correct filenames.",
            missing,
        )
    else:
        logger.info("All expected files present: %s", EXPECTED_FILES)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the SentNoB dataset from Kaggle into data/raw/."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if files already exist in data/raw/.",
    )
    parser.add_argument(
        "--raw-dir",
        default=RAW_DIR,
        help=f"Destination directory (default: {RAW_DIR})",
    )
    args = parser.parse_args()

    logger.info("Project root : %s", PROJECT_ROOT)
    logger.info("Raw data dir : %s", args.raw_dir)
    download_sentnob(raw_dir=args.raw_dir, force=args.force)


if __name__ == "__main__":
    main()
