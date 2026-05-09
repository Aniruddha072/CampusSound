"""
Dataset Download Script
========================
Downloads UrbanSound8K and ESC-50 from Kaggle using the Kaggle API.
Credentials are loaded from .env (KAGGLE_USERNAME, KAGGLE_KEY).

Usage:
    python scripts/download_datasets.py --dataset urbansound8k --output data/raw/
    python scripts/download_datasets.py --dataset esc50 --output data/raw/
    python scripts/download_datasets.py --all
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import zipfile
from pathlib import Path

# Load .env so Kaggle credentials are available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

KAGGLE_DATASETS = {
    "urbansound8k": {
        "owner": "chrisfilo",
        "slug": "urbansound8k",
        "description": "UrbanSound8K — 8732 urban audio clips, 10 classes",
    },
    "esc50": {
        "owner": "mmoreaux",
        "slug": "environmental-sound-classification",
        "description": "ESC-50 — 2000 environmental sounds, 50 classes",
    },
}


def check_kaggle_credentials() -> bool:
    """Verify Kaggle API credentials are available."""
    username = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")
    if not username or not key:
        logger.error(
            "Kaggle credentials not found.\n"
            "  1. Copy .env.example → .env\n"
            "  2. Fill in KAGGLE_USERNAME and KAGGLE_KEY\n"
            "  OR place kaggle.json in ~/.kaggle/ (do NOT commit it)"
        )
        return False
    # Set env vars for kaggle CLI
    os.environ["KAGGLE_USERNAME"] = username
    os.environ["KAGGLE_KEY"] = key
    return True


def download_dataset(name: str, output_dir: Path) -> Path:
    """
    Download a dataset from Kaggle.

    Args:
        name: Dataset key ('urbansound8k' or 'esc50').
        output_dir: Directory to extract into.

    Returns:
        Path to extracted dataset directory.
    """
    if name not in KAGGLE_DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {list(KAGGLE_DATASETS)}")

    ds = KAGGLE_DATASETS[name]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading %s — %s", name, ds["description"])

    try:
        import kaggle  # type: ignore
    except ImportError:
        raise ImportError("Install kaggle: pip install kaggle")

    kaggle.api.dataset_download_files(
        f"{ds['owner']}/{ds['slug']}",
        path=str(output_dir),
        unzip=True,
        quiet=False,
    )
    logger.info("Downloaded and extracted → %s", output_dir)
    return output_dir


def main():
    parser = argparse.ArgumentParser(
        description="Download audio datasets from Kaggle",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        choices=list(KAGGLE_DATASETS.keys()),
        help="Dataset to download",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all datasets",
    )
    parser.add_argument(
        "--output",
        default="data/raw",
        help="Output directory (default: data/raw)",
    )
    args = parser.parse_args()

    if not args.dataset and not args.all:
        parser.print_help()
        sys.exit(1)

    if not check_kaggle_credentials():
        sys.exit(1)

    output_dir = Path(args.output)
    datasets = list(KAGGLE_DATASETS.keys()) if args.all else [args.dataset]

    for ds_name in datasets:
        try:
            download_dataset(ds_name, output_dir / ds_name)
        except Exception as exc:
            logger.error("Failed to download %s: %s", ds_name, exc)
            sys.exit(1)

    logger.info("All downloads complete.")


if __name__ == "__main__":
    main()
