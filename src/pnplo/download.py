"""Download the PnPLO dataset from Kaggle into a local folder (needs a Kaggle API token).

The images are not redistributed with this repository."""

from __future__ import annotations

import sys
from pathlib import Path

DATASET = "karthika95/pedestrian-detection"


def download(dest: Path) -> None:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        sys.exit("Install the download extra first:  uv sync --extra download")
    api = KaggleApi()
    api.authenticate()
    dest.mkdir(parents=True, exist_ok=True)
    api.dataset_download_files(DATASET, path=str(dest), unzip=True, quiet=False)
    for split in ("Train", "Val", "Test"):
        if not any((dest / split).glob("**/Annotations/*.xml")):
            sys.exit(f"Expected {dest / split}/.../Annotations after download")
    print(f"Dataset ready in {dest.resolve()}")
