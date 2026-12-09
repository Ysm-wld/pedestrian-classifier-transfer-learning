"""Download the dataset from Kaggle into ./data (needs a Kaggle API token; see README).

The images are not redistributed with this repository."""

from __future__ import annotations

import sys
from pathlib import Path

DATASET = "karthika95/pedestrian-detection"


def main(dest: str = "data") -> None:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        sys.exit("Install the download extra first:  uv sync --extra download")
    api = KaggleApi()
    api.authenticate()
    out = Path(dest)
    out.mkdir(exist_ok=True)
    api.dataset_download_files(DATASET, path=str(out), unzip=True, quiet=False)
    for split in ("Train", "Val", "Test"):
        if not any((out / split).glob("**/Annotations/*.xml")):
            sys.exit(f"Expected {out / split}/.../Annotations after download")
    print(f"Dataset ready in {out.resolve()}")


if __name__ == "__main__":
    main(*sys.argv[1:])
