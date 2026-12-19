"""Download the UCI Statlog (German Credit Data) dataset.

The raw data is intentionally not committed to this repository
(see .gitignore). Running this script fetches the official zip
archive from the UCI Machine Learning Repository and extracts
``german.data`` into ``data/raw/``.

Source: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
Donated 1994; original source Prof. Dr. Hans Hofmann, University of Hamburg.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/144/"
    "statlog+german+credit+data.zip"
)
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
RAW_FILE = RAW_DIR / "german.data"


def download_data(force: bool = False) -> Path:
    """Download and extract ``german.data`` if it is not already present."""
    if RAW_FILE.exists() and not force:
        print(f"Data already present: {RAW_FILE}")
        return RAW_FILE

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {DATA_URL} ...")
    request = urllib.request.Request(
        DATA_URL, headers={"User-Agent": "credit-risk-modelling/1.0"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        if "german.data" not in names:
            raise RuntimeError(f"german.data not found in archive; got {names}")
        RAW_FILE.write_bytes(archive.read("german.data"))

    n_lines = sum(1 for _ in RAW_FILE.open(encoding="utf-8"))
    print(f"Saved {RAW_FILE} ({n_lines} rows)")
    return RAW_FILE


if __name__ == "__main__":
    download_data()
