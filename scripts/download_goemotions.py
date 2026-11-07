"""Download the official GoEmotions train/dev/test TSVs and label list.

Source: google-research/google-research, goemotions/data/
https://github.com/google-research/google-research/tree/master/goemotions

Usage:
    cd emotion-classifier-web-app
    python scripts/download_goemotions.py
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data"
FILES = ["train.tsv", "dev.tsv", "test.tsv", "emotions.txt"]

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "goemotions"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        url = f"{BASE}/{name}"
        dest = OUT_DIR / name
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    print("Done.")


if __name__ == "__main__":
    main()
