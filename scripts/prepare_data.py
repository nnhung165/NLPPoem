#!/usr/bin/env python3
"""Download the corpus (optional) and build the cleaned Đường luật splits."""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poem.constants import RAW_CSV  # noqa: E402
from poem.data_pipeline import build_dataset  # noqa: E402

DATASET_URL = (
    "https://huggingface.co/datasets/phamson02/vietnamese-poetry-corpus/"
    "resolve/main/poems_dataset.csv"
)


def download(url: str = DATASET_URL, dest: Path = RAW_CSV) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url}\n        -> {dest}")

    def hook(count: int, block_size: int, total: int) -> None:
        if total > 0:
            pct = min(100, 100 * count * block_size / total)
            print(f"\r  {pct:5.1f}%", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=hook)
    print()
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=RAW_CSV)
    ap.add_argument("--download", action="store_true", help="download the CSV if missing")
    ap.add_argument("--force-download", action="store_true")
    ap.add_argument("--seed", type=int, default=20241202)
    args = ap.parse_args()

    if args.download or args.force_download:
        if args.force_download or not Path(args.csv).exists():
            download(dest=args.csv)

    stats = build_dataset(csv_path=args.csv, seed=args.seed)
    import json

    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
