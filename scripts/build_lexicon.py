#!/usr/bin/env python3
"""Build tone/rhyme lexicons from the cleaned corpus (Khối 0)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poem.data_pipeline import load_all  # noqa: E402
from poem.lexicon import build_lexicon, write_artifacts  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-count", type=int, default=1)
    ap.add_argument("--no-thong", action="store_true", help="disable loose rhyme")
    args = ap.parse_args()

    poems = load_all()
    if not poems:
        raise SystemExit("No cleaned data. Run scripts/prepare_data.py first.")
    lex = build_lexicon(poems, allow_thong=not args.no_thong, min_count=args.min_count)
    paths = write_artifacts(lex)
    print(json.dumps(
        {"stats": lex.stats, "paths": paths}, ensure_ascii=False, indent=2
    ))


if __name__ == "__main__":
    main()
