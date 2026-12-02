#!/usr/bin/env python3
"""Build the 50 clean + 50 perturbed gold set and report checker F1."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poem.constants import GOLD_SET, LEXICON  # noqa: E402
from poem.data_pipeline import load_all, load_split  # noqa: E402
from poem.evaluate import evaluate_gold_set, write_results  # noqa: E402
from poem.lexicon import RhymeLexicon, build_lexicon, write_artifacts  # noqa: E402
from poem.perturbation import build_gold_set, write_gold_set  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20241202)
    ap.add_argument("--split", choices=["all", "train", "val", "test"], default="test",
                    help="poem pool for the clean half (default: held-out test)")
    ap.add_argument("--no-thong", action="store_true")
    args = ap.parse_args()

    lex_path = Path(LEXICON) / "lexicon.json"
    if lex_path.exists():
        lex = RhymeLexicon.load(lex_path)
    else:
        poems = load_all()
        if not poems:
            raise SystemExit("No cleaned data. Run scripts/prepare_data.py first.")
        lex = build_lexicon(poems, allow_thong=not args.no_thong)
        write_artifacts(lex)

    if args.split == "all":
        poems = load_all()
    else:
        poems = []
        for genre in ("that_ngon_tu_tuyet", "that_ngon_bat_cu"):
            poems.extend(load_split(genre, args.split))

    clean, perturb, stats = build_gold_set(
        poems, lex, n=args.n, seed=args.seed, allow_thong=not args.no_thong
    )
    paths = write_gold_set(clean, perturb)
    metrics = evaluate_gold_set(clean, perturb, allow_thong=not args.no_thong)
    write_results(Path(GOLD_SET) / "metrics.json", metrics)
    print(json.dumps(
        {"stats": stats, "paths": paths,
         "poem_level": metrics["poem_level"],
         "error_level": metrics["error_level"]},
        ensure_ascii=False, indent=2,
    ))


if __name__ == "__main__":
    main()
