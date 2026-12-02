#!/usr/bin/env python3
"""Build PhoGPT token <-> syllable mapping and the AC1 coverage report."""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poem.constants import RAW, TOKEN_MAPPING  # noqa: E402
from poem.data_pipeline import load_all  # noqa: E402
from poem.lexicon import RhymeLexicon  # noqa: E402
from poem.constants import LEXICON  # noqa: E402
from poem.token_mapping import (  # noqa: E402
    build_syllable_mapping,
    syllable_counts_from_poems,
    write_token_artifacts,
)

TOKENIZER_URL = (
    "https://huggingface.co/vinai/PhoGPT-4B-Chat/resolve/main/tokenizer.json"
)


def download_tokenizer(dest: Path = RAW / "phogpt_tokenizer.json") -> Path:
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[download] {TOKENIZER_URL} -> {dest}")
        urllib.request.urlretrieve(TOKENIZER_URL, dest)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", type=Path, default=RAW / "phogpt_tokenizer.json")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--model", default="vinai/PhoGPT-4B-Chat")
    args = ap.parse_args()

    if args.download or not Path(args.tokenizer).exists():
        download_tokenizer(args.tokenizer)

    lex_path = Path(LEXICON) / "lexicon.json"
    if lex_path.exists():
        lex = RhymeLexicon.load(lex_path)
        syllables = list(lex.syllables)
    else:
        poems = load_all()
        syllables = sorted({s.lower() for p in poems for line in p.lines for s in line})
    poems = load_all()
    counts = syllable_counts_from_poems(poems) if poems else None

    mapping = build_syllable_mapping(
        syllables,
        tokenizer_path=args.tokenizer,
        model_name=args.model,
        counts=counts,
    )
    paths = write_token_artifacts(mapping, args.tokenizer, TOKEN_MAPPING, args.model)
    print(json.dumps(
        {"coverage": mapping.coverage, "paths": paths,
         "n_syllables": len(mapping.sequences)},
        ensure_ascii=False, indent=2,
    ))


if __name__ == "__main__":
    main()
