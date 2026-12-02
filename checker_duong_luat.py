#!/usr/bin/env python3
"""Khối 4b CLI — check a Vietnamese Thất ngôn poem against Đường luật.

Examples
--------
    python checker_duong_luat.py --file bai_tho.txt --genre tu_tuyet --grid
    echo "..." | python checker_duong_luat.py --stdin --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poem.checker import check_poem, format_tone_grid  # noqa: E402
from poem.constants import BAT_CU, GENRE_LABEL, TU_TUYET  # noqa: E402
from poem.linguistics import split_syllables  # noqa: E402
from poem.schema import Poem  # noqa: E402

GENRE_MAP = {
    "tu_tuyet": TU_TUYET, "tứ tuyệt": TU_TUYET, "that_ngon_tu_tuyet": TU_TUYET,
    "bat_cu": BAT_CU, "bát cú": BAT_CU, "that_ngon_bat_cu": BAT_CU,
    "auto": "",
}


def read_text(args) -> str:
    if args.file:
        return Path(args.file).read_text(encoding="utf-8")
    if args.text:
        return args.text
    return sys.stdin.read()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", help="poem text (use \\n between lines)")
    ap.add_argument("--file", type=Path, help="UTF-8 file with one line per câu")
    ap.add_argument("--stdin", action="store_true", help="read from stdin")
    ap.add_argument("--genre", default="auto", choices=sorted(GENRE_MAP))
    ap.add_argument("--no-thong", action="store_true", help="disable vần thông")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--grid", action="store_true", help="show actual/expected tone grid")
    args = ap.parse_args()

    text = read_text(args)
    genre = GENRE_MAP[args.genre]
    result = check_poem(text, genre=genre, allow_thong=not args.no_thong)

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        lines = []
        for raw in text.replace("\r", "").split("\n"):
            syl = split_syllables(raw)
            if syl:
                lines.append(syl)
        print(result.summary())
        if result.rhyme_class:
            print(f"vần chính: {result.rhyme_class} | luật: {result.luat} | "
                  f"câu 1 gieo vần: {result.line1_rhymes}")
        if args.grid:
            print()
            print(format_tone_grid(lines, result))
    raise SystemExit(0 if result.passed else 1)


if __name__ == "__main__":
    main()
