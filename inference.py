#!/usr/bin/env python3
"""Khối 2/3 CLI — generate a Đường luật poem with PhoGPT (+ optional FSM).

Examples
--------
    python inference.py --topic "mùa thu" --genre tu_tuyet --mode fsm
    python inference.py --topic "quê hương" --genre bat_cu --mode fsm_react
    python inference.py --check-only --file bai_tho.txt --genre tu_tuyet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poem.constants import (  # noqa: E402
    BANG,
    BAT_CU,
    LEXICON,
    MODEL_NAME,
    OUTPUTS,
    TOKEN_MAPPING,
    TU_TUYET,
)
from poem.lexicon import RhymeLexicon  # noqa: E402
from poem.pipeline import checker_only, generate_poem  # noqa: E402
from poem.react import generate_with_react  # noqa: E402
from poem.token_mapping import TokenMap  # noqa: E402

GENRE_MAP = {"tu_tuyet": TU_TUYET, "bat_cu": BAT_CU}


def load_symbolic():
    lex_path = Path(LEXICON) / "lexicon.json"
    if not lex_path.exists():
        raise SystemExit("Missing lexicon. Run: python scripts/build_lexicon.py")
    tm_path = Path(TOKEN_MAPPING) / "phogpt_syllables.json"
    token_map = TokenMap.from_json(tm_path) if tm_path.exists() else None
    return RhymeLexicon.load(lex_path), token_map


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", default="mùa thu")
    ap.add_argument("--genre", choices=sorted(GENRE_MAP), default="tu_tuyet")
    ap.add_argument("--mode", choices=["no_fsm", "fsm", "fsm_react"], default="fsm")
    ap.add_argument("--best-of-n", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=20241202)
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--luat", choices=["B", "T"], default=BANG)
    ap.add_argument("--no-thong", action="store_true", help="disable vần thông")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--json-out", type=Path)
    # checker-only mode
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--text")
    ap.add_argument("--file", type=Path)
    args = ap.parse_args()

    genre = GENRE_MAP[args.genre]

    if args.check_only:
        if args.file:
            text = Path(args.file).read_text(encoding="utf-8")
        elif args.text:
            text = args.text
        else:
            text = sys.stdin.read()
        gen = checker_only(text, genre=genre, allow_thong=not args.no_thong)
        out = gen.to_dict()
    else:
        lexicon, token_map = load_symbolic()
        from poem.model import load_model_and_tokenizer

        bundle = load_model_and_tokenizer(args.model, load_in_4bit=not args.no_4bit)
        if args.mode == "fsm_react":
            react = generate_with_react(
                bundle, args.topic, genre,
                lexicon=lexicon, token_map=token_map,
                use_fsm=True, best_of_n=args.best_of_n,
                temperature=args.temperature, top_p=args.top_p,
                luat=args.luat, seed=args.seed,
            )
            out = react.to_dict()
        else:
            gen = generate_poem(
                bundle, args.topic, genre,
                lexicon=lexicon, token_map=token_map,
                use_fsm=(args.mode == "fsm"),
                best_of_n=args.best_of_n,
                temperature=args.temperature, top_p=args.top_p,
                luat=args.luat, seed=args.seed,
            )
            out = gen.to_dict()

    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        gen = out.get("generation", out)
        print(gen["text"])
        res = gen.get("result") or {}
        print("\n" + "-" * 50)
        print(f"{'PASS' if res.get('passed') else 'FAIL'}  "
              f"score={res.get('score', 0):.3f}  "
              f"luật={res.get('luat')}  vần={res.get('rhyme_class')}")
        for e in (res.get("errors") or [])[:10]:
            where = f"câu {e['line'] + 1}"
            if e["syllable"] >= 0:
                where += f", tiếng {e['syllable'] + 1}"
            print(f"  - [{e['type']}] {where}: {e['message']}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                 encoding="utf-8")


if __name__ == "__main__":
    main()
