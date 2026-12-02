#!/usr/bin/env python3
"""Khối 3/6 CLI — FSM + ReAct generation (3 repair triggers, K=2)."""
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
    MAX_RETRIES,
    MODEL_NAME,
    TOKEN_MAPPING,
    TU_TUYET,
)
from poem.lexicon import RhymeLexicon  # noqa: E402
from poem.react import generate_with_react, react_triggers  # noqa: E402
from poem.token_mapping import TokenMap  # noqa: E402

GENRE_MAP = {"tu_tuyet": TU_TUYET, "bat_cu": BAT_CU}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--topic", default="mùa thu")
    ap.add_argument("--genre", choices=sorted(GENRE_MAP), default="tu_tuyet")
    ap.add_argument("--best-of-n", type=int, default=2)
    ap.add_argument("--max-retries", type=int, default=MAX_RETRIES)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=20241202)
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--no-fsm", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args()

    lex_path = Path(LEXICON) / "lexicon.json"
    tm_path = Path(TOKEN_MAPPING) / "phogpt_syllables.json"
    if not lex_path.exists():
        raise SystemExit("Missing lexicon. Run: python scripts/build_lexicon.py")
    lexicon = RhymeLexicon.load(lex_path)
    token_map = TokenMap.from_json(tm_path) if tm_path.exists() else None
    if not args.no_fsm and token_map is None:
        raise SystemExit("Missing token map. Run: python scripts/build_token_mapping.py")

    from poem.model import load_model_and_tokenizer

    bundle = load_model_and_tokenizer(args.model, load_in_4bit=not args.no_4bit)
    result = generate_with_react(
        bundle, args.topic, GENRE_MAP[args.genre],
        lexicon=lexicon, token_map=token_map,
        use_fsm=not args.no_fsm,
        best_of_n=args.best_of_n,
        max_retries=args.max_retries,
        temperature=args.temperature,
        seed=args.seed,
    )
    out = result.to_dict()
    out["triggers"] = react_triggers(result.generation.result)

    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(result.generation.text)
        print("-" * 50)
        print(f"passed={result.passed} score={result.score:.3f} "
              f"retries={result.retries} triggers={out['triggers']}")
        for i, attempt in enumerate(result.attempts):
            print(f"  attempt {i}: score={attempt.score:.3f} passed={attempt.passed}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                 encoding="utf-8")


if __name__ == "__main__":
    main()
