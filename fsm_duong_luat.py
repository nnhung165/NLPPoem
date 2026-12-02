#!/usr/bin/env python3
"""Khối 3 CLI — inspect / self-test the Đường luật FSM.

Examples
--------
    python fsm_duong_luat.py --simulate 3 --genre bat_cu
    python fsm_duong_luat.py --token-self-test --genre tu_tuyet

``--simulate`` samples syllables directly from the FSM (no model).  The result
is rule-valid by construction — useful as a smoke test and as a demonstration
that the constraint engine is correct.

``--token-self-test`` first samples such a valid poem, then replays its exact
PhoGPT token sequences through the token-trie walker, asserting that every
token is allowed at its step.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poem.checker import check_poem  # noqa: E402
from poem.constants import (  # noqa: E402
    BANG,
    BAT_CU,
    GENRE_LINES,
    LEXICON,
    TOKEN_MAPPING,
    TU_TUYET,
)
from poem.fsm import PoemFSM, SyllableTokenFSM  # noqa: E402
from poem.lexicon import RhymeLexicon  # noqa: E402
from poem.schema import Poem  # noqa: E402
from poem.token_mapping import TokenMap  # noqa: E402

GENRE_MAP = {"tu_tuyet": TU_TUYET, "bat_cu": BAT_CU}


def group(fsm: PoemFSM) -> list[list[str]]:
    syl = fsm.committed
    return [syl[i * 7:(i + 1) * 7] for i in range(fsm.n_lines)]


def simulate(lexicon: RhymeLexicon, genre: str, seed: int, luat: str,
             line1_rhymes: bool) -> tuple[list[list[str]], PoemFSM]:
    rng = random.Random(seed)
    fsm = PoemFSM(GENRE_LINES[genre], lexicon, luat=luat,
                  line1_rhymes=line1_rhymes)
    guard = 0
    while not fsm.finished and guard < 1000:
        allowed = sorted(fsm.allowed_syllables())
        if not allowed:
            raise RuntimeError(f"deadlock at {fsm.position}")
        fsm.commit(rng.choice(allowed))
        guard += 1
    return group(fsm), fsm


def token_self_test(lexicon: RhymeLexicon, token_map: TokenMap, genre: str,
                    seed: int, luat: str, line1_rhymes: bool) -> tuple[list[list[str]], dict]:
    # 1) Sample a rule-valid poem from the syllable-level FSM.
    lines, sampled_fsm = simulate(lexicon, genre, seed, luat, line1_rhymes)
    # 2) Replay its exact token sequences through the token-trie walker.
    fsm = PoemFSM(GENRE_LINES[genre], lexicon, luat=luat,
                  line1_rhymes=line1_rhymes)
    fake_eos = 10 ** 9
    walker = SyllableTokenFSM(fsm, token_map, eos_token_id=fake_eos, prompt_len=0)
    ids: list[int] = []
    missing = []
    for line in lines:
        for syl in line:
            seq = token_map.sequence(syl, leading_space=True)
            if not seq:
                missing.append(syl)
                continue
            for tid in seq:
                allowed = walker.allowed_token_ids()
                if tid not in allowed:
                    raise AssertionError(
                        f"token {tid} not allowed at {fsm.position} "
                        f"(syllable={syl}, allowed={len(allowed)})"
                    )
                ids.append(tid)
                walker.observe(ids)
    if not walker.finished:
        allowed = walker.allowed_token_ids()
        if fake_eos in allowed:
            ids.append(fake_eos)
            walker.observe(ids)
    if missing:
        raise AssertionError(f"syllables without token sequences: {missing[:5]}")
    if not walker.finished:
        raise AssertionError(f"walker did not finish: {walker.snapshot()}")
    committed = list(fsm.committed)
    expected = [s for line in lines for s in line]
    if committed != expected:
        raise AssertionError(
            f"committed syllable mismatch at {len(committed)}: "
            f"{committed[-3:]} vs {expected[-3:]}"
        )
    return lines, {
        "tokens": len(ids),
        "syllables": len(expected),
        "fallbacks": fsm.fallbacks,
        "rhyme_class": fsm.rhyme_class,
        "sampled_fallbacks": sampled_fsm.fallbacks,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genre", choices=sorted(GENRE_MAP), default="tu_tuyet")
    ap.add_argument("--simulate", type=int, default=0, help="number of FSM samples")
    ap.add_argument("--token-self-test", action="store_true")
    ap.add_argument("--seed", type=int, default=20241202)
    ap.add_argument("--luat", choices=["B", "T"], default=BANG)
    ap.add_argument("--no-line1-rhyme", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    lex_path = Path(LEXICON) / "lexicon.json"
    if not lex_path.exists():
        raise SystemExit("Missing lexicon. Run: python scripts/build_lexicon.py")
    lexicon = RhymeLexicon.load(lex_path)
    genre = GENRE_MAP[args.genre]
    line1_rhymes = not args.no_line1_rhyme

    results = []
    if args.token_self_test:
        tm_path = Path(TOKEN_MAPPING) / "phogpt_syllables.json"
        if not tm_path.exists():
            raise SystemExit("Missing token map. Run: python scripts/build_token_mapping.py")
        token_map = TokenMap.from_json(tm_path)
        lines, meta = token_self_test(lexicon, token_map, genre, args.seed,
                                      args.luat, line1_rhymes)
        res = check_poem(Poem(id="fsm", lines=lines, genre=genre), genre=genre)
        results.append({"source": "token-self-test", "lines": lines,
                        "meta": meta, "check": res.to_dict()})
    else:
        n = max(1, args.simulate)
        for i in range(n):
            lines, fsm = simulate(lexicon, genre, args.seed + i, args.luat,
                                  line1_rhymes)
            res = check_poem(Poem(id=f"fsm-{i}", lines=lines, genre=genre),
                             genre=genre)
            results.append({"source": f"simulate-{i}", "lines": lines,
                            "meta": {"fallbacks": fsm.fallbacks,
                                     "rhyme_class": fsm.rhyme_class},
                            "check": res.to_dict()})

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        for r in results:
            print("=" * 60)
            print("\n".join(" ".join(line) for line in r["lines"]))
            print("-" * 60)
            print(r["check"]["passed"], round(r["check"]["score"], 3),
                  "vần:", r["check"].get("rhyme_class"),
                  "meta:", r["meta"])
    ok = all(r["check"]["passed"] for r in results)
    print(f"\n[fsm] {len(results)} sample(s) — {'ALL VALID' if ok else 'FAILED'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
