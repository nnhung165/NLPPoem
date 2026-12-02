#!/usr/bin/env python3
"""Khối 6 CLI — gold-set metrics and 3-branch comparison.

Examples
--------
    python eval.py --gold-only
    python eval.py --run-prompts --branches no_fsm,fsm,fsm_react --limit 50

Branch definitions (plan §6):
    no_fsm   — zero-shot PhoGPT, no constraints;
    fsm      — FSM-constrained decoding + Best-of-2;
    fsm_react— FSM + ReAct repair loop (K=2).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poem.constants import (  # noqa: E402
    BAT_CU,
    GOLD_SET,
    LEXICON,
    MODEL_NAME,
    OUTPUTS,
    PROMPTS,
    TOKEN_MAPPING,
    TU_TUYET,
)
from poem.evaluate import compare_branches, evaluate_gold_set, write_results  # noqa: E402
from poem.perturbation import load_gold_set  # noqa: E402

GENRE_MAP = {"tu_tuyet": TU_TUYET, "bat_cu": BAT_CU}


def gold_only() -> dict:
    clean_path = Path(GOLD_SET) / "duong_luat_chuan_50.json"
    perturb_path = Path(GOLD_SET) / "duong_luat_perturb_50.json"
    if not clean_path.exists() or not perturb_path.exists():
        raise SystemExit("Missing gold set. Run: python scripts/build_gold_set.py")
    clean = load_gold_set(clean_path)
    perturb = load_gold_set(perturb_path)
    metrics = evaluate_gold_set(clean, perturb)
    write_results(Path(GOLD_SET) / "metrics.json", metrics)
    return metrics


def run_prompts(args) -> dict:
    from poem.lexicon import RhymeLexicon
    from poem.model import load_model_and_tokenizer
    from poem.pipeline import generate_poem
    from poem.prompts import load_prompt_set
    from poem.react import generate_with_react
    from poem.token_mapping import TokenMap

    lexicon = RhymeLexicon.load(Path(LEXICON) / "lexicon.json")
    tm_path = Path(TOKEN_MAPPING) / "phogpt_syllables.json"
    token_map = TokenMap.from_json(tm_path) if tm_path.exists() else None
    bundle = load_model_and_tokenizer(args.model, load_in_4bit=not args.no_4bit)
    prompts = load_prompt_set(Path(PROMPTS) / "prompts_50.json")
    if args.limit:
        prompts = prompts[:args.limit]
    branches = [b.strip() for b in args.branches.split(",") if b.strip()]
    out: dict[str, list] = {}

    for branch in branches:
        generations = []
        for p in prompts:
            genre = p["genre"]
            if branch == "fsm_react":
                res = generate_with_react(
                    bundle, p["topic"], genre,
                    lexicon=lexicon, token_map=token_map,
                    use_fsm=True, best_of_n=args.best_of_n,
                    temperature=args.temperature, seed=args.seed,
                )
                generations.append(res.generation)
            else:
                generations.append(
                    generate_poem(
                        bundle, p["topic"], genre,
                        lexicon=lexicon, token_map=token_map,
                        use_fsm=(branch == "fsm"),
                        best_of_n=args.best_of_n,
                        temperature=args.temperature, seed=args.seed,
                    )
                )
            print(f"[{branch}] {p['id']} {p['topic']}: "
                  f"passed={generations[-1].passed} score={generations[-1].score:.3f}")
        out[branch] = generations

    payload = {b: [g.to_dict() for g in gens] for b, gens in out.items()}
    write_results(Path(OUTPUTS) / "generations.json", payload)
    return compare_branches(out, OUTPUTS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold-only", action="store_true")
    ap.add_argument("--run-prompts", action="store_true")
    ap.add_argument("--branches", default="no_fsm,fsm,fsm_react")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--best-of-n", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=20241202)
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    result = {}
    if args.run_prompts:
        result["branches"] = run_prompts(args)
    if args.gold_only or not args.run_prompts:
        result["gold"] = gold_only()

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        gold = result.get("gold")
        if gold:
            print("GOLD SET (50 clean + 50 perturbed)")
            print(json.dumps(gold["poem_level"], ensure_ascii=False, indent=2))
            print(json.dumps(gold["error_level"], ensure_ascii=False, indent=2))
        for row in result.get("branches", {}).get("rows", []):
            print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
