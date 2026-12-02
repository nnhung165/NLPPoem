#!/usr/bin/env python3
"""Week 4 baseline — GPT-4o-mini zero-shot on the 50-prompt set.

Requires an OpenAI API key in ``OPENAI_API_KEY`` and ``pip install openai``.
Outputs ``outputs/baseline_gpt4o.json`` with the generated poems and symbolic
compliance.  Budget note: 50 short prompts with ``max_tokens=400`` is well
under the plan's $10 ceiling.

    python scripts/run_gpt_baseline.py --limit 50
    python scripts/run_gpt_baseline.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poem.checker import check_poem  # noqa: E402
from poem.constants import GENRE_LINES, OUTPUTS, PROMPTS  # noqa: E402
from poem.pipeline import extract_windows  # noqa: E402
from poem.prompts import build_prompt, load_prompt_set  # noqa: E402
from poem.schema import Poem  # noqa: E402


def check_text(text: str, genre: str) -> dict:
    n_lines = GENRE_LINES[genre]
    windows = extract_windows(text, n_lines)
    best = None
    for lines in windows:
        res = check_poem(Poem(id="gpt", lines=lines, genre=genre), genre=genre)
        if best is None or (res.passed, res.score) > (best[0].passed, best[0].score):
            best = (res, lines)
    res, lines = best
    return {
        "lines": lines,
        "text": "\n".join(" ".join(line) for line in lines),
        "passed": res.passed,
        "score": res.score,
        "errors": [e.to_dict() for e in res.errors],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", type=Path, default=OUTPUTS / "baseline_gpt4o.json")
    args = ap.parse_args()

    prompts = load_prompt_set(Path(PROMPTS) / "prompts_50.json")[: args.limit]
    if args.dry_run:
        for p in prompts[:3]:
            print("=" * 60)
            print(p["id"], p["genre"], p["topic"])
            print(build_prompt(p["topic"], p["genre"], tokenizer=None, few_shot=True))
        return

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit("pip install openai") from exc
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY in the environment")
    client = OpenAI()

    records = []
    for i, p in enumerate(prompts, 1):
        prompt = build_prompt(p["topic"], p["genre"], tokenizer=None, few_shot=True)
        text = None
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=args.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
                text = resp.choices[0].message.content or ""
                break
            except Exception as exc:  # rate limit / transient
                print(f"[{i}] attempt {attempt + 1} failed: {exc}")
                time.sleep(2 * (attempt + 1))
        if text is None:
            continue
        checked = check_text(text, p["genre"])
        records.append({"id": p["id"], "topic": p["topic"], "genre": p["genre"],
                        "prompt": prompt, "raw": text, **checked})
        print(f"[{i}/{len(prompts)}] {p['id']} {p['topic']}: "
              f"passed={checked['passed']} score={checked['score']:.3f}")

    passed = sum(1 for r in records if r["passed"])
    payload = {
        "model": args.model,
        "n": len(records),
        "compliance": passed / max(1, len(records)),
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"\nCompliance {passed}/{len(records)} = {payload['compliance']:.3f}")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
