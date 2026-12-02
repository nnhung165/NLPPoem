#!/usr/bin/env python3
"""Khối 5 CLI — build SFT data and (optionally) train a LoRA adapter.

    python sft_lora.py --build-data
    python sft_lora.py --train --epochs 1

Data is the Week-1 cleaned Đường luật corpus, and only poems that pass the
symbolic checker are kept (plan §5).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poem.checker import check_poem  # noqa: E402
from poem.constants import MODEL_NAME, OUTPUTS  # noqa: E402
from poem.data_pipeline import load_split  # noqa: E402
from poem.sft import build_sft_examples, train_lora, write_sft_dataset  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-data", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--out", type=Path, default=OUTPUTS / "sft_data.jsonl")
    ap.add_argument("--adapter-dir", type=Path, default=OUTPUTS / "lora_adapter_v1")
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-length", type=int, default=1024)
    ap.add_argument("--only-clean", action="store_true", default=True)
    args = ap.parse_args()

    poems = []
    for genre in ("that_ngon_tu_tuyet", "that_ngon_bat_cu"):
        poems.extend(load_split(genre, "train"))
    if args.only_clean:
        kept = []
        for p in poems:
            res = check_poem(p)
            if res.passed:
                kept.append(p)
        print(f"[sft] checker kept {len(kept)}/{len(poems)} training poems")
        poems = kept

    if args.build_data or not args.train:
        path = write_sft_dataset(poems, args.out)
        print(json.dumps(
            {"path": str(path), "n_examples": len(build_sft_examples(poems))},
            ensure_ascii=False, indent=2,
        ))

    if args.train:
        if not Path(args.out).exists():
            raise SystemExit("SFT data missing. Run with --build-data first.")
        out_dir = train_lora(
            train_file=args.out,
            model_name=args.model,
            output_dir=args.adapter_dir,
            epochs=args.epochs,
            lr=args.lr,
            max_seq_length=args.max_seq_length,
        )
        print(f"[sft] adapter saved to {out_dir}")


if __name__ == "__main__":
    main()
