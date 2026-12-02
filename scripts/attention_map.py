#!/usr/bin/env python3
"""Attention-map illustration (Khối 6, optional).

    python scripts/attention_map.py --topic "mùa thu" --genre tu_tuyet

Saves ``outputs/attention_map.png``: mean attention over heads for one layer,
over the last 60 prompt+generated tokens.  Requires a GPU and matplotlib.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poem.constants import MODEL_NAME, OUTPUTS, TU_TUYET  # noqa: E402
from poem.prompts import build_prompt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--topic", default="mùa thu")
    ap.add_argument("--genre", default=TU_TUYET)
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--layer", type=int, default=-1)
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--out", type=Path, default=OUTPUTS / "attention_map.png")
    args = ap.parse_args()

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import torch
    except ImportError as exc:
        raise SystemExit("pip install matplotlib torch") from exc

    from poem.model import load_model_and_tokenizer

    bundle = load_model_and_tokenizer(args.model)
    tokenizer, model = bundle.tokenizer, bundle.model
    prompt = build_prompt(args.topic, args.genre, tokenizer=tokenizer)
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = enc.input_ids.to(next(model.parameters()).device)
    with torch.no_grad():
        out = model(input_ids, output_attentions=True)
    if not getattr(out, "attentions", None):
        raise SystemExit("The model did not return attentions; try attn_impl='torch'.")
    layer = out.attentions[args.layer][0].mean(dim=0).cpu()
    n = min(args.max_tokens, layer.shape[0])
    matrix = layer[-n:, -n:]
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0, -n:].tolist())

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis")
    ax.set_xticks(range(0, n, max(1, n // 12)))
    ax.set_yticks(range(0, n, max(1, n // 12)))
    ax.set_xticklabels([tokens[i] for i in range(0, n, max(1, n // 12))],
                       rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels([tokens[i] for i in range(0, n, max(1, n // 12))], fontsize=7)
    ax.set_title(f"Mean attention — layer {args.layer}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
