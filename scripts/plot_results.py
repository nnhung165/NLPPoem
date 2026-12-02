#!/usr/bin/env python3
"""Plot compliance / diversity bars from outputs/branch_comparison.json.

    python scripts/plot_results.py

Saves ``outputs/branch_comparison.png`` (requires matplotlib).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poem.constants import OUTPUTS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=OUTPUTS / "branch_comparison.json")
    ap.add_argument("--out", type=Path, default=OUTPUTS / "branch_comparison.png")
    args = ap.parse_args()

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("pip install matplotlib") from exc

    rows = json.loads(args.input.read_text(encoding="utf-8"))
    if isinstance(rows, dict):
        rows = rows.get("rows", [])
    names = [r["branch"] for r in rows]
    metrics = [
        ("compliance", "Rule-compliance"),
        ("distinct_1", "Distinct-1"),
        ("distinct_2", "Distinct-2"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (key, title) in zip(axes, metrics):
        vals = [r.get(key, 0) for r in rows]
        ax.bar(names, vals, color="#4C72B0")
        ax.set_title(title)
        ax.set_ylim(0, 1 if key == "compliance" else max(vals + [0.01]) * 1.2)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("So sánh 3 nhánh sinh thơ")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
