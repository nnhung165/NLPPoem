#!/usr/bin/env python3
"""Gradio demo (Khối 6 deliverable).

    python app.py                # checker + generation (loads the model on demand)
    python app.py --no-model     # checker-only, no GPU needed
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-model", action="store_true",
                    help="disable the generation tab's model loading")
    args = ap.parse_args()

    from poem.ui import launch

    launch(
        share=args.share,
        server_name=args.host,
        server_port=args.port,
        enable_generation=not args.no_model,
    )


if __name__ == "__main__":
    main()
