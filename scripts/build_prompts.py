#!/usr/bin/env python3
"""Write the 50-prompt evaluation set (25 tứ tuyệt + 25 bát cú)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poem.prompts import build_prompt_set, write_prompt_set  # noqa: E402


def main() -> None:
    path = write_prompt_set()
    print(json.dumps({"path": str(path), "prompts": build_prompt_set()},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
