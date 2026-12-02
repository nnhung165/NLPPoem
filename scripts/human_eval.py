#!/usr/bin/env python3
"""Week 4 human evaluation helper.

1) Export a scoring sheet (rubric 0 Kém / 1 Đạt / 2 Tốt) for two annotators:

       python scripts/human_eval.py --export --input outputs/generations.json

   Writes ``outputs/human_eval_sheet.csv`` with empty ``annotator_1`` /
   ``annotator_2`` columns.

2) After the two annotators fill the columns, compute Cohen's κ:

       python scripts/human_eval.py --score

   Writes ``outputs/human_eval.json`` with per-annotator means, observed
   agreement and unweighted Cohen's kappa.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from poem.constants import OUTPUTS  # noqa: E402

RUBRIC = {0: "Kém", 1: "Đạt", 2: "Tốt"}


def _flatten_input(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict] = []
    if isinstance(data, dict) and "records" in data:
        data = data["records"]
    if isinstance(data, dict) and "poems" in data:
        data = data["poems"]
    if isinstance(data, dict):  # {branch: [generation, ...]}
        for branch, items in data.items():
            for item in items:
                rows.append({"source": branch, **item})
    elif isinstance(data, list):
        rows = list(data)
    out = []
    for i, item in enumerate(rows, 1):
        text = item.get("text") or "\n".join(
            " ".join(line) for line in item.get("lines", [])
        )
        if not text:
            continue
        out.append({"id": item.get("id") or f"item-{i:03d}",
                    "source": item.get("source", ""),
                    "topic": item.get("topic", ""),
                    "poem": text})
    return out


def export_sheet(input_path: Path, out_path: Path) -> Path:
    rows = _flatten_input(input_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "source", "topic", "poem",
                           "annotator_1", "annotator_2", "notes"]
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "annotator_1": "", "annotator_2": "", "notes": ""})
    return out_path


def cohen_kappa(a: list[int], b: list[int]) -> dict:
    n = len(a)
    if n == 0:
        return {"n": 0, "kappa": None, "agreement": None}
    agree = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    kappa = (agree - pe) / (1 - pe) if pe != 1 else 1.0
    return {"n": n, "agreement": round(agree, 4), "kappa": round(kappa, 4)}


def score_sheet(path: Path, out_path: Path) -> dict:
    a, b = [], []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                x, y = int(row["annotator_1"]), int(row["annotator_2"])
            except (TypeError, ValueError):
                continue
            if x in RUBRIC and y in RUBRIC:
                a.append(x)
                b.append(y)
    result = {
        "n_scored": len(a),
        "mean_annotator_1": round(sum(a) / len(a), 4) if a else None,
        "mean_annotator_2": round(sum(b) / len(b), 4) if b else None,
        "cohen_kappa": cohen_kappa(a, b),
        "distribution_1": dict(Counter(a)),
        "distribution_2": dict(Counter(b)),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--input", type=Path, default=OUTPUTS / "generations.json")
    ap.add_argument("--sheet", type=Path, default=OUTPUTS / "human_eval_sheet.csv")
    ap.add_argument("--out", type=Path, default=OUTPUTS / "human_eval.json")
    args = ap.parse_args()

    if args.export or not args.score:
        if not args.input.exists():
            raise SystemExit(f"Missing input: {args.input}")
        path = export_sheet(args.input, args.sheet)
        print(json.dumps({"sheet": str(path)}, ensure_ascii=False, indent=2))
    if args.score:
        result = score_sheet(args.sheet, args.out)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
