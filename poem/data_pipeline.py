"""Khối 0 — load, clean, filter and split the Đường luật corpus.

The HuggingFace dataset is a single CSV with columns::

    content, title, url, genre, period, specific_genre, author

Note: the dataset card in the plan mentions ``lyrics`` / ``instruction``, but
the public file exposes ``content``.  ``content`` is the poem body.

Filtering policy (A-1M-Final):

* Thất ngôn bát cú: ``specific_genre == "thất ngôn bát cú"`` (8 lines x 7
  syllables), or ``genre == "bảy chữ"`` with exactly 8 x 7.
* Thất ngôn tứ tuyệt: ``specific_genre == "thất ngôn tứ tuyệt"`` (4 x 7), or
  ``genre == "bảy chữ"`` with exactly 4 x 7.
* Anything else is discarded (lục bát, 5 chữ, 8 chữ, biến thể, ...).
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from .constants import (
    BAT_CU,
    DEFAULT_SEED,
    DUONG_LUAT,
    GENRE_LABEL,
    GENRE_LINES,
    RAW_CSV,
    TRAIN_RATIO,
    TU_TUYET,
    VAL_RATIO,
)
from .linguistics import nfc, split_syllables
from .schema import Poem

_BR_RE = re.compile(r"<\s*br\s*/?\s*>", re.IGNORECASE)


def clean_content(text: str) -> list[list[str]]:
    """Turn a raw CSV ``content`` field into a list of syllable lists.

    The corpus encodes line breaks both as real newlines and with ``<`` / ``>``
    edge markers (e.g. ``"... trời , <\n> nghĩ lại ..."``).  Punctuation is
    removed by :func:`split_syllables`, so the markers need no special case,
    but ``<br>`` is normalised to a newline first.
    """
    text = _BR_RE.sub("\n", nfc(text or ""))
    text = text.replace("\r", "")
    lines: list[list[str]] = []
    for raw in text.split("\n"):
        raw = raw.strip().strip("<>").strip()
        syl = split_syllables(raw)
        if syl:
            lines.append(syl)
    return lines


def classify_row(row: dict) -> tuple[str | None, str]:
    """Return (genre_id or None, reason)."""
    content = row.get("content", "") or ""
    lines = clean_content(content)
    shape = tuple(len(line) for line in lines)
    specific = (row.get("specific_genre", "") or "").strip().lower()
    genre = (row.get("genre", "") or "").strip().lower()

    if specific == "thất ngôn bát cú":
        if shape == (7,) * 8:
            return BAT_CU, "specific_label"
        return None, f"specific_label_shape_{shape}"
    if specific == "thất ngôn tứ tuyệt":
        if shape == (7,) * 4:
            return TU_TUYET, "specific_label"
        return None, f"specific_label_shape_{shape}"

    if genre == "bảy chữ":
        if shape == (7,) * 8:
            return BAT_CU, "genre_shape"
        if shape == (7,) * 4:
            return TU_TUYET, "genre_shape"
        return None, f"genre_shape_{shape}"

    return None, f"other_genre_{genre or specific}"


def row_to_poem(row: dict, index: int, genre: str, reason: str) -> Poem:
    lines = clean_content(row.get("content", "") or "")
    return Poem(
        id="",  # assigned later
        lines=lines,
        genre=genre,
        title=(row.get("title", "") or "").strip(),
        specific_genre=(row.get("specific_genre", "") or "").strip(),
        author=(row.get("author", "") or "").strip(),
        period=(row.get("period", "") or "").strip(),
        source_index=index,
        meta={"filter_reason": reason, "url": row.get("url", "") or ""},
    )


def _normalise_for_dedup(poem: Poem) -> str:
    return " ".join(" ".join(line) for line in poem.lines).lower()


def iter_poems(rows: Iterable[dict]) -> tuple[list[Poem], dict]:
    """Classify rows, deduplicate, and return (poems, stats)."""
    rows = list(rows)
    raw_rows = len(rows)
    poems: list[Poem] = []
    reasons: Counter[str] = Counter()
    by_genre: Counter[str] = Counter()
    seen: set[str] = set()
    duplicates = 0
    for i, row in enumerate(rows):
        genre, reason = classify_row(row)
        reasons[reason.split("_")[0]] += 1
        if genre is None:
            continue
        poem = row_to_poem(row, i, genre, reason)
        key = _normalise_for_dedup(poem)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        poems.append(poem)
        by_genre[genre] += 1

    # Stable ids, grouped by genre.
    counters: Counter[str] = Counter()
    prefixes = {BAT_CU: "bc", TU_TUYET: "tt"}
    for poem in poems:
        counters[poem.genre] += 1
        poem.id = f"{prefixes[poem.genre]}-{counters[poem.genre]:06d}"

    stats = {
        "raw_rows": raw_rows,
        "duplicates_removed": duplicates,
        "kept": len(poems),
        "by_genre": dict(by_genre),
        "filter_buckets": dict(reasons),
    }
    return poems, stats


def split_poems(
    poems: list[Poem],
    seed: int = DEFAULT_SEED,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
) -> dict[str, list[Poem]]:
    """80/10/10 split per genre."""
    rng = random.Random(seed)
    out: dict[str, list[Poem]] = {"train": [], "val": [], "test": []}
    for genre in (TU_TUYET, BAT_CU):
        group = [p for p in poems if p.genre == genre]
        rng.shuffle(group)
        n = len(group)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        if n >= 3:
            n_train = max(1, n_train)
            n_val = max(1, n_val)
        out["train"].extend(group[:n_train])
        out["val"].extend(group[n_train:n_train + n_val])
        out["test"].extend(group[n_train + n_val:])
    for split in out:
        out[split].sort(key=lambda p: (p.genre, p.id))
    return out


def write_splits(splits: dict[str, list[Poem]], out_dir: Path = DUONG_LUAT) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for genre in (BAT_CU, TU_TUYET):
        prefix = genre.replace("that_ngon_", "")
        for split, poems in splits.items():
            path = out_dir / f"{genre}_{split}.jsonl"
            with path.open("w", encoding="utf-8") as f:
                for poem in poems:
                    if poem.genre != genre:
                        continue
                    f.write(json.dumps(poem.to_dict(), ensure_ascii=False) + "\n")
            paths[f"{genre}_{split}"] = str(path)
    return paths


def build_dataset(
    csv_path: Path = RAW_CSV,
    out_dir: Path = DUONG_LUAT,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Full Khối 0 pipeline: CSV -> cleaned JSONL splits + stats."""
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise SystemExit("pandas is required: python -m pip install pandas") from exc

    if not Path(csv_path).exists():
        raise SystemExit(
            f"Missing dataset: {csv_path}\n"
            "Download it with: python scripts/prepare_data.py --download"
        )

    df = pd.read_csv(csv_path, dtype=str).fillna("")
    rows = df.to_dict(orient="records")
    poems, stats = iter_poems(rows)
    splits = split_poems(poems, seed=seed)
    paths = write_splits(splits, out_dir)

    stats["splits"] = {
        split: dict(Counter(p.genre for p in group)) for split, group in splits.items()
    }
    stats["paths"] = paths
    stats_path = Path(out_dir) / "stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def load_split(genre: str, split: str, data_dir: Path = DUONG_LUAT) -> list[Poem]:
    path = Path(data_dir) / f"{genre}_{split}.jsonl"
    if not path.exists():
        return []
    poems = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                poems.append(Poem.from_dict(json.loads(line)))
    return poems


def load_all(data_dir: Path = DUONG_LUAT) -> list[Poem]:
    out = []
    for genre in (TU_TUYET, BAT_CU):
        for split in ("train", "val", "test"):
            out.extend(load_split(genre, split, data_dir))
    return out


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
