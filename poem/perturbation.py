"""Gold-set construction: 50 clean Đường luật poems + 50 controlled corruptions.

Each corruption targets a rule the checker is supposed to detect:

* ``tone``       — flip Bằng/Trắc at a fixed position (2, 4 or 6);
* ``niem``       — break niêm on lines 3/5/7;
* ``rhyme``      — replace a rhyming line-end by a Bằng syllable of another
                   rhyme class;
* ``rhyme_tone`` — replace a rhyming line-end by a Trắc syllable (or a
                   non-rhyming line-end by a Bằng syllable);
* ``syllable_count`` — drop one syllable from a line.

The gold file stores the injected positions so error-level precision/recall
can be measured, not just poem-level F1.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable

from .checker import check_poem
from .constants import GOLD_SET
from .lexicon import RhymeLexicon
from .linguistics import same_rhyme, tone_class
from .rules import END_POSITION, FIXED_POSITIONS, rhyme_line_indices
from .schema import Poem

ERROR_TYPES = ("tone", "niem", "rhyme", "rhyme_tone", "syllable_count")


def _copy_lines(poem: Poem) -> list[list[str]]:
    return [list(line) for line in poem.lines]


def _opposite_syllable(
    lexicon: RhymeLexicon, current: str, rng: random.Random, allow_thong: bool = True
) -> str | None:
    target = "T" if tone_class(current) == "B" else "B"
    pool = lexicon.candidates(tone=target, min_count=2, limit=400)
    if not pool:
        pool = lexicon.candidates(tone=target, min_count=1)
    pool = [s for s in pool if s != current.lower()]
    return rng.choice(pool) if pool else None


def _different_rhyme_syllable(
    lexicon: RhymeLexicon, current: str, rng: random.Random
) -> str | None:
    pool = lexicon.candidates(tone="B", min_count=2, limit=2000)
    if not pool:
        pool = lexicon.candidates(tone="B", min_count=1)
    pool = [s for s in pool if s != current.lower() and not same_rhyme(s, current, True)]
    return rng.choice(pool) if pool else None


def _trắc_syllable(lexicon: RhymeLexicon, rng: random.Random) -> str | None:
    pool = lexicon.candidates(tone="T", min_count=2, limit=500)
    if not pool:
        pool = lexicon.candidates(tone="T", min_count=1)
    return rng.choice(pool) if pool else None


def _apply_one(
    lines: list[list[str]],
    result,
    error_type: str,
    lexicon: RhymeLexicon,
    rng: random.Random,
) -> dict | None:
    """Apply one corruption in-place; return its label or None."""
    n_lines = len(lines)
    fittable_lines = [i for i, line in enumerate(lines) if len(line) == 7]
    if not fittable_lines:
        return None

    rhyme_lines = rhyme_line_indices(n_lines, result.line1_rhymes)
    non_rhyme = [i for i in range(n_lines) if i not in rhyme_lines]

    if error_type == "tone":
        i = rng.choice(fittable_lines)
        pos = rng.choice(FIXED_POSITIONS)
        new = _opposite_syllable(lexicon, lines[i][pos], rng)
        if not new:
            return None
        old = lines[i][pos]
        lines[i][pos] = new
        return {"line": i, "syllable": pos, "type": "tone",
                "old": old, "new": new}

    if error_type == "niem":
        candidates = [i for i in fittable_lines if i > 0 and i % 2 == 0]
        if not candidates:
            return None
        i = rng.choice(candidates)
        pos = rng.choice(FIXED_POSITIONS)
        new = _opposite_syllable(lexicon, lines[i][pos], rng)
        if not new:
            return None
        old = lines[i][pos]
        lines[i][pos] = new
        return {"line": i, "syllable": pos, "type": "niem",
                "old": old, "new": new}

    if error_type == "rhyme":
        candidates = [i for i in rhyme_lines if len(lines[i]) > END_POSITION]
        if not candidates:
            return None
        i = rng.choice(candidates)
        new = _different_rhyme_syllable(lexicon, lines[i][END_POSITION], rng)
        if not new:
            return None
        old = lines[i][END_POSITION]
        lines[i][END_POSITION] = new
        return {"line": i, "syllable": END_POSITION, "type": "rhyme",
                "old": old, "new": new}

    if error_type == "rhyme_tone":
        use_rhyme = rhyme_lines or non_rhyme
        i = rng.choice(use_rhyme)
        if i in rhyme_lines:
            new = _trắc_syllable(lexicon, rng)
        else:
            new = _different_rhyme_syllable(lexicon, lines[i][END_POSITION], rng)
        if not new:
            return None
        old = lines[i][END_POSITION]
        lines[i][END_POSITION] = new
        return {"line": i, "syllable": END_POSITION, "type": "rhyme_tone",
                "old": old, "new": new}

    if error_type == "syllable_count":
        i = rng.choice(fittable_lines)
        if len(lines[i]) < 2:
            return None
        pos = rng.randrange(len(lines[i]))
        old = lines[i].pop(pos)
        return {"line": i, "syllable": -1, "type": "syllable_count",
                "old": old, "new": None}

    return None


def build_gold_set(
    poems: Iterable[Poem],
    lexicon: RhymeLexicon,
    n: int = 50,
    seed: int = 20241202,
    max_attempts: int = 12,
    allow_thong: bool = True,
) -> tuple[list[dict], list[dict], dict]:
    """Select clean poems and create their corrupted twins."""
    rng = random.Random(seed)
    candidates = [p for p in poems if p.valid_shape]
    rng.shuffle(candidates)
    pool = []
    for poem in candidates:
        res = check_poem(poem, allow_thong=allow_thong)
        if res.passed:
            pool.append((poem, res))
            # We only need `n` clean poems; stop after a small buffer so the
            # script stays fast on the full 24k-poem corpus.
            if len(pool) >= max(2 * n, n + 10):
                break

    clean_docs: list[dict] = []
    perturb_docs: list[dict] = []
    attempts_by_type = {t: 0 for t in ERROR_TYPES}

    for doc_idx, (poem, res) in enumerate(pool):
        if len(clean_docs) >= n:
            break
        clean_docs.append(
            {
                "id": poem.id,
                "genre": poem.genre,
                "lines": poem.lines,
                "label": "valid",
                "errors": [],
                "source_id": poem.id,
            }
        )

        made = None
        for attempt in range(max_attempts):
            # Rotate through error types across documents so the gold set
            # exercises tone, niêm, rhyme and syllable-count failures.
            error_type = ERROR_TYPES[(doc_idx + attempt) % len(ERROR_TYPES)]
            lines = _copy_lines(poem)
            label = _apply_one(lines, res, error_type, lexicon, rng)
            if label is None:
                continue
            candidate = Poem(id=poem.id + "-p", lines=lines, genre=poem.genre)
            check = check_poem(candidate, allow_thong=allow_thong)
            if check.passed:
                # The corruption was absorbed by a different luật/rhyme
                # choice; try another perturbation instead.
                continue
            made = {
                "id": poem.id + "-p",
                "genre": poem.genre,
                "lines": lines,
                "label": "invalid",
                "errors": [label],
                "source_id": poem.id,
                "observed_errors": [e.to_dict() for e in check.errors],
            }
            attempts_by_type[error_type] += 1
            break
        if made is None:
            # Keep the clean/invalid sets balanced: drop the clean twin too.
            clean_docs.pop()
            continue
        perturb_docs.append(made)
        if len(perturb_docs) >= n:
            break

    stats = {
        "n_clean": len(clean_docs),
        "n_perturb": len(perturb_docs),
        "eligible_pool": len(pool),
        "by_error_type": dict(attempts_by_type),
    }
    return clean_docs, perturb_docs, stats


def write_gold_set(
    clean: list[dict],
    perturb: list[dict],
    out_dir: Path = GOLD_SET,
) -> dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, docs in (
        ("duong_luat_chuan_50.json", clean),
        ("duong_luat_perturb_50.json", perturb),
    ):
        path = out_dir / name
        path.write_text(
            json.dumps({"count": len(docs), "poems": docs}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        paths[name] = str(path)
    return paths


def load_gold_set(path: Path) -> list[dict]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return d.get("poems", d)
