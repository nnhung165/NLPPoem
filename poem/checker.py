"""Khối 4b — symbolic checker for Vietnamese Thất ngôn Đường luật.

The checker is pure Python (no model): it measures structure, Bằng–Trắc at
the fixed positions, end rhyme and niêm.  It returns both a pass/fail verdict
and per-syllable diagnostics, which the ReAct loop and the Gradio demo use.

Metric convention
-----------------
* ``passed``: no violation at all.
* ``score``: 1 - violations / performed_checks.
* ``errors``: one entry per violating (line, syllable), so error-level
  precision/recall against a perturbed gold set is possible.
"""
from __future__ import annotations

from typing import Iterable

from .constants import (
    BANG,
    BAT_CU,
    GENRE_LINES,
    OPPOSITE,
    SYLLABLES_PER_LINE,
    TRAC,
    TU_TUYET,
)
from .linguistics import analyze, same_rhyme, split_syllables, tone_class
from .rules import (
    END_POSITION,
    FIXED_POSITIONS,
    build_pattern,
    expected_tone,
    infer_luat,
    non_rhyme_line_indices,
    rhyme_line_indices,
)
from .schema import CheckError, CheckResult, Poem, analyze_poem_lines


def _coerce_lines(poem: Poem | str | Iterable) -> tuple[list[list[str]], str]:
    if isinstance(poem, Poem):
        return [list(line) for line in poem.lines], poem.genre
    if isinstance(poem, str):
        lines = []
        for raw in poem.replace("\r", "").split("\n"):
            syl = split_syllables(raw)
            if syl:
                lines.append(syl)
        return lines, ""
    lines = []
    for line in poem:
        if isinstance(line, str):
            syl = split_syllables(line)
        else:
            syl = list(line)
        if syl:
            lines.append(syl)
    return lines, ""


def _best_reference(end_syllables: list[str], allow_thong: bool) -> str:
    """Pick the rhyme that most required line-ends agree with."""
    if not end_syllables:
        return ""
    best = end_syllables[0]
    best_n = -1
    for cand in end_syllables:
        n = sum(1 for other in end_syllables if same_rhyme(cand, other, allow_thong))
        if n > best_n:
            best, best_n = cand, n
    return best


def check_poem(
    poem: Poem | str | Iterable,
    genre: str = "",
    allow_thong: bool = True,
    require_shape: bool = True,
) -> CheckResult:
    """Check one poem against the Đường luật rules.

    Parameters
    ----------
    poem:
        A :class:`Poem`, a raw string (lines separated by newlines), or an
        iterable of lines (strings or syllable lists).
    genre:
        Optional genre id used to know the expected line count.  If omitted,
        it is inferred from the number of lines (4 or 8).
    allow_thong:
        Accept vần thông (loose rhyme) in addition to vần chính.
    require_shape:
        Report structural errors when the poem is not 4x7 or 8x7.
    """
    lines, poem_genre = _coerce_lines(poem)
    genre = genre or poem_genre
    n_lines = len(lines)

    errors: list[CheckError] = []
    stats: dict = {"n_checks": 0, "structural": 0}

    expected_n = GENRE_LINES.get(genre)
    if expected_n is None and n_lines in GENRE_LINES.values():
        expected_n = n_lines
        genre = TU_TUYET if n_lines == 4 else BAT_CU
    if expected_n is None:
        # Unknown genre: only 4 or 8 lines are valid Đường luật forms.
        expected_n = n_lines
        if n_lines not in (4, 8):
            stats["structural"] += 1
            errors.append(
                CheckError(
                    line=0,
                    syllable=-1,
                    type="structure",
                    expected="4 hoặc 8",
                    actual=str(n_lines),
                    message=f"cần 4 hoặc 8 câu, nhận được {n_lines} câu",
                )
            )
    if n_lines != expected_n:
        stats["structural"] += 1
        errors.append(
            CheckError(
                line=0,
                syllable=-1,
                type="structure",
                expected=str(expected_n),
                actual=str(n_lines),
                message=f"cần {expected_n} câu, nhận được {n_lines} câu",
            )
        )

    for i, line in enumerate(lines):
        if len(line) != SYLLABLES_PER_LINE:
            stats["structural"] += 1
            errors.append(
                CheckError(
                    line=i,
                    syllable=-1,
                    type="syllable_count",
                    expected=str(SYLLABLES_PER_LINE),
                    actual=str(len(line)),
                    message=f"câu {i + 1} cần {SYLLABLES_PER_LINE} tiếng, "
                            f"nhận được {len(line)}",
                )
            )

    # If the shape is broken we still return a result, but do not pretend the
    # missing positions were checked.
    if require_shape and (n_lines not in (4, 8) or any(
        len(line) != SYLLABLES_PER_LINE for line in lines
    )):
        score = max(0.0, 1.0 - len(errors) / max(1, len(errors) + 3))
        return CheckResult(
            passed=False,
            score=score,
            errors=errors,
            genre=genre,
            n_lines=n_lines,
            analysis=analyze_poem_lines(lines, allow_thong),
            stats=stats,
        )

    # -- choose the best-fitting pattern ---------------------------------
    best = None  # (violations, tie, luat, line1_rhymes, pattern, details)
    for luat in (BANG, TRAC):
        for line1_rhymes in (True, False):
            pattern = build_pattern(n_lines, luat, line1_rhymes)
            details: list[tuple[str, int, int, str, str]] = []  # type,line,syl,exp,act

            for i, line in enumerate(lines):
                for pos in FIXED_POSITIONS:
                    if len(line) <= pos:
                        continue
                    exp = expected_tone(pattern, i, pos)
                    act = tone_class(line[pos])
                    if exp and act != exp:
                        etype = "niem" if i > 0 and i % 2 == 0 else "tone"
                        details.append((etype, i, pos, exp, act))

                if len(line) > END_POSITION:
                    exp = pattern[i]["end_tone"]
                    act = tone_class(line[END_POSITION])
                    if act != exp:
                        etype = "rhyme_tone" if pattern[i]["rhymes"] else "tone"
                        details.append((etype, i, END_POSITION, exp, act))

            rhyme_lines = rhyme_line_indices(n_lines, line1_rhymes)
            ends = [
                (i, lines[i][END_POSITION])
                for i in rhyme_lines
                if len(lines[i]) > END_POSITION
            ]
            ref = _best_reference([s for _, s in ends], allow_thong)
            for i, syl in ends:
                if ref and not same_rhyme(syl, ref, allow_thong):
                    details.append(
                        (
                            "rhyme",
                            i,
                            END_POSITION,
                            ref,
                            syl,
                        )
                    )

            actual_line1_rhymes = (
                len(lines[0]) > END_POSITION
                and tone_class(lines[0][END_POSITION]) == BANG
            )
            tie = (
                0 if actual_line1_rhymes == line1_rhymes else 1,
                0 if luat == infer_luat(lines) else 1,
            )
            key = (len(details), tie)
            if best is None or key < best[0]:
                best = (key, luat, line1_rhymes, pattern, details, ref)

    assert best is not None
    _, luat, line1_rhymes, pattern, details, ref = best

    msg = {
        "tone": "sai thanh (Bằng–Trắc) ở vị trí cố định",
        "niem": "sai niêm với câu liền kề",
        "rhyme_tone": "tiếng cuối câu gieo vần không phải thanh Bằng",
        "rhyme": "tiếng cuối câu không cùng vần với vần chính",
    }
    seen: set[tuple[int, int, str]] = set()
    for etype, i, pos, exp, act in details:
        tag = (i, pos, etype)
        if tag in seen:
            continue
        seen.add(tag)
        errors.append(
            CheckError(
                line=i,
                syllable=pos,
                type=etype,
                expected=exp,
                actual=act,
                message=f"{msg[etype]}: mong {exp}, nhận {act}",
            )
        )

    # -- score -----------------------------------------------------------
    n_checks = n_lines * len(FIXED_POSITIONS)
    n_checks += n_lines  # end tones
    n_checks += len(rhyme_line_indices(n_lines, line1_rhymes))
    stats["n_checks"] = n_checks
    stats["violations"] = len(errors)
    stats["rhyme_lines"] = rhyme_line_indices(n_lines, line1_rhymes)
    score = max(0.0, 1.0 - len(errors) / max(1, n_checks))

    return CheckResult(
        passed=not errors,
        score=score,
        errors=errors,
        genre=genre,
        n_lines=n_lines,
        luat=luat,
        line1_rhymes=line1_rhymes,
        rhyme_class=(rhyme_key(ref, allow_thong) if ref else ""),
        expected_pattern=pattern,
        analysis=analyze_poem_lines(lines, allow_thong),
        stats=stats,
    )


def rhyme_key(syllable: str, allow_thong: bool = True) -> str:
    from .linguistics import rhyme_key as _rk

    return _rk(syllable, "thong" if allow_thong else "chinh")


def format_tone_grid(lines: list[list[str]], result: CheckResult) -> str:
    """Render actual vs expected tone grids for the CLI/demo."""
    out = []
    for i, line in enumerate(lines):
        actual = "".join(tone_class(s) for s in line)
        exp = "".join(
            (expected_tone(result.expected_pattern, i, j) or ".")
            for j in range(len(line))
        )
        marks = "".join(
            "^" if a != e and e != "." else " "
            for a, e in zip(actual, exp)
        )
        out.append(f"C{i + 1}: {actual}")
        out.append(f"    {exp}  <- mong đợi")
        if marks.strip():
            out.append(f"    {marks}")
    return "\n".join(out)
