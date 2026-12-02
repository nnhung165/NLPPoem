"""Rules of the Vietnamese Đường luật (regulated verse) forms used here.

Only the two forms in the A-1M-Final scope are supported:

* Thất ngôn tứ tuyệt: 4 lines x 7 syllables.
* Thất ngôn bát cú:   8 lines x 7 syllables.

The checker follows "nhất tam bất luận, nhị tứ lục phân minh": syllables
1, 3, 5 are free; 2, 4, 6 are fixed.  The fixed positions alternate inside a
line (2 vs 4 vs 6), are opposite inside a couplet, and are equal (niêm)
between couplets: lines 1-8, 2-3, 4-5, 6-7.
"""
from __future__ import annotations

from .constants import BANG, OPPOSITE, SYLLABLES_PER_LINE, TRAC
from .linguistics import tone_class

# 0-based indices of fixed positions: tiếng 2, 4, 6.
FIXED_POSITIONS = (1, 3, 5)
# 0-based index of the rhyming (7th) syllable.
END_POSITION = 6
LUAT_CHOICES = (BANG, TRAC)


def rhyme_line_indices(n_lines: int, line1_rhymes: bool) -> list[int]:
    """Lines whose final syllable must carry the main rhyme.

    Lines 2, 4, 6, 8 always rhyme.  Line 1 rhymes in the common variant but
    may be a non-rhyming (trắc-ending) line.
    """
    out = []
    for i in range(n_lines):
        if i == 0:
            if line1_rhymes:
                out.append(i)
        elif i % 2 == 1:
            out.append(i)
    return out


def non_rhyme_line_indices(n_lines: int, line1_rhymes: bool) -> list[int]:
    rhyme = set(rhyme_line_indices(n_lines, line1_rhymes))
    return [i for i in range(n_lines) if i not in rhyme]


def tone_sequence(n_lines: int, luat: str) -> list[str]:
    """Tone at position 2 of each line, derived from the opening tone.

    x0 = luật; each couplet's second line is opposite; the next couplet opens
    with the same tone as the previous line (niêm).
    """
    if n_lines <= 0:
        return []
    seq = [luat]
    for i in range(1, n_lines):
        seq.append(OPPOSITE[seq[-1]] if i % 2 == 1 else seq[-1])
    return seq


def build_pattern(n_lines: int, luat: str, line1_rhymes: bool) -> list[dict]:
    """Full expected pattern, one dict per line."""
    seq = tone_sequence(n_lines, luat)
    pattern = []
    for i in range(n_lines):
        rhymes = i in rhyme_line_indices(n_lines, line1_rhymes)
        pattern.append(
            {
                "line": i,
                "tone_2": seq[i],
                "tone_4": OPPOSITE[seq[i]],
                "tone_6": seq[i],
                "end_tone": BANG if rhymes else TRAC,
                "rhymes": rhymes,
            }
        )
    return pattern


def expected_tone(pattern: list[dict], line: int, syllable: int) -> str | None:
    """Expected tone at a 0-based (line, syllable), or None if free."""
    if not (0 <= line < len(pattern)):
        return None
    row = pattern[line]
    if syllable == 1:
        return row["tone_2"]
    if syllable == 3:
        return row["tone_4"]
    if syllable == 5:
        return row["tone_6"]
    if syllable == END_POSITION:
        return row["end_tone"]
    return None


def infer_luat(lines: list[list[str]]) -> str:
    """Best-guess luật from line 1, position 2 (with a safe default)."""
    if lines and len(lines[0]) > 1:
        return tone_class(lines[0][1])
    return BANG


def expected_tone_grid(lines: list[list[str]], luat: str, line1_rhymes: bool) -> list[str]:
    """Compact 7-char expectation string per line: fixed positions filled,
    free positions and unavailable positions shown as '.'."""
    pattern = build_pattern(len(lines), luat, line1_rhymes)
    out = []
    for i, line in enumerate(lines):
        chars = ["."] * SYLLABLES_PER_LINE
        for pos in (1, 3, 5):
            chars[pos] = pattern[i][f"tone_{pos + 1}"]
        if len(line) > END_POSITION:
            chars[END_POSITION] = pattern[i]["end_tone"]
        out.append("".join(chars))
    return out
